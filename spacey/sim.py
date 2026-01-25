from dataclasses import dataclass, field

import numpy as np

from spacey.planner import Plan, ScvxConfig, ScvxPlanner
from spacey.ship import N_U, clip_command, hull_outline, rk4_step, to_world
from spacey.world import Scenario


@dataclass(frozen=True)
class PilotConfig:
    position_tol: float = 0.25
    heading_tol: float = 0.3
    replan_period: float = 2.0
    min_horizon: float = 5.0
    final_lock: float = 2.0
    replan: bool = True


class Pilot:
    """Flies the latest SCvx plan open loop and replans when the ship drifts off it or the plan gets stale."""

    def __init__(self, scenario: Scenario, planner: ScvxPlanner, config: PilotConfig = PilotConfig()):
        self.scenario = scenario
        self.planner = planner
        self.cfg = config
        self.plan: Plan | None = None
        self.reason = ""

    def horizon(self, t: float) -> float:
        return max(self.scenario.mission_time - t, self.cfg.min_horizon)

    def initial_plan(self, state: np.ndarray, t: float = 0.0) -> Plan:
        self.plan = self.planner.solve(state, t, self.horizon(t))
        return self.plan

    def act(self, state: np.ndarray, t: float, last_command: np.ndarray) -> tuple[np.ndarray, Plan | None]:
        plan, new_plan = self.plan, None
        expected = plan.state_at(t)
        drift = np.linalg.norm(state[:2] - expected[:2])
        heading_error = abs(state[2] - expected[2])
        off_track = drift > self.cfg.position_tol or heading_error > self.cfg.heading_tol
        stale = t - plan.t0 >= self.cfg.replan_period and t < plan.t_end - self.cfg.final_lock
        if self.cfg.replan and (off_track or stale):
            self.reason = "drift" if off_track else "periodic"
            new_plan = self.planner.solve(state, t, self.horizon(t), command=last_command, warm_start=plan)
            self.plan = new_plan
        return self.plan.command_at(t), new_plan


@dataclass
class Episode:
    scenario: Scenario
    times: np.ndarray
    states: np.ndarray
    commands: np.ndarray
    plans: list[Plan]
    plan_index: np.ndarray
    outcome: str
    arrival_time: float | None
    min_clearance: float
    log: list[str] = field(default_factory=list)


def ship_clearance(scenario: Scenario, state: np.ndarray, t: float) -> float:
    hull = to_world(hull_outline(scenario.ship), *state[:3])
    edges = np.stack([hull, np.roll(hull, -1, axis=0)], axis=1)
    clearance = np.inf
    for center, radius in scenario.bodies_at(t):
        clearance = min(clearance, _polygon_distance(hull, edges, center) - radius)
    for wall in scenario.dock_walls(t):
        for point in np.linspace(wall[0], wall[1], 12):
            clearance = min(clearance, _polygon_distance(hull, edges, point) - scenario.goal.wall_thickness / 2)
    return clearance


def _polygon_distance(hull: np.ndarray, edges: np.ndarray, point: np.ndarray) -> float:
    a, b = edges[:, 0], edges[:, 1]
    ab = b - a
    s = np.clip(np.einsum("ij,ij->i", point - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
    dist = np.min(np.linalg.norm(a + s[:, None] * ab - point, axis=1))
    cross = ab[:, 0] * (point[1] - a[:, 1]) - ab[:, 1] * (point[0] - a[:, 0])
    inside = np.all(cross >= 0) or np.all(cross <= 0)
    return -dist if inside else dist


class ActuatorNoise:
    def __init__(self, thrust: float = 0.0, steer: float = 0.0, tau: float = 1.5, seed: int = 0):
        self.sigma = np.array([thrust, steer])
        self.tau = tau
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2)

    def __call__(self, u: np.ndarray, dt: float) -> np.ndarray:
        decay = np.exp(-dt / self.tau)
        self.state = decay * self.state + np.sqrt(1 - decay**2) * self.sigma * self.rng.standard_normal(2)
        return np.array([u[0] * (1.0 + self.state[0]), u[1] + self.state[1]])


def simulate(
    scenario: Scenario,
    planner_config: ScvxConfig | None = None,
    pilot_config: PilotConfig = PilotConfig(),
    dt: float = 0.05,
    hold: float = 2.0,
    verbose: bool = True,
) -> Episode:
    planner = ScvxPlanner(scenario, planner_config)
    pilot = Pilot(scenario, planner, pilot_config)
    noise = ActuatorNoise(**scenario.disturbance)
    log: list[str] = []

    def report(t: float, plan: Plan, kind: str):
        line = f"t={t:5.2f}s  {kind:8s}  iterations={len(plan.iterations):2d}  converged={plan.converged!s:5}  solve={plan.solve_time:.2f}s"
        log.append(line)
        if verbose:
            print(line)

    state = scenario.start.copy()
    plans = [pilot.initial_plan(state)]
    report(0.0, plans[0], "plan")

    times, states, commands, plan_index = [], [], [], []
    command = np.zeros(N_U)
    outcome, arrival, min_clear = "timeout", None, np.inf
    t, t_stop = 0.0, scenario.mission_time + 8.0
    while t <= t_stop + 1e-9:
        if arrival is None:
            command, new_plan = pilot.act(state, t, command)
            if new_plan is not None:
                plans.append(new_plan)
                report(t, new_plan, pilot.reason)
            command = clip_command(command, state, scenario.ship)
        times.append(t)
        states.append(state.copy())
        commands.append(command.copy())
        plan_index.append(len(plans) - 1)

        if arrival is None:
            clearance = ship_clearance(scenario, state, t)
            min_clear = min(min_clear, clearance)
            if clearance < 0:
                outcome = "collision"
                break
            if scenario.goal.reached(state, t):
                outcome, arrival = ("docked" if scenario.goal.dock else "arrived"), t
                t_stop = t + hold
                command = np.zeros(N_U)
                offset = state[:2] - scenario.goal.position_at(t)
                continue_from = state.copy()
        if arrival is None:
            state = rk4_step(state, noise(command, dt), dt, scenario.ship)
            state[6] = np.clip(state[6], -scenario.ship.steer_max, scenario.ship.steer_max)
        else:
            state = continue_from.copy()
            state[:2] = scenario.goal.position_at(t + dt) + offset
        t += dt

    if verbose:
        print(f"outcome={outcome}  arrival={arrival}  min clearance={min_clear:.2f} m  replans={len(plans) - 1}")
    return Episode(
        scenario=scenario,
        times=np.array(times),
        states=np.array(states),
        commands=np.array(commands),
        plans=plans,
        plan_index=np.array(plan_index),
        outcome=outcome,
        arrival_time=arrival,
        min_clearance=float(min_clear),
        log=log,
    )
