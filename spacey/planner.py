import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from spacey.discretization import FirstOrderHold
from spacey.ship import N_U, N_X
from spacey.world import Scenario


@dataclass(frozen=True)
class ScvxConfig:
    K: int = 80
    substeps: int = 6
    max_iterations: int = 30
    trust_radius: float = 0.2
    trust_radius_warm: float = 0.1
    trust_min: float = 0.05
    trust_max: float = 0.5
    rho0: float = 0.0
    rho1: float = 0.1
    rho2: float = 0.5
    shrink: float = 2.0
    grow: float = 2.0
    step_tol: float = 5e-3
    defect_tol: float = 4e-3
    w_slack: float = 1e3
    w_goal: float = 1.0
    w_smooth: float = 2.0
    w_thrust: float = 0.5
    angle_weight: float = 0.2
    w_prox: float = 300.0
    dock_nodes: int = 6
    funnel_nodes: int = 18
    funnel_slope: float = 0.5
    dock_heading_band: float = 0.06
    length_scale: float = 20.0
    mass_scale: float = 2.5
    solver: str = "CLARABEL"


@dataclass
class Iteration:
    reference: np.ndarray
    solution: np.ndarray
    trust_radius: float
    accepted: bool
    rho: float
    defect: float
    cost: float
    obstacle_centers: np.ndarray
    obstacle_normals: np.ndarray


@dataclass
class Plan:
    times: np.ndarray
    X: np.ndarray
    U: np.ndarray
    clearances: np.ndarray
    iterations: list[Iteration] = field(default_factory=list)
    converged: bool = False
    solve_time: float = 0.0

    @property
    def t0(self) -> float:
        return float(self.times[0])

    @property
    def t_end(self) -> float:
        return float(self.times[-1])

    def state_at(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.times, row) for row in self.X.T])

    def command_at(self, t: float) -> np.ndarray:
        if t > self.t_end:
            return np.zeros(N_U)
        return np.array([np.interp(t, self.times, row) for row in self.U.T])


class ScvxPlanner:
    """Successive convexification with a fixed horizon, FOH dynamics, linearized keep-out zones and a trust region."""

    def __init__(self, scenario: Scenario, config: ScvxConfig | None = None):
        self.scenario = scenario
        self.cfg = config or ScvxConfig(**scenario.planner)
        L, M = self.cfg.length_scale, self.cfg.mass_scale
        self.x_scale = np.array([L, L, 1.0, L, L, 1.0, 1.0, M])
        self.u_scale = np.array([M * L, 1.0])
        self.ship = scenario.ship.nondimensional(L, M)
        self.foh = FirstOrderHold(self.ship, self.cfg.K, self.cfg.substeps)
        self.n_obs = len(scenario.keep_out(np.zeros(1))[1])
        self.dock_nodes = self.cfg.dock_nodes if scenario.dock is not None else 0
        self.funnel_nodes = self.cfg.funnel_nodes if scenario.dock is not None else 0
        if scenario.dock is not None:
            psi = scenario.goal.heading
            self.dock_axes = np.array([[np.cos(psi), np.sin(psi)], [-np.sin(psi), np.cos(psi)]])
            self.corridor = scenario.dock.corridor_half_width / self.cfg.length_scale
        self._build_problem()

    def _build_problem(self):
        K, M, D = self.cfg.K, self.n_obs, self.dock_nodes
        ship, cfg, scn = self.ship, self.cfg, self.scenario
        L = cfg.length_scale

        self.trust_weights_x = np.diag([1.0, 1.0, cfg.angle_weight, 1.0, 1.0, cfg.angle_weight, cfg.angle_weight, 1.0])
        self.trust_weights_u = np.diag([1.0, cfg.angle_weight])
        X = cp.Variable((N_X, K))
        U = cp.Variable((N_U, K))
        nu = cp.Variable((N_X, K - 1))
        par = {
            "x_init": cp.Parameter(N_X),
            "u_init": cp.Parameter(N_U),
            "x_goal": cp.Parameter(6),
            "goal_track": cp.Parameter((2, K)),
            "X_ref": cp.Parameter((N_X, K)),
            "U_ref": cp.Parameter((N_U, K)),
            "trust": cp.Parameter(nonneg=True),
            "A": [cp.Parameter((N_X, N_X)) for _ in range(K - 1)],
            "B_minus": [cp.Parameter((N_X, N_U)) for _ in range(K - 1)],
            "B_plus": [cp.Parameter((N_X, N_U)) for _ in range(K - 1)],
            "z": cp.Parameter((N_X, K - 1)),
        }

        step_norms = cp.norm(
            cp.vstack([self.trust_weights_x @ (X - par["X_ref"]), self.trust_weights_u @ (U - par["U_ref"])]), 2, axis=0
        )
        s_bounds = cp.Variable((4, K - 1), nonneg=True)
        self.box = (np.array(scn.bounds) + np.array([1, -1, 1, -1]) * scn.ship.bounding_radius) / L
        xmin, xmax, ymin, ymax = self.box
        cons = [
            X[:, 0] == par["x_init"],
            U[:, 0] == par["u_init"],
            X[:6, -1] == par["x_goal"],
            U[:, -1] == 0,
            X[0, 1:] >= xmin - s_bounds[0],
            X[0, 1:] <= xmax + s_bounds[1],
            X[1, 1:] >= ymin - s_bounds[2],
            X[1, 1:] <= ymax + s_bounds[3],
            cp.abs(X[3:5, 1:]) <= ship.speed_max,
            cp.abs(X[6, 1:]) <= ship.steer_max,
            X[7, 1:] >= ship.m_dry,
            U[0] <= ship.thrust_max,
            U[0] >= -ship.thrust_reverse,
            cp.abs(U[1]) <= ship.steer_rate_max,
            step_norms <= par["trust"],
        ]
        for k in range(K - 1):
            cons.append(
                X[:, k + 1]
                == par["A"][k] @ X[:, k]
                + par["B_minus"][k] @ U[:, k]
                + par["B_plus"][k] @ U[:, k + 1]
                + par["z"][:, k]
                + nu[:, k]
            )

        slack = cp.sum(cp.abs(nu)) + cp.sum(s_bounds)
        if M:
            par["obs_nx"] = cp.Parameter((M, K))
            par["obs_ny"] = cp.Parameter((M, K))
            par["obs_d"] = cp.Parameter((M, K))
            s_obs = cp.Variable((M, K), nonneg=True)
            ones = np.ones((M, 1))
            cons.append(
                cp.multiply(par["obs_nx"], ones @ X[0:1]) + cp.multiply(par["obs_ny"], ones @ X[1:2])
                >= par["obs_d"] - s_obs
            )
            slack += cp.sum(s_obs)
        if D:
            F = self.funnel_nodes
            par["dock_center"] = cp.Parameter((2, F))
            s_dock = cp.Variable((3, F), nonneg=True)
            s_psi = cp.Variable(D, nonneg=True)
            fwd, lat = self._dock_coordinates(X[:2, -F:], par["dock_center"])
            cons += [
                fwd <= s_dock[0],
                cp.abs(lat) <= self.corridor - cfg.funnel_slope * fwd + s_dock[1],
                cp.abs(lat[-D:]) <= self.corridor + s_dock[2, -D:],
                cp.abs(X[2, -D:] - par["x_goal"][2]) <= cfg.dock_heading_band + s_psi,
            ]
            slack += cp.sum(s_dock) + cp.sum(s_psi)

        goal_cost = cp.sum(cp.norm(X[:2] - par["goal_track"], 2, axis=0)) / K
        smooth_cost = cp.sum_squares(cp.diff(U, axis=1)) * (K - 1) / K
        thrust_cost = cp.sum_squares(U[0]) / K
        objective = (
            cfg.w_prox * cp.sum_squares(step_norms)
            + cfg.w_slack * slack
            + cfg.w_goal * goal_cost
            + cfg.w_smooth * smooth_cost
            + cfg.w_thrust * thrust_cost
        )

        self.X, self.U, self.par = X, U, par
        self.problem = cp.Problem(cp.Minimize(objective), cons)
        assert self.problem.is_dpp()

    def solve(
        self,
        state: np.ndarray,
        t0: float,
        horizon: float,
        command: np.ndarray | None = None,
        warm_start: Plan | None = None,
    ) -> Plan:
        tic = time.perf_counter()
        cfg, K, scn = self.cfg, self.cfg.K, self.scenario
        times = t0 + np.linspace(0.0, horizon, K)
        t_final = horizon

        x_init = state / self.x_scale
        u_init = (np.zeros(N_U) if command is None else command) / self.u_scale
        goal = scn.goal.state_at(times[-1])
        goal[2] = state[2] + (goal[2] - state[2] + np.pi) % (2 * np.pi) - np.pi
        x_goal = goal / self.x_scale[:6]
        goal_track = (scn.goal.position_at(times) / cfg.length_scale).T

        centers, clearances = scn.keep_out(times)
        centers_s, clearances_s = centers / cfg.length_scale, clearances / cfg.length_scale
        dock_center = (
            (scn.goal.position_at(times[-self.funnel_nodes :]) / cfg.length_scale).T if self.dock_nodes else None
        )

        if warm_start is None:
            X_ref, U_ref = self._initial_guess(x_init, x_goal, t_final, centers_s, clearances_s)
            trust = cfg.trust_radius
        else:
            X_ref, U_ref = self._shifted_guess(warm_start, times, x_init, u_init)
            trust = cfg.trust_radius_warm

        p = self.par
        p["x_init"].value, p["u_init"].value, p["x_goal"].value = x_init, u_init, x_goal
        p["goal_track"].value = goal_track
        if dock_center is not None:
            p["dock_center"].value = dock_center

        merit = lambda X, U: self._merit(
            X, U, t_final, x_init, u_init, x_goal, goal_track, centers_s, clearances_s, dock_center
        )
        J_ref, defect_ref = merit(X_ref, U_ref)
        iterations, converged = [], False
        for _ in range(cfg.max_iterations):
            normals = self._set_linearization(X_ref, U_ref, t_final, centers_s, clearances_s, trust)
            try:
                self.problem.solve(solver=cfg.solver)
            except cp.SolverError:
                pass
            if self.X.value is None or self.problem.status not in ("optimal", "optimal_inaccurate"):
                trust /= cfg.shrink
                continue

            X, U = self.X.value.copy(), self.U.value.copy()
            J, defect = merit(X, U)
            predicted = J_ref - self.problem.value
            actual = J_ref - J
            step = np.max(np.linalg.norm(self.trust_weights_x @ (X - X_ref), axis=0))
            rho = actual / predicted if abs(predicted) > 1e-12 else 1.0
            small = step < cfg.step_tol and defect < cfg.defect_tol
            accepted = rho >= cfg.rho0 or small or trust <= cfg.trust_min
            iterations.append(
                Iteration(
                    reference=(X_ref.T * self.x_scale),
                    solution=(X.T * self.x_scale),
                    trust_radius=trust * cfg.length_scale,
                    accepted=accepted,
                    rho=float(rho),
                    defect=float(defect),
                    cost=float(J),
                    obstacle_centers=centers,
                    obstacle_normals=normals,
                )
            )
            if accepted:
                X_ref, U_ref, J_ref, defect_ref = X, U, J, defect
            if small and accepted:
                converged = True
                break
            if rho < cfg.rho1:
                trust = min(trust, step) / cfg.shrink
            elif rho >= cfg.rho2:
                trust = max(trust, cfg.grow * step)
            trust = float(np.clip(trust, cfg.trust_min, cfg.trust_max))

        return Plan(
            times=times,
            X=X_ref.T * self.x_scale,
            U=U_ref.T * self.u_scale,
            clearances=clearances,
            iterations=iterations,
            converged=converged,
            solve_time=time.perf_counter() - tic,
        )

    def _set_linearization(self, X_ref, U_ref, t_final, centers, clearances, trust) -> np.ndarray:
        lin = self.foh.linearize(X_ref, U_ref, t_final)
        p = self.par
        p["X_ref"].value, p["U_ref"].value, p["trust"].value = X_ref, U_ref, trust
        for k in range(self.cfg.K - 1):
            p["A"][k].value = lin.A[k]
            p["B_minus"][k].value = lin.B_minus[k]
            p["B_plus"][k].value = lin.B_plus[k]
        p["z"].value = lin.z.T
        if not self.n_obs:
            return np.zeros((0, self.cfg.K, 2))
        offset = X_ref[:2].T[None] - centers
        dist = np.linalg.norm(offset, axis=-1, keepdims=True)
        normals = np.where(dist > 1e-9, offset / np.maximum(dist, 1e-9), np.array([1.0, 0.0]))
        p["obs_nx"].value = normals[..., 0]
        p["obs_ny"].value = normals[..., 1]
        offsets = np.einsum("mkj,mkj->mk", normals, centers) + clearances[:, None]
        offsets[:, 0] = -1e3
        p["obs_d"].value = offsets
        return normals

    def _dock_coordinates(self, positions, centers):
        """Forward/lateral coordinates relative to the moving dock target (forward points into the bay)."""
        rel = positions - centers
        return self.dock_axes[0] @ rel, self.dock_axes[1] @ rel

    def _dock_violation(self, X, x_goal, dock_center) -> float:
        D, F, slope = self.dock_nodes, self.funnel_nodes, self.cfg.funnel_slope
        fwd, lat = self._dock_coordinates(X[:2, -F:], dock_center)
        return (
            np.maximum(fwd, 0).sum()
            + np.maximum(np.abs(lat) - self.corridor + slope * fwd, 0).sum()
            + np.maximum(np.abs(lat[-D:]) - self.corridor, 0).sum()
            + np.maximum(np.abs(X[2, -D:] - x_goal[2]) - self.cfg.dock_heading_band, 0).sum()
        )

    def _merit(self, X, U, t_final, x_init, u_init, x_goal, goal_track, centers, clearances, dock_center):
        cfg, K = self.cfg, self.cfg.K
        X_prop = self.foh.propagate_segments(X, U, t_final)
        defect = np.abs(X[:, 1:] - X_prop[:, 1:]).sum()
        xmin, xmax, ymin, ymax = self.box
        violation = defect + sum(
            np.maximum(v, 0).sum() for v in (xmin - X[0, 1:], X[0, 1:] - xmax, ymin - X[1, 1:], X[1, 1:] - ymax)
        )
        if len(clearances):
            dist = np.linalg.norm(X[:2].T[None] - centers, axis=-1)
            violation += np.maximum(clearances[:, None] - dist[:, 1:], 0.0).sum()
        if dock_center is not None:
            violation += self._dock_violation(X, x_goal, dock_center)
        cost = (
            cfg.w_slack * violation
            + cfg.w_goal * np.linalg.norm(X[:2] - goal_track, axis=0).sum() / K
            + cfg.w_smooth * np.sum(np.diff(U, axis=1) ** 2) * (K - 1) / K
            + cfg.w_thrust * np.sum(U[0] ** 2) / K
        )
        return cost, defect

    def _initial_guess(self, x_init, x_goal, t_final, centers, clearances):
        """Bowed line (or the scenario's guide polyline) from start to goal, pushed out of the keep-out zones."""
        K = self.cfg.K
        tau = np.linspace(0.0, 1.0, K)
        cruise = np.ones(K, bool)
        end = x_goal[:2]
        if self.dock_nodes:
            cruise[K - self.funnel_nodes :] = False
            end = x_goal[:2] - 6.0 / self.cfg.length_scale * self.dock_axes[0]
        n = cruise.sum()
        sigma = np.linspace(0.0, 1.0, n)
        progress = 3 * sigma**2 - 2 * sigma**3

        waypoints = [x_init[:2]] + [g / self.cfg.length_scale for g in self.scenario.guide] + [end]
        if len(waypoints) > 2:
            candidates = [_polyline(np.array(waypoints), progress)]
        else:
            direction = end - x_init[:2]
            normal = np.array([-direction[1], direction[0]]) / (np.linalg.norm(direction) + 1e-9)
            line = x_init[:2, None] + np.outer(direction, progress)
            candidates = [
                line + np.outer(normal, bow * np.sin(np.pi * sigma)) for bow in np.linspace(-0.4, 0.4, 17) + 0.01
            ]

        path = np.zeros((2, K))
        path[:, ~cruise] = end[:, None] + np.outer(x_goal[:2] - end, np.linspace(0, 1, K - n + 1)[1:])

        def penetration(candidate):
            dist = np.linalg.norm(candidate.T[None] - centers[:, cruise], axis=-1)
            return np.maximum(clearances[:, None] - dist, 0.0).sum()

        path[:, cruise] = min(candidates, key=penetration)
        for _ in range(60):
            for center, clearance in zip(centers, clearances):
                offset = path.T - center
                dist = np.linalg.norm(offset, axis=1)
                inside = (dist < 1.1 * clearance) & cruise
                path[:, inside] = (center[inside] + offset[inside] / dist[inside, None] * 1.1 * clearance).T
            smoothed = 0.5 * path[:, 1:-1] + 0.25 * (path[:, :-2] + path[:, 2:])
            path[:, 1:-1] = np.where(cruise[1:-1], smoothed, path[:, 1:-1])

        X = np.zeros((N_X, K))
        X[:2] = path
        X[2] = (1 - tau) * x_init[2] + tau * x_goal[2]
        velocity = np.gradient(path, tau, axis=1) / t_final
        c, si = np.cos(X[2]), np.sin(X[2])
        X[3] = c * velocity[0] + si * velocity[1]
        X[4] = -si * velocity[0] + c * velocity[1]
        X[:, 0], X[:6, -1] = x_init, x_goal
        X[7] = x_init[7]
        return X, np.zeros((N_U, K))

    def _shifted_guess(self, plan: Plan, times, x_init, u_init):
        X = np.empty((N_X, len(times)))
        for i, row in enumerate(plan.X.T):
            X[i] = np.interp(times, plan.times, row)
        U = np.stack([np.interp(times, plan.times, row, right=0.0) for row in plan.U.T])
        beyond = times > plan.t_end
        if beyond.any():
            v = self.scenario.goal.velocity
            X[:2, beyond] = plan.X[-1, :2, None] + np.outer(v, times[beyond] - plan.t_end)
        X = X / self.x_scale[:, None]
        U = U / self.u_scale[:, None]
        X[:, 0], U[:, 0] = x_init, u_init
        return X, U


def _polyline(points: np.ndarray, progress: np.ndarray) -> np.ndarray:
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    target = progress * lengths[-1]
    return np.stack([np.interp(target, lengths, points[:, i]) for i in range(2)])
