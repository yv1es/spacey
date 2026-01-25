from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from spacey.ship import ShipParams

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def rot90(v: np.ndarray) -> np.ndarray:
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def heading_vector(psi: float) -> np.ndarray:
    return np.array([np.cos(psi), np.sin(psi)])


@dataclass
class Planet:
    name: str
    center: np.ndarray
    radius: float
    palette: str = "amber"
    ring: bool = False


@dataclass
class Satellite:
    planet: str
    orbit_radius: float
    radius: float
    period: float
    phase: float = 0.0

    @property
    def omega(self) -> float:
        return 2 * np.pi / self.period


@dataclass
class Asteroid:
    start: np.ndarray
    velocity: np.ndarray
    radius: float
    spin: float = 0.3
    shape_seed: int = 0

    def position(self, t: np.ndarray) -> np.ndarray:
        return self.start + np.multiply.outer(np.asarray(t, float), self.velocity)

    def outline(self) -> np.ndarray:
        rng = np.random.default_rng(self.shape_seed)
        n = 13
        angles = np.sort(rng.uniform(0, 2 * np.pi, n) + np.linspace(0, 2 * np.pi, n, endpoint=False)) % (2 * np.pi)
        angles.sort()
        radii = rng.uniform(0.72, 1.0, n)
        radii = 0.5 * radii + 0.25 * (np.roll(radii, 1) + np.roll(radii, -1))
        return self.radius * np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)


@dataclass
class Goal:
    position: np.ndarray
    heading: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    pos_tol: float = 0.4
    vel_tol: float = 0.3
    heading_tol: float = 0.15
    dock: bool = False
    bay_half_width: float = 1.0
    arm_length: float = 3.6
    wall_thickness: float = 0.18

    def position_at(self, t) -> np.ndarray:
        return self.position + np.multiply.outer(np.asarray(t, float), self.velocity)

    def state_at(self, t: float) -> np.ndarray:
        """Target as planner state [x, y, psi, vx, vy, dpsi] with body-frame velocity."""
        c, s = np.cos(self.heading), np.sin(self.heading)
        vx, vy = self.velocity
        return np.array([*self.position_at(t), self.heading, c * vx + s * vy, -s * vx + c * vy, 0.0])

    def reached(self, state: np.ndarray, t: float) -> bool:
        pos_err = np.linalg.norm(state[:2] - self.position_at(t))
        c, s = np.cos(state[2]), np.sin(state[2])
        v_world = np.array([c * state[3] - s * state[4], s * state[3] + c * state[4]])
        vel_err = np.linalg.norm(v_world - self.velocity)
        heading_err = abs((state[2] - self.heading + np.pi) % (2 * np.pi) - np.pi)
        return pos_err < self.pos_tol and vel_err < self.vel_tol and heading_err < self.heading_tol


class DockGeometry:
    """Docking bay in the dock frame: origin at the docked ship's center, x along the docked heading."""

    def __init__(self, goal: Goal, ship: ShipParams):
        self.goal = goal
        w, t = goal.bay_half_width, goal.wall_thickness
        self.wall_x = ship.l_front + ship.l_nose + 0.5
        self.tip_x = self.wall_x - goal.arm_length
        arm_y = w + t / 2
        self.walls_local = [
            np.array([[self.wall_x + t / 2, -arm_y - t / 2], [self.wall_x + t / 2, arm_y + t / 2]]),
            np.array([[self.wall_x, arm_y], [self.tip_x, arm_y]]),
            np.array([[self.wall_x, -arm_y], [self.tip_x, -arm_y]]),
        ]
        self.hub_local = np.array([self.wall_x + 1.7, 0.0])
        self.hub_radius = 1.4
        self.panel_offsets = (1.9, 4.3)
        self.panel_size = (2.4, 1.1)
        self.corridor_half_width = w - ship.half_width - 0.25
        arm_clear = ship.half_width + t / 2 + 0.06
        keep_out = [(np.array([self.wall_x, y]), self.wall_x - 0.1) for y in (-w, 0.0, w)]
        keep_out += [
            (np.array([x, s * arm_y]), arm_clear) for s in (-1, 1) for x in np.linspace(self.tip_x, self.wall_x, 7)
        ]
        panel_clear = ship.bounding_radius + 0.35 + 0.7
        keep_out += [(self.hub_local + np.array([0.0, s * y]), panel_clear) for s in (-1, 1) for y in (2.4, 3.8)]
        self.keep_out_local = keep_out

    def place(self, local: np.ndarray, t) -> np.ndarray:
        """Dock-frame points (..., 2) to world coordinates at time(s) t; a time array adds a leading axis."""
        e = heading_vector(self.goal.heading)
        origin = self.goal.position_at(t)
        world = local[..., :1] * e + local[..., 1:2] * rot90(e)
        if np.ndim(t) == 0:
            return origin + world
        return origin.reshape((-1,) + (1,) * (world.ndim - 1) + (2,)) + world


@dataclass
class Scenario:
    name: str
    title: str
    bounds: tuple[float, float, float, float]
    mission_time: float
    start: np.ndarray
    goal: Goal
    planets: list[Planet] = field(default_factory=list)
    satellites: list[Satellite] = field(default_factory=list)
    asteroids: list[Asteroid] = field(default_factory=list)
    disturbance: dict = field(default_factory=dict)
    planner: dict = field(default_factory=dict)
    card: str = "right"
    render: dict = field(default_factory=dict)
    replan: bool = True
    pilot: dict = field(default_factory=dict)
    subtitle: str = ""
    guide: list = field(default_factory=list)
    ship: ShipParams = field(default_factory=ShipParams)

    def __post_init__(self):
        self.dock = DockGeometry(self.goal, self.ship) if self.goal.dock else None
        self.ship_clearance = self.ship.bounding_radius + 0.35

    def planet(self, name: str) -> Planet:
        return next(p for p in self.planets if p.name == name)

    def satellite_position(self, sat: Satellite, t) -> np.ndarray:
        theta = sat.phase + sat.omega * np.asarray(t, float)
        offset = sat.orbit_radius * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        return self.planet(sat.planet).center + offset

    def keep_out(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Circular keep-out zones for the ship's center at the given times: centers (M, K, 2), clearances (M,)."""
        times = np.asarray(times, float)
        centers, clearances = [], []
        for p in self.planets:
            centers.append(np.broadcast_to(p.center, (len(times), 2)))
            clearances.append(p.radius + self.ship_clearance)
        for s in self.satellites:
            centers.append(self.satellite_position(s, times))
            clearances.append(s.radius + self.ship_clearance)
        for a in self.asteroids:
            centers.append(a.position(times))
            clearances.append(a.radius + self.ship_clearance)
        if self.dock is not None:
            centers.append(self.dock.place(self.dock.hub_local, times))
            clearances.append(self.dock.hub_radius + self.ship_clearance)
            for local, clearance in self.dock.keep_out_local:
                centers.append(self.dock.place(local, times))
                clearances.append(clearance)
        if not centers:
            return np.zeros((0, len(times), 2)), np.zeros(0)
        return np.stack(centers), np.array(clearances)

    def dock_walls(self, t: float) -> list[np.ndarray]:
        if self.dock is None:
            return []
        return [self.dock.place(w, t) for w in self.dock.walls_local]

    def bodies_at(self, t: float) -> list[tuple[np.ndarray, float]]:
        """Physical circular bodies (center, radius) used for collision checks."""
        bodies = [(p.center, p.radius) for p in self.planets]
        bodies += [(self.satellite_position(s, t), s.radius) for s in self.satellites]
        bodies += [(a.position(t), a.radius) for a in self.asteroids]
        if self.dock is not None:
            bodies.append((self.dock.place(self.dock.hub_local, t), self.dock.hub_radius))
            for y in (-3.8, -2.4, 2.4, 3.8):
                bodies.append((self.dock.place(self.dock.hub_local + np.array([0.0, y]), t), 0.7))
        return bodies

    @classmethod
    def load(cls, name_or_path: str | Path) -> "Scenario":
        path = Path(name_or_path)
        if not path.suffix:
            path = SCENARIO_DIR / f"{name_or_path}.yaml"
        return cls.from_dict(yaml.safe_load(path.read_text()))

    @classmethod
    def from_dict(cls, cfg: dict) -> "Scenario":
        arr = lambda v: np.asarray(v, float)
        start = cfg["start"]
        state = np.array(
            [
                *start["position"],
                start.get("heading", 0.0),
                *start.get("velocity", (0.0, 0.0)),
                0.0,
                0.0,
                ShipParams().m_wet,
            ]
        )
        goal_cfg = dict(cfg["goal"])
        goal = Goal(
            position=arr(goal_cfg.pop("position")),
            velocity=arr(goal_cfg.pop("velocity", (0.0, 0.0))),
            **goal_cfg,
        )
        planets = [Planet(center=arr(p.pop("center")), **p) for p in map(dict, cfg.get("planets", []))]
        satellites = [Satellite(**s) for s in cfg.get("satellites", [])]
        asteroids = [
            Asteroid(start=arr(a.pop("start")), velocity=arr(a.pop("velocity")), **a)
            for a in map(dict, cfg.get("asteroids", []))
        ]
        scenario = cls(
            name=cfg["name"],
            title=cfg.get("title", cfg["name"]),
            subtitle=cfg.get("subtitle", ""),
            bounds=tuple(cfg["bounds"]),
            mission_time=float(cfg["mission_time"]),
            start=state,
            goal=goal,
            planets=planets,
            satellites=satellites,
            asteroids=asteroids,
            disturbance=cfg.get("disturbance", {}),
            planner=cfg.get("planner", {}),
            card=cfg.get("card", "right"),
            render=cfg.get("render", {}),
            replan=cfg.get("replan", True),
            pilot=cfg.get("pilot", {}),
            guide=[arr(p) for p in cfg.get("guide", [])],
        )
        if "asteroid_field" in cfg:
            scenario.asteroids += generate_asteroid_field(scenario, **cfg["asteroid_field"])
        return scenario


def generate_asteroid_field(
    scenario: Scenario,
    count: int,
    region: tuple[float, float, float, float],
    radius: tuple[float, float] = (0.6, 1.5),
    speed: tuple[float, float] = (0.2, 0.9),
    seed: int = 0,
    keep_clear: float = 4.0,
) -> list[Asteroid]:
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, scenario.mission_time + 4.0, 60)
    start, goal_track = scenario.start[:2], scenario.goal.position_at(times)
    placed: list[Asteroid] = []
    for _ in range(count * 200):
        if len(placed) == count:
            break
        r = rng.uniform(*radius)
        heading = rng.uniform(0, 2 * np.pi)
        candidate = Asteroid(
            start=rng.uniform(region[0::2], region[1::2]),
            velocity=rng.uniform(*speed) * heading_vector(heading),
            radius=r,
            spin=rng.uniform(-0.6, 0.6),
            shape_seed=int(rng.integers(1 << 30)),
        )
        track = candidate.position(times)
        early = times < 5.0
        late = times > scenario.mission_time - 6.0
        if np.min(np.linalg.norm(track[early] - start, axis=1)) < r + keep_clear:
            continue
        if np.min(np.linalg.norm(track[late] - goal_track[late], axis=1)) < r + keep_clear:
            continue
        if any(np.linalg.norm(candidate.start - p.center) < p.radius + r + 2.0 for p in scenario.planets):
            continue
        if any(np.linalg.norm(candidate.start - a.start) < a.radius + r + 1.5 for a in placed):
            continue
        placed.append(candidate)
    return placed
