from dataclasses import dataclass, replace

import numpy as np

STATE = ("x", "y", "psi", "vx", "vy", "dpsi", "delta", "m")
INPUT = ("thrust", "ddelta")
N_X, N_U = len(STATE), len(INPUT)


@dataclass(frozen=True)
class ShipParams:
    m_wet: float = 2.5
    m_dry: float = 2.0
    inertia: float = 1.0
    l_front: float = 0.5
    l_nose: float = 0.8
    l_rear: float = 1.0
    half_width: float = 0.4
    nozzle_half_length: float = 0.2
    thrust_max: float = 3.0
    thrust_reverse: float = 1.2
    burn_rate: float = 0.01
    steer_max: float = np.deg2rad(60.0)
    steer_rate_max: float = np.deg2rad(45.0)
    speed_max: float = 4.5

    @property
    def bounding_radius(self) -> float:
        return max(
            self.l_front + self.l_nose,
            np.hypot(self.l_rear, self.half_width),
            self.l_rear + 2 * self.nozzle_half_length,
        )

    def nondimensional(self, length: float, mass: float) -> "ShipParams":
        return replace(
            self,
            m_wet=self.m_wet / mass,
            m_dry=self.m_dry / mass,
            inertia=self.inertia / (mass * length**2),
            l_front=self.l_front / length,
            l_nose=self.l_nose / length,
            l_rear=self.l_rear / length,
            half_width=self.half_width / length,
            nozzle_half_length=self.nozzle_half_length / length,
            thrust_max=self.thrust_max / (mass * length),
            thrust_reverse=self.thrust_reverse / (mass * length),
            burn_rate=self.burn_rate * length,
            speed_max=self.speed_max / length,
        )


def dynamics(x: np.ndarray, u: np.ndarray, p: ShipParams) -> np.ndarray:
    """Continuous-time dynamics, batched over leading dimensions. Velocities live in the body frame."""
    psi, vx, vy, dpsi, delta, m = (x[..., i] for i in range(2, 8))
    thrust, ddelta = u[..., 0], u[..., 1]
    c, s = np.cos(psi), np.sin(psi)
    return np.stack(
        [
            vx * c - vy * s,
            vx * s + vy * c,
            dpsi,
            np.cos(delta) * thrust / m + dpsi * vy,
            np.sin(delta) * thrust / m - dpsi * vx,
            -(p.l_rear / p.inertia) * np.sin(delta) * thrust,
            ddelta,
            -p.burn_rate * thrust,
        ],
        axis=-1,
    )


def jacobians(x: np.ndarray, u: np.ndarray, p: ShipParams) -> tuple[np.ndarray, np.ndarray]:
    psi, vx, vy, dpsi, delta, m = (x[..., i] for i in range(2, 8))
    thrust = u[..., 0]
    c, s = np.cos(psi), np.sin(psi)
    cd, sd = np.cos(delta), np.sin(delta)
    lever = p.l_rear / p.inertia

    A = np.zeros(x.shape[:-1] + (N_X, N_X))
    A[..., 0, 2] = -vx * s - vy * c
    A[..., 0, 3] = c
    A[..., 0, 4] = -s
    A[..., 1, 2] = vx * c - vy * s
    A[..., 1, 3] = s
    A[..., 1, 4] = c
    A[..., 2, 5] = 1.0
    A[..., 3, 4] = dpsi
    A[..., 3, 5] = vy
    A[..., 3, 6] = -sd * thrust / m
    A[..., 3, 7] = -cd * thrust / m**2
    A[..., 4, 3] = -dpsi
    A[..., 4, 5] = -vx
    A[..., 4, 6] = cd * thrust / m
    A[..., 4, 7] = -sd * thrust / m**2
    A[..., 5, 6] = -lever * cd * thrust

    B = np.zeros(x.shape[:-1] + (N_X, N_U))
    B[..., 3, 0] = cd / m
    B[..., 4, 0] = sd / m
    B[..., 5, 0] = -lever * sd
    B[..., 6, 1] = 1.0
    B[..., 7, 0] = -p.burn_rate
    return A, B


def rk4_step(x: np.ndarray, u: np.ndarray, dt: float, p: ShipParams) -> np.ndarray:
    k1 = dynamics(x, u, p)
    k2 = dynamics(x + 0.5 * dt * k1, u, p)
    k3 = dynamics(x + 0.5 * dt * k2, u, p)
    k4 = dynamics(x + dt * k3, u, p)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def clip_command(u: np.ndarray, x: np.ndarray, p: ShipParams) -> np.ndarray:
    thrust = np.clip(u[0], -p.thrust_reverse, p.thrust_max)
    ddelta = np.clip(u[1], -p.steer_rate_max, p.steer_rate_max)
    if (x[6] >= p.steer_max and ddelta > 0) or (x[6] <= -p.steer_max and ddelta < 0):
        ddelta = 0.0
    return np.array([thrust, ddelta])


def hull_outline(p: ShipParams) -> np.ndarray:
    """Ship hull polygon in the body frame (x forward)."""
    w, lf, ln, lr = p.half_width, p.l_front, p.l_nose, p.l_rear
    nose = [(lf + ln * np.cos(a), w * np.sin(a)) for a in np.linspace(-np.pi / 2, np.pi / 2, 9)]
    return np.array([(-lr, -w), (lf, -w)] + nose[1:-1] + [(lf, w), (-lr, w)])


def nozzle_outline(p: ShipParams, delta: float) -> np.ndarray:
    lt, wt = p.nozzle_half_length, 0.12
    local = np.array([(0.0, -wt), (-2 * lt, -1.6 * wt), (-2 * lt, 1.6 * wt), (0.0, wt)])
    c, s = np.cos(delta), np.sin(delta)
    return local @ np.array([[c, s], [-s, c]]) + np.array([-p.l_rear, 0.0])


def to_world(points: np.ndarray, x: float, y: float, psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return points @ np.array([[c, s], [-s, c]]) + np.array([x, y])
