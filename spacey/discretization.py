from dataclasses import dataclass

import numpy as np

from spacey.ship import N_U, N_X, ShipParams, dynamics, jacobians


@dataclass
class LinearizedDynamics:
    """x[k+1] = A[k] x[k] + B_minus[k] u[k] + B_plus[k] u[k+1] + z[k]"""

    A: np.ndarray
    B_minus: np.ndarray
    B_plus: np.ndarray
    z: np.ndarray


class FirstOrderHold:
    """Exact first-order-hold discretization of the time-normalized dynamics around a reference.

    All K-1 segments are integrated at once with a batched RK4 over normalized time tau in [0, 1].
    """

    def __init__(self, params: ShipParams, K: int, substeps: int = 6):
        self.params = params
        self.K = K
        self.substeps = substeps
        self.dtau = 1.0 / (K - 1)

    def _input(self, U: np.ndarray, sigma: float) -> np.ndarray:
        return (1.0 - sigma) * U[:, :-1].T + sigma * U[:, 1:].T

    def linearize(self, X: np.ndarray, U: np.ndarray, t_final: float) -> LinearizedDynamics:
        n = self.K - 1
        x = X[:, :-1].T.copy()
        Phi = np.broadcast_to(np.eye(N_X), (n, N_X, N_X)).copy()
        Bm = np.zeros((n, N_X, N_U))
        Bp = np.zeros((n, N_X, N_U))
        z = np.zeros((n, N_X))
        state = (x, Phi, Bm, Bp, z)

        def derivative(state, sigma):
            x, Phi, _, _, _ = state
            u = self._input(U, sigma)
            f = t_final * dynamics(x, u, self.params)
            A, B = jacobians(x, u, self.params)
            A, B = t_final * A, t_final * B
            Phi_inv = np.linalg.inv(Phi)
            Phi_inv_B = Phi_inv @ B
            residual = f - np.einsum("kij,kj->ki", A, x) - np.einsum("kij,kj->ki", B, u)
            return (
                f,
                A @ Phi,
                Phi_inv_B * (1.0 - sigma),
                Phi_inv_B * sigma,
                np.einsum("kij,kj->ki", Phi_inv, residual),
            )

        h = self.dtau / self.substeps
        for i in range(self.substeps):
            sigma0 = i / self.substeps
            k1 = derivative(state, sigma0)
            k2 = derivative(_axpy(state, k1, h / 2), sigma0 + 0.5 / self.substeps)
            k3 = derivative(_axpy(state, k2, h / 2), sigma0 + 0.5 / self.substeps)
            k4 = derivative(_axpy(state, k3, h), sigma0 + 1.0 / self.substeps)
            state = tuple(s + h / 6.0 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(state, k1, k2, k3, k4))

        _, Phi, Bm, Bp, z = state
        return LinearizedDynamics(A=Phi, B_minus=Phi @ Bm, B_plus=Phi @ Bp, z=np.einsum("kij,kj->ki", Phi, z))

    def propagate_segments(self, X: np.ndarray, U: np.ndarray, t_final: float) -> np.ndarray:
        """Integrate the nonlinear dynamics over every segment, each starting from X[:, k]."""
        x = X[:, :-1].T.copy()
        h = self.dtau / self.substeps

        def f(x, sigma):
            return t_final * dynamics(x, self._input(U, sigma), self.params)

        for i in range(self.substeps):
            s0, s1 = i / self.substeps, (i + 0.5) / self.substeps
            k1 = f(x, s0)
            k2 = f(x + h / 2 * k1, s1)
            k3 = f(x + h / 2 * k2, s1)
            k4 = f(x + h * k3, (i + 1) / self.substeps)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return np.hstack([X[:, :1], x.T])


def _axpy(state, slope, h):
    return tuple(s + h * d for s, d in zip(state, slope))
