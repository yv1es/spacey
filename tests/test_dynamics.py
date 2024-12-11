import numpy as np

from spacey.discretization import FirstOrderHold
from spacey.ship import ShipParams, dynamics, jacobians, rk4_step


def random_state(rng, n=5):
    x = rng.normal(size=(n, 8))
    x[:, 7] = rng.uniform(2.0, 2.5, n)
    return x, rng.normal(size=(n, 2))


def test_jacobians_match_finite_differences():
    rng = np.random.default_rng(0)
    p = ShipParams()
    x, u = random_state(rng)
    A, B = jacobians(x, u, p)
    eps = 1e-6
    for i in range(8):
        dx = np.zeros(8)
        dx[i] = eps
        fd = (dynamics(x + dx, u, p) - dynamics(x - dx, u, p)) / (2 * eps)
        np.testing.assert_allclose(A[..., :, i], fd, atol=1e-6)
    for i in range(2):
        du = np.zeros(2)
        du[i] = eps
        fd = (dynamics(x, u + du, p) - dynamics(x, u - du, p)) / (2 * eps)
        np.testing.assert_allclose(B[..., :, i], fd, atol=1e-6)


def test_coasting_ship_moves_in_a_straight_line():
    p = ShipParams()
    x = np.array([0.0, 0.0, 0.3, 2.0, 0.0, 0.0, 0.0, 2.5])
    for _ in range(100):
        x = rk4_step(x, np.zeros(2), 0.05, p)
    np.testing.assert_allclose(x[:2], 10.0 * np.array([np.cos(0.3), np.sin(0.3)]), atol=1e-9)


def test_first_order_hold_reproduces_nonlinear_propagation_at_the_reference():
    rng = np.random.default_rng(1)
    p = ShipParams().nondimensional(20.0, 2.5)
    K = 12
    X = rng.normal(scale=0.1, size=(8, K))
    X[7] = 1.0
    U = rng.normal(scale=0.05, size=(2, K))
    foh = FirstOrderHold(p, K, substeps=8)
    lin = foh.linearize(X, U, 6.0)
    predicted = (
        np.einsum("kij,jk->ik", lin.A, X[:, :-1])
        + np.einsum("kij,jk->ik", lin.B_minus, U[:, :-1])
        + np.einsum("kij,jk->ik", lin.B_plus, U[:, 1:])
        + lin.z.T
    )
    np.testing.assert_allclose(predicted, foh.propagate_segments(X, U, 6.0)[:, 1:], atol=1e-6)
