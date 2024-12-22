import numpy as np
import pytest

from spacey.planner import ScvxPlanner
from spacey.sim import simulate
from spacey.world import SCENARIO_DIR, Scenario

TWO_PLANETS = dict(
    name="test",
    bounds=[-24, 24, -13.5, 13.5],
    mission_time=20,
    start=dict(position=[-18, -8], heading=0.2),
    goal=dict(position=[18, 8], heading=0.0),
    planets=[dict(name="a", center=[0, 0], radius=3.0), dict(name="b", center=[-8, -4], radius=2.0)],
)


@pytest.mark.parametrize("path", sorted(SCENARIO_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_scenarios_load_with_a_clear_start(path):
    scenario = Scenario.load(path)
    centers, clearances = scenario.keep_out(np.zeros(1))
    distances = np.linalg.norm(centers[:, 0] - scenario.start[:2], axis=1)
    assert np.all(distances > clearances)


def test_scvx_converges_to_a_collision_free_dynamically_feasible_plan():
    scenario = Scenario.from_dict(TWO_PLANETS)
    plan = ScvxPlanner(scenario).solve(scenario.start, 0.0, scenario.mission_time)
    assert plan.converged
    assert plan.iterations[-1].defect < 4e-3
    centers, clearances = scenario.keep_out(plan.times)
    gaps = np.linalg.norm(plan.X[None, :, :2] - centers, axis=-1) - clearances[:, None]
    assert gaps.min() > -0.05
    np.testing.assert_allclose(plan.X[-1, :2], scenario.goal.position, atol=1e-6)


def test_closed_loop_flight_reaches_the_goal():
    scenario = Scenario.from_dict(TWO_PLANETS | dict(disturbance=dict(thrust=0.05, steer=0.02, seed=0)))
    episode = simulate(scenario, verbose=False)
    assert episode.outcome == "arrived"
    assert episode.min_clearance > 0
