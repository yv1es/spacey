<h1 align="center">spacey</h1>

<p align="center"><img src="media/hero.gif" alt="SCvx converging, then the ship weaving through planets and traffic into a dock" width="100%"></p>

**spacey** plans and flies a 2D spaceship with successive convexification (SCvx). The ship has a single gimballed
engine, so it can only push along its nose (or weakly backwards) and has to rotate to steer. SCvx turns this
nonconvex problem into a sequence of convex programs: the dynamics are linearized with an exact first-order-hold
discretization, every planet, moon and asteroid becomes a half-plane tangent to its keep-out circle, and a trust region
keeps each step honest. The ship flies the plan open loop under actuator noise and replans from its current state
whenever it drifts off or the plan gets stale. Each video opens with the first solve slowed down to show what happens inside
it, then flies the mission at 2x speed.

## Installation

Uses [pixi](https://pixi.sh). Tested on Linux.

```bash
git clone https://github.com/yv1es/spacey && cd spacey && pixi install
```

## Quick start

```bash
pixi run demo            # fly the slalom-to-dock scenario, writes a 540p preview to out/demo_slalom_dock.mp4
pixi run demo asteroids  # any scenario in scenarios/
pixi run render          # 1080p videos to out/, GIFs and stills to media/
pixi run demo moons --no-replan  # same flight without replanning: noise pushes the ship off and it misses the pad
pixi run test
```

## Scenarios

The hero clip (`slalom_dock`) is a single SCvx solve flown open loop, without noise and without replanning: the ship
weaves past three planets, an orbiting moon and fast and slow asteroids, then swings its nose around into a dock angled
away from the approach. `moons` is the opposite case: under actuator noise it has to replan its way through a ringed
planet with four moons on orbits of different speed and direction plus crossing asteroids. The clip pauses on the three
replans that change the plan most and rings on the trail mark every replan.

<p align="center"><img src="media/moons.gif" width="100%"></p>

| Planet slalom | Asteroid field |
|:-:|:-:|
| <img src="media/slalom.gif" width="100%"> | <img src="media/asteroids.gif" width="100%"> |
| **Orbital crossing** | **Docking** |
| <img src="media/orbits.gif" width="100%"> | <img src="media/dock.gif" width="100%"> |

Each scenario is a short YAML file in `scenarios/`: planets, moons on circular orbits, asteroids drifting on straight
lines (placed by hand or generated from a seeded `asteroid_field`), and either a target pad or a docking station that
may itself be moving. Scenarios can tune when the pilot replans (`pilot:`), turn replanning
off (`replan: false`) or drop actuator noise (omit `disturbance`).

<p align="center"><img src="media/slalom_dock_scvx.png" width="100%"></p>
<p align="center"><i>Inside one solve: earlier iterates fade from violet to gold, white dots are the linearization points,
pink segments are the keep-out circles linearized at those points, the blue band is the trust region, and the inset
tracks the dynamics defect per iteration.</i></p>

## How it works

- **Ship** (`spacey/ship.py`): state `x, y, psi, vx, vy, dpsi, delta, m` with body-frame velocities, inputs thrust and
  gimbal rate. Hand-written Jacobians, checked against finite differences in the tests. RK4 for simulation.
- **Discretization** (`spacey/discretization.py`): first-order hold on the time-normalized dynamics. All segments are
  integrated together with a batched RK4, including the state transition matrix.
- **Planner** (`spacey/planner.py`): one parametrized cvxpy problem, built once and re-solved with Clarabel.
  Virtual control and slack on every constraint keep each subproblem feasible. A step is accepted or rejected by
  comparing the predicted cost decrease with the actual one on the nonlinear dynamics, which also grows or shrinks
  the trust region. Docking adds an approach funnel, a narrow corridor between the arms and a heading band for the
  last nodes.
- **Pilot and simulator** (`spacey/sim.py`): flies the plan with first-order-hold commands, replans warm-started from the
  previous solution, checks collisions against the true hull.
- **Rendering** (`spacey/render.py`, `spacey/textures.py`): matplotlib plus procedurally shaded planets, piped to ffmpeg.

## Layout

```
spacey/      ship model, discretization, SCvx planner, simulator, scenario loader, renderer
scenarios/   slalom_dock, moons, slalom, asteroids, orbits, dock
tests/       dynamics, discretization and planner checks
media/       GIFs and stills used in this README
```

Began as a course project and extended.

## License

MIT
