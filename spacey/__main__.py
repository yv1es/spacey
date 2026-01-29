import argparse
import shutil
from pathlib import Path

from spacey.render import FrameSpec, RenderConfig, build_timeline, render_still, render_video, to_gif
from spacey.sim import PilotConfig, simulate
from spacey.world import SCENARIO_DIR, Scenario

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ["slalom_dock", "moons", "slalom", "asteroids", "orbits", "dock"]


def _simulate(name, args):
    scenario = Scenario.load(name)
    if args.no_noise:
        scenario.disturbance = {}
    pilot = PilotConfig(**{**scenario.pilot, "replan": scenario.replan and not args.no_replan})
    return simulate(scenario, pilot_config=pilot)


def _suffix(args):
    return ("_noreplan" if args.no_replan else "") + ("_nonoise" if args.no_noise else "")


def demo(args):
    episode = _simulate(args.scenario, args)
    cfg = RenderConfig(width=960, height=540, title=args.title)
    out = ROOT / "out" / f"demo_{args.scenario}{_suffix(args)}.mp4"
    render_video(episode, out, cfg)
    print(f"wrote {out}")


def render(args):
    media, out = ROOT / "media", ROOT / "out"
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        print(f"== {name}")
        episode = _simulate(name, args)
        cfg = RenderConfig(title=args.title, **({} if args.no_replan else episode.scenario.render))
        frames = build_timeline(episode, cfg)
        video = render_video(episode, out / f"{name}{_suffix(args)}.mp4", cfg, frames)
        if _suffix(args):
            continue
        to_gif(video, media / f"{name}.gif", width=960, fps=15)
        render_still(episode, _key_frame(frames), media / f"{name}_scvx.png", cfg)
        if cfg.explain_replans:
            render_still(episode, _key_frame(frames, replan=True), media / f"{name}_replan.png", cfg)
        render_still(
            episode,
            FrameSpec(float(episode.times[-1])),
            media / f"{name}_final.png",
            RenderConfig(trail_seconds=1e3, title=args.title),
        )
        if name == "slalom_dock":
            to_gif(video, media / "hero.gif", width=900, fps=15)
    if args.copy_to:
        target = Path(args.copy_to).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        for f in [*(out / f"{n}.mp4" for n in names), *media.glob("*.gif"), *media.glob("*.png")]:
            shutil.copy2(f, target / f.name)


def _key_frame(frames: list[FrameSpec], replan: bool = False) -> FrameSpec:
    explained = sorted({f.overlay[0] for f in frames if f.overlay})
    plan = explained[1] if replan and len(explained) > 1 else 0
    solve = [f for f in frames if f.overlay and f.overlay[0] == plan and f.overlay_fade >= 1]
    last = max(f.overlay[1] for f in solve)
    pick = [f for f in solve if f.overlay[1] == int(0.6 * last) and f.overlay[2] >= 1.0]
    return pick[0] if pick else solve[len(solve) // 2]


def main():
    parser = argparse.ArgumentParser(prog="spacey")
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="simulate one scenario and write a small preview video")
    p_demo.add_argument(
        "scenario", nargs="?", default="slalom_dock", choices=sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
    )
    p_demo.set_defaults(func=demo)
    p_render = sub.add_parser("render", help="render 1080p videos, GIFs and stills")
    p_render.add_argument("scenario", nargs="?", default="all")
    p_render.add_argument("--copy-to", default=None)
    p_render.set_defaults(func=render)
    for p in (p_demo, p_render):
        p.add_argument("--no-replan", action="store_true", help="fly only the initial plan, open loop")
        p.add_argument("--no-noise", action="store_true", help="turn off actuator noise")
        p.add_argument("--title", action="store_true", help="show the scenario title and subtitle")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
