import argparse
import shutil
from pathlib import Path

from spacey.render import FrameSpec, RenderConfig, build_timeline, render_still, render_video, to_gif
from spacey.sim import simulate
from spacey.world import SCENARIO_DIR, Scenario

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ["slalom", "asteroids", "orbits", "dock"]


def demo(args):
    episode = simulate(Scenario.load(args.scenario))
    cfg = RenderConfig(width=960, height=540, speed=1.5, cold_frames=150, explain_replans=1)
    out = ROOT / "out" / f"demo_{args.scenario}.mp4"
    render_video(episode, out, cfg)
    print(f"wrote {out}")


def render(args):
    media, out = ROOT / "media", ROOT / "out"
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        print(f"== {name}")
        episode = simulate(Scenario.load(name))
        cfg = RenderConfig()
        frames = build_timeline(episode, cfg)
        video = render_video(episode, out / f"{name}.mp4", cfg, frames)
        to_gif(video, media / f"{name}.gif", width=960, fps=15, speed=1.6)
        render_still(episode, _key_frame(frames), media / f"{name}_scvx.png", cfg)
        render_still(
            episode, FrameSpec(float(episode.times[-1])), media / f"{name}_final.png", RenderConfig(trail_seconds=1e3)
        )
        if name == "dock":
            hero_cfg = RenderConfig(speed=2.0, cold_frames=140, explain_replans=0)
            hero = render_video(episode, out / "hero.mp4", hero_cfg)
            to_gif(hero, media / "hero.gif", width=900, fps=15)
    if args.copy_to:
        target = Path(args.copy_to).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        for f in [*out.glob("*.mp4"), *media.glob("*.gif"), *media.glob("*.png")]:
            shutil.copy2(f, target / f.name)


def _key_frame(frames: list[FrameSpec]) -> FrameSpec:
    solve = [f for f in frames if f.overlay and f.overlay[0] == 0 and f.overlay_fade >= 1]
    last = max(f.overlay[1] for f in solve)
    pick = [f for f in solve if f.overlay[1] == int(0.6 * last) and f.overlay[2] >= 1.0]
    return pick[0] if pick else solve[len(solve) // 2]


def main():
    parser = argparse.ArgumentParser(prog="spacey")
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="simulate one scenario and write a small preview video")
    p_demo.add_argument(
        "scenario", nargs="?", default="dock", choices=sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
    )
    p_demo.set_defaults(func=demo)
    p_render = sub.add_parser("render", help="render 1080p videos, GIFs and stills")
    p_render.add_argument("scenario", nargs="?", default="all")
    p_render.add_argument("--copy-to", default=None)
    p_render.set_defaults(func=render)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
