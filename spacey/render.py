import multiprocessing as mp
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Ellipse, Polygon

from spacey.ship import hull_outline, nozzle_outline, to_world
from spacey.sim import Episode
from spacey.textures import LIGHT, PALETTES, shade_sphere, sphere_sprite, starfield
from spacey.world import heading_vector, rot90

TRAIL = "#62d6ff"
TEXT = "#e9eef6"
MUTED = "#8e9bb0"


@dataclass
class RenderConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    speed: float = 1.0
    trail_seconds: float = 7.0
    hold_end: float = 2.0
    workers: int = 12


@dataclass
class FrameSpec:
    t: float


def build_timeline(ep: Episode, cfg: RenderConfig) -> list[FrameSpec]:
    t_end, dt = float(ep.times[-1]), cfg.speed / cfg.fps
    frames = [FrameSpec(t) for t in np.arange(0.0, t_end + 1e-9, dt)]
    return frames + [FrameSpec(t_end)] * int(cfg.hold_end * cfg.fps)


class Scene:
    def __init__(self, ep: Episode, cfg: RenderConfig):
        self.ep, self.cfg, self.scn = ep, cfg, ep.scenario
        xmin, xmax, ymin, ymax = self.scn.bounds
        self.extent = (xmin, xmax, ymin, ymax)
        self.ppm = cfg.width / (xmax - xmin)
        self.dpi = cfg.width / 19.2
        self.background = self._background()
        self.satellite_sprites = [
            sphere_sprite(s.radius * self.ppm, "moon" if i % 2 == 0 else "ice_moon", seed=11 + i, craters=4, pad=1.0)
            for i, s in enumerate(self.scn.satellites)
        ]
        self.asteroid_sprites = [
            sphere_sprite(a.radius * self.ppm * 1.05, "rock", seed=a.shape_seed % 1000, craters=5)
            for a in self.scn.asteroids
        ]
        self.asteroid_outlines = [a.outline() for a in self.scn.asteroids]
        self.hub_sprite = (
            sphere_sprite(self.scn.dock.hub_radius * self.ppm, "metal", seed=5, craters=3) if self.scn.dock else None
        )
        self.n_drawn_obstacles = (
            len(self.scn.planets) + len(self.scn.satellites) + len(self.scn.asteroids) + (1 if self.scn.dock else 0)
        )
        self.n_planets = len(self.scn.planets)
        self.fig = None

    def _background(self) -> np.ndarray:
        W, H = self.cfg.width, self.cfg.height
        img = starfield(W, H, seed=hash(self.scn.name) % 1000)
        xmin, xmax, ymin, ymax = self.extent
        for i, planet in enumerate(self.scn.planets):
            r_px = planet.radius * self.ppm
            cx = (planet.center[0] - xmin) * self.ppm
            cy = (ymax - planet.center[1]) * self.ppm
            reach = r_px * (1.75 if planet.ring else 1.6)
            x0, x1 = int(max(0, cx - reach)), int(min(W, cx + reach + 1))
            y0, y1 = int(max(0, cy - reach)), int(min(H, cy + reach + 1))
            if x0 >= x1 or y0 >= y1:
                continue
            u = (np.arange(x0, x1) + 0.5 - cx) / r_px
            v = -(np.arange(y0, y1) + 0.5 - cy) / r_px
            U, V = np.meshgrid(u, v)
            rgb, alpha, glow = shade_sphere(
                U, V, planet.palette, pixel=1 / r_px, seed=31 + i, bands=7.0 if i % 2 else 4.0
            )
            patch = img[y0:y1, x0:x1]
            patch += glow * (1 - alpha[..., None])
            if planet.ring:
                ring_rgb, ring_a, front = self._ring(U, V, planet.palette, r_px)
                back = ring_a * ~front
                patch[:] = patch * (1 - back[..., None]) + ring_rgb * back[..., None]
            patch[:] = patch * (1 - alpha[..., None]) + rgb * alpha[..., None]
            if planet.ring:
                fr = ring_a * front
                patch[:] = patch * (1 - fr[..., None]) + ring_rgb * fr[..., None]
        return np.clip(img, 0, 1)

    @staticmethod
    def _ring(U, V, palette, r_px):
        tilt = -0.42
        c, s = np.cos(tilt), np.sin(tilt)
        ru, rv = c * U + s * V, -s * U + c * V
        rho = np.hypot(ru, rv / 0.32)
        inner, outer = 1.18, 1.42
        edge = 1.0 / r_px
        a = np.clip((rho - inner) / edge, 0, 1) * np.clip((outer - rho) / edge, 0, 1)
        stripes = 0.55 + 0.3 * np.sin(rho * 70) + 0.15 * np.sin(rho * 23)
        a = a * np.clip(stripes, 0, 1) * 0.75
        base = np.array(to_rgb(PALETTES[palette][2]))
        lit = 0.6 + 0.4 * np.clip(0.5 + 0.5 * (ru * LIGHT[0] + rv * LIGHT[1]), 0, 1)
        return base * lit[..., None], a, rv < 0

    def _ensure_figure(self):
        if self.fig is not None:
            return
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=self.dpi)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(self.extent[0], self.extent[1])
        self.ax.set_ylim(self.extent[2], self.extent[3])
        self.ax.set_axis_off()
        self.ax.imshow(self.background, extent=self.extent, origin="upper", interpolation="nearest", zorder=0)
        for sat in self.scn.satellites:
            center = self.scn.planet(sat.planet).center
            self.ax.add_patch(
                Circle(center, sat.orbit_radius, fill=False, ec="#9fb3d1", lw=0.8, alpha=0.22, ls=(0, (4, 6)), zorder=1)
            )
        if not self.scn.goal.dock:
            g = self.scn.goal
            for r, a in ((g.pos_tol + 0.35, 0.10), (g.pos_tol + 0.15, 0.25), (g.pos_tol, 0.9)):
                self.ax.add_patch(Circle(g.position, r, fill=False, ec="#7af5e4", lw=1.6, alpha=a, zorder=2))
            tip = g.position + 1.4 * heading_vector(g.heading)
            self.ax.annotate(
                "", tip, g.position, arrowprops=dict(arrowstyle="-|>", color="#7af5e4", lw=1.4, alpha=0.8), zorder=2
            )
        self.title = self.fig.text(
            0.022, 0.952, self.scn.title, color=TEXT, fontsize=30, weight="bold", va="top", family="DejaVu Sans"
        )
        self.fig.text(0.022, 0.895, self.scn.subtitle, color=MUTED, fontsize=15, va="top")

    def px(self, meters: float) -> float:
        return meters * self.ppm * 72 / self.dpi

    def state_at(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.ep.times, col) for col in self.ep.states.T])

    def render(self, spec: FrameSpec) -> np.ndarray:
        self._ensure_figure()
        ax, t = self.ax, spec.t
        artists = []
        add = lambda a: artists.append(a) or a
        idx = min(int(np.searchsorted(self.ep.times, t + 1e-9)) - 1, len(self.ep.times) - 1)
        idx = max(idx, 0)
        plan = self.ep.plans[int(self.ep.plan_index[idx])]
        state = self.state_at(t)
        thrust = float(np.interp(t, self.ep.times, self.ep.commands[:, 0]))

        self._draw_bodies(t, add)
        self._draw_trail(t, add)
        future = plan.times >= t
        pts = np.vstack([state[:2], plan.X[future, :2]])
        add(ax.plot(*pts.T, color="white", lw=1.4, alpha=0.6, ls=(0, (5, 4)), zorder=5)[0])
        add(ax.scatter(*plan.X[future, :2][::3].T, s=4, color="white", alpha=0.5, lw=0, zorder=5))
        self._draw_ship(state, thrust, t, add)
        self._draw_hud(spec, state, idx, add)

        self.fig.canvas.draw()
        frame = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        for a in artists:
            a.remove()
        return frame

    def _sprite(self, img, center, radius, add, zorder=3, clip=None):
        im = self.ax.imshow(
            img,
            extent=(center[0] - radius, center[0] + radius, center[1] - radius, center[1] + radius),
            origin="upper",
            interpolation="bilinear",
            zorder=zorder,
        )
        if clip is not None:
            im.set_clip_path(clip)
        return add(im)

    def _draw_bodies(self, t, add):
        ax, scn = self.ax, self.scn
        for sat, sprite in zip(scn.satellites, self.satellite_sprites):
            self._sprite(sprite, scn.satellite_position(sat, t), sat.radius, add)
        for ast, sprite, outline in zip(scn.asteroids, self.asteroid_sprites, self.asteroid_outlines):
            c, s = np.cos(ast.spin * t), np.sin(ast.spin * t)
            center = ast.position(t)
            poly = outline @ np.array([[c, s], [-s, c]]) + center
            patch = add(ax.add_patch(Polygon(poly, closed=True, fc="none", ec="#2a221d", lw=0.8, zorder=3.1)))
            self._sprite(sprite, center, ast.radius * 1.05, add, clip=patch)
        if scn.dock is not None:
            self._draw_dock(t, add)

    def _draw_dock(self, t, add):
        ax, dock, scn = self.ax, self.scn.dock, self.scn
        e = heading_vector(scn.goal.heading)
        n = rot90(e)
        hub = dock.place(dock.hub_local, t)
        for side in (-1, 1):
            lo, hi = dock.panel_offsets
            w = dock.panel_size[1] / 2
            corners = [
                hub + side * lo * n - w * e,
                hub + side * hi * n - w * e,
                hub + side * hi * n + w * e,
                hub + side * lo * n + w * e,
            ]
            add(ax.add_patch(Polygon(corners, fc="#1d3a78", ec="#7ea6e0", lw=1.0, zorder=3)))
            for f in np.linspace(0, 1, 6)[1:-1]:
                a = hub + side * (lo + f * (hi - lo)) * n
                add(ax.plot(*np.array([a - w * e, a + w * e]).T, color="#5d84c4", lw=0.6, zorder=3.05)[0])
            add(
                ax.plot(
                    *np.array([hub + side * dock.hub_radius * 0.8 * n, hub + side * lo * n]).T,
                    color="#9aa6b8",
                    lw=2.0,
                    zorder=2.9,
                )[0]
            )
        self._sprite(self.hub_sprite, hub, dock.hub_radius, add, zorder=3.2)
        for wall in scn.dock_walls(t):
            add(
                ax.plot(
                    *wall.T,
                    color="#3b4352",
                    lw=self.px(scn.goal.wall_thickness) + 2.5,
                    solid_capstyle="round",
                    zorder=3.3,
                )[0]
            )
            add(
                ax.plot(
                    *wall.T, color="#c3ccd8", lw=self.px(scn.goal.wall_thickness), solid_capstyle="round", zorder=3.35
                )[0]
            )
        tips = [scn.dock_walls(t)[1][1], scn.dock_walls(t)[2][1]]
        blink = 0.5 + 0.5 * np.sin(6 * t)
        for tip in tips:
            add(ax.add_patch(Circle(tip, 0.32, color="#5cff9d", alpha=0.18 * blink, lw=0, zorder=3.4)))
            add(ax.add_patch(Circle(tip, 0.11, color="#5cff9d", alpha=0.9, lw=0, zorder=3.45)))

    def _draw_trail(self, t, add):
        mask = (self.ep.times <= t) & (self.ep.times >= t - self.cfg.trail_seconds)
        pts = np.vstack([self.ep.states[mask, :2], self.state_at(t)[:2]])
        if len(pts) < 3:
            return
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        f = np.linspace(0, 1, len(segs)) ** 1.5
        colors = np.zeros((len(segs), 4))
        colors[:, :3] = to_rgb(TRAIL)
        colors[:, 3] = 0.85 * f
        add(
            self.ax.add_collection(
                LineCollection(segs, colors=colors, linewidths=0.6 + 2.8 * f, capstyle="round", zorder=4)
            )
        )
        glow = colors.copy()
        glow[:, 3] *= 0.15
        add(
            self.ax.add_collection(
                LineCollection(segs, colors=glow, linewidths=2 + 8 * f, capstyle="round", zorder=3.9)
            )
        )

    def _draw_ship(self, state, thrust, t, add):
        ax, p = self.ax, self.scn.ship
        x, y, psi, delta = state[0], state[1], state[2], state[6]
        if thrust > 0.02:
            self._draw_flame(state, thrust / p.thrust_max, t, add)
        elif thrust < -0.02:
            level = -thrust / p.thrust_reverse
            for side in (-1, 1):
                base = to_world(np.array([[p.l_front + 0.2, side * p.half_width * 0.9]]), x, y, psi)[0]
                direction = np.array([np.cos(psi + side * 0.5), np.sin(psi + side * 0.5)])
                normal = rot90(direction)
                length = 0.25 + 0.6 * level * (1 + 0.15 * np.sin(57 * t + side))
                tri = [base + 0.07 * normal, base - 0.07 * normal, base + length * direction]
                add(ax.add_patch(Polygon(tri, fc="#9fd8ff", alpha=0.75, lw=0, zorder=6)))
                add(ax.add_patch(Circle(base, 0.18 + 0.2 * level, color="#9fd8ff", alpha=0.18, lw=0, zorder=5.9)))
        nozzle = to_world(nozzle_outline(p, delta), x, y, psi)
        add(ax.add_patch(Polygon(nozzle, fc="#4c5361", ec="#20242c", lw=1.0, zorder=6.5)))
        hull = to_world(hull_outline(p), x, y, psi)
        add(ax.add_patch(Polygon(hull, fc="#2a3140", lw=0, alpha=0.6, zorder=6.6, closed=True)))
        add(ax.add_patch(Polygon(hull, fc="#e4eaf2", ec="#6d7a8e", lw=1.2, zorder=6.7)))
        shade = np.array(
            [(-p.l_rear, -p.half_width), (p.l_front + 0.3, -p.half_width), (p.l_front + 0.3, -0.05), (-p.l_rear, -0.05)]
        )
        add(ax.add_patch(Polygon(to_world(shade, x, y, psi), fc="#9aa7ba", alpha=0.35, lw=0, zorder=6.75)))
        stripe = np.array([(-0.55, -p.half_width), (-0.3, -p.half_width), (-0.3, p.half_width), (-0.55, p.half_width)])
        add(ax.add_patch(Polygon(to_world(stripe, x, y, psi), fc="#ff8a3d", lw=0, zorder=6.8)))
        cockpit = to_world(np.array([[p.l_front + 0.22, 0.0]]), x, y, psi)[0]
        add(
            ax.add_patch(
                Ellipse(cockpit, 0.62, 0.36, angle=np.degrees(psi), fc="#1b2a44", ec="#8fb8e8", lw=0.8, zorder=6.9)
            )
        )
        glint = to_world(np.array([[p.l_front + 0.3, 0.07]]), x, y, psi)[0]
        add(ax.add_patch(Ellipse(glint, 0.2, 0.08, angle=np.degrees(psi), fc="#cfe6ff", alpha=0.8, lw=0, zorder=6.95)))

    def _draw_flame(self, state, level, t, add):
        ax, p = self.ax, self.scn.ship
        x, y, psi, delta = state[0], state[1], state[2], state[6]
        exit_local = np.array(
            [-p.l_rear - 2 * p.nozzle_half_length * np.cos(delta), -2 * p.nozzle_half_length * np.sin(delta)]
        )
        base = to_world(exit_local[None], x, y, psi)[0]
        direction = -np.array([np.cos(psi + delta), np.sin(psi + delta)])
        normal = rot90(direction)
        flicker = 1 + 0.12 * np.sin(53 * t) + 0.07 * np.sin(31 * t + 1.3)
        length = (0.35 + 1.9 * level) * flicker
        for scale, width, color, alpha, z in (
            (1.0, 0.2, "#ff6a2b", 0.55, 5.6),
            (0.68, 0.14, "#ffc35a", 0.85, 5.7),
            (0.36, 0.07, "#fff3d6", 0.95, 5.8),
        ):
            L = length * scale
            s = np.linspace(0, 1, 14)
            half = width * np.sqrt(1 - s) * (1 + 0.6 * s * (1 - s))
            left = base[None] + np.outer(s * L, direction) + np.outer(half, normal)
            right = base[None] + np.outer(s * L, direction) - np.outer(half, normal)
            add(ax.add_patch(Polygon(np.vstack([left, right[::-1]]), fc=color, alpha=alpha, lw=0, zorder=z)))
        for r, a in ((0.5 + 0.5 * level, 0.08), (0.28 + 0.3 * level, 0.15)):
            add(ax.add_patch(Circle(base + direction * 0.25 * length, r, color="#ff9b4a", alpha=a, lw=0, zorder=5.5)))

    def _draw_hud(self, spec: FrameSpec, state, idx, add):
        fig, ep = self.fig, self.ep
        t = spec.t
        speed = np.hypot(state[3], state[4])
        replans = int(ep.plan_index[idx])
        lines = [f"t  {t:5.1f} s", f"speed  {speed:4.1f} m/s", f"replans  {replans}"]
        add(
            fig.text(
                0.978,
                0.952,
                "\n".join(lines),
                color=TEXT,
                fontsize=14,
                family="DejaVu Sans Mono",
                ha="right",
                va="top",
                linespacing=1.6,
                alpha=0.9,
            )
        )

        legend = [(TRAIL, "-", "executed"), ("white", "--", "current plan")]
        widths = [0.05 + 0.0058 * len(label) for _, _, label in legend]
        x0 = 0.5 - sum(widths) / 2
        y = 0.035
        for (color, style, label), w in zip(legend, widths):
            if style == "s":
                add(
                    fig.add_artist(
                        plt.Rectangle(
                            (x0, y - 0.008), 0.022, 0.016, transform=fig.transFigure, fc=color, alpha=0.35, lw=0
                        )
                    )
                )
            elif style == ".":
                add(
                    fig.add_artist(
                        plt.Line2D([x0 + 0.011], [y], transform=fig.transFigure, color=color, marker="o", ms=4, lw=0)
                    )
                )
            else:
                add(
                    fig.add_artist(
                        plt.Line2D([x0, x0 + 0.022], [y, y], transform=fig.transFigure, color=color, lw=2.2, ls=style)
                    )
                )
            add(fig.text(x0 + 0.03, y, label, color=TEXT, fontsize=12.5, va="center", alpha=0.85))
            x0 += w

        if ep.arrival_time is not None and spec.t >= ep.arrival_time:
            word = "docked" if self.scn.goal.dock else "arrived"
            a = float(np.clip((spec.t - ep.arrival_time) / 0.6, 0, 1))
            add(
                fig.text(
                    0.5,
                    0.93,
                    f"{word}  ·  {ep.arrival_time:.1f} s",
                    color="#7af5e4",
                    fontsize=22,
                    ha="center",
                    va="top",
                    weight="bold",
                    alpha=a,
                )
            )



_SCENE: Scene | None = None


def _render_worker(spec: FrameSpec) -> bytes:
    return _SCENE.render(spec).tobytes()


def render_video(
    ep: Episode, out: Path, cfg: RenderConfig = RenderConfig(), frames: list[FrameSpec] | None = None
) -> Path:
    global _SCENE
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = frames if frames is not None else build_timeline(ep, cfg)
    _SCENE = Scene(ep, cfg)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{cfg.width}x{cfg.height}",
        "-r",
        str(cfg.fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    if cfg.workers > 1:
        with mp.get_context("fork").Pool(cfg.workers) as pool:
            for buf in pool.imap(_render_worker, frames, chunksize=4):
                proc.stdin.write(buf)
    else:
        for spec in frames:
            proc.stdin.write(_render_worker(spec))
    proc.stdin.close()
    proc.wait()
    return out


def render_still(ep: Episode, spec: FrameSpec, out: Path, cfg: RenderConfig = RenderConfig()) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = Scene(ep, cfg).render(spec)
    plt.imsave(out, frame)
    return out


def to_gif(video: Path, out: Path, width: int = 960, fps: int = 15, speed: float = 1.0) -> Path:
    filters = (
        f"setpts=PTS/{speed},fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", filters, "-loop", "0", str(out)], check=True
    )
    return out
