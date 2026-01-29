import multiprocessing as mp
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon
from matplotlib.transforms import Bbox

from spacey.ship import hull_outline, nozzle_outline, to_world
from spacey.sim import Episode
from spacey.textures import LIGHT, PALETTES, shade_sphere, sphere_sprite, starfield
from spacey.world import heading_vector, rot90

ITERATE_CMAP = LinearSegmentedColormap.from_list("iterates", ["#5b4bd6", "#b14fd8", "#ff5fa2", "#ff9f5a", "#ffd166"])
TRAIL = "#62d6ff"
CONSTRAINT = "#ff5d8f"
TRUST = "#6fb8ff"
REPLAN = "#ffd27a"
TEXT = "#e9eef6"
MUTED = "#8e9bb0"
PANEL = (0.02, 0.03, 0.07, 0.62)
CARDS = {"right": (0.785, 0.09, 0.2, 0.32), "left": (0.015, 0.06, 0.2, 0.32)}


@dataclass
class RenderConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    speed: float = 2.0
    explain: bool = True
    title: bool = False
    explain_replans: int = 0
    cold_frames: int = 120
    replan_frames_per_iteration: int = 10
    trail_seconds: float = 7.0
    hold_end: float = 1.5
    workers: int = 12


@dataclass
class FrameSpec:
    t: float
    overlay: tuple[int, int, float] | None = None
    overlay_fade: float = 1.0
    explaining: int | None = None


def build_timeline(ep: Episode, cfg: RenderConfig) -> list[FrameSpec]:
    explained = [0] + _notable_replans(ep, cfg.explain_replans) if cfg.explain else []
    pending = {ep.plans[i].t0: i for i in explained}
    frames: list[FrameSpec] = []
    t, t_end, dt = 0.0, float(ep.times[-1]), cfg.speed / cfg.fps
    while t <= t_end + 1e-9:
        for t0 in sorted(pending):
            if t0 <= t + 1e-9:
                frames += _explain_frames(ep, pending.pop(t0), cfg)
        frames.append(FrameSpec(t))
        t += dt
    frames += [FrameSpec(t_end)] * int(cfg.hold_end * cfg.fps)
    return frames


def _notable_replans(ep: Episode, count: int) -> list[int]:
    """The converged replans whose new plan departs most from the remaining old one."""
    change = {}
    for i in range(1, len(ep.plans)):
        old, new = ep.plans[i - 1], ep.plans[i]
        if not new.converged or len(new.iterations) < 2:
            continue
        times = new.times[new.times <= old.t_end]
        old_xy = np.stack([np.interp(times, old.times, old.X[:, k]) for k in (0, 1)], axis=1)
        new_xy = np.stack([np.interp(times, new.times, new.X[:, k]) for k in (0, 1)], axis=1)
        change[i] = np.linalg.norm(old_xy - new_xy, axis=1).max()
    return sorted(sorted(change, key=change.get, reverse=True)[:count])


def _explain_frames(ep: Episode, plan_index: int, cfg: RenderConfig) -> list[FrameSpec]:
    plan = ep.plans[plan_index]
    n = len(plan.iterations)
    if plan_index == 0:
        per, hold, fade = int(np.clip(cfg.cold_frames // max(n, 1), 5, 18)), 0.8, 0.5
    else:
        per, hold, fade = cfg.replan_frames_per_iteration, 0.6, 0.4
    out = []
    for i in range(n):
        out += [FrameSpec(plan.t0, (plan_index, i, (k + 1) / per), explaining=plan_index) for k in range(per)]
    out += [FrameSpec(plan.t0, (plan_index, n - 1, 1.0), explaining=plan_index) for _ in range(int(hold * cfg.fps))]
    steps = int(fade * cfg.fps)
    out += [FrameSpec(plan.t0, (plan_index, n - 1, 1.0), overlay_fade=1 - (k + 1) / steps) for k in range(steps)]
    return out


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
        if self.cfg.title:
            self.title = self.fig.text(
                0.022, 0.952, self.scn.title, color=TEXT, fontsize=30, weight="bold", va="top", family="DejaVu Sans"
            )
            subtitle = self.fig.text(0.022, 0.895, self.scn.subtitle, color=MUTED, fontsize=15, va="top")
            self._backdrop([self.title, subtitle], lambda a: a)
        self.card = CARDS[self.scn.card]
        x, y, w, h = self.card
        self.inset = self.fig.add_axes((x + 0.035, y + 0.045, w - 0.05, 0.13))
        self.inset.set_zorder(1)
        self.inset.set_visible(False)

    def _backdrop(self, artists, add, pad=0.009, alpha=1.0):
        renderer = self.fig.canvas.get_renderer()
        box = Bbox.union([a.get_window_extent(renderer) for a in artists]).transformed(self.fig.transFigure.inverted())
        return self._panel(box.x0 - pad, box.y0 - pad * 1.6, box.width + 2 * pad, box.height + 3.2 * pad, add, alpha)

    def _panel(self, x, y, w, h, add, alpha=1.0):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.006",
            transform=self.fig.transFigure,
            fc=PANEL[:3] + (PANEL[3] * alpha,),
            ec=(1, 1, 1, 0.07 * alpha),
            lw=0.8,
            zorder=0.5,
        )
        return add(self.fig.add_artist(patch))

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
        plan_idx = spec.overlay[0] if spec.overlay else int(self.ep.plan_index[idx])
        plan = self.ep.plans[plan_idx]
        state = self.state_at(t)
        thrust = (
            0.0
            if spec.overlay and spec.overlay_fade >= 1
            else float(np.interp(t, self.ep.times, self.ep.commands[:, 0]))
        )

        self._draw_bodies(t, add)
        self._draw_trail(t, add)
        self._draw_replan_marks(t, add)
        overlay_on = spec.overlay is not None and spec.overlay_fade > 0
        if not overlay_on or spec.overlay_fade < 1:
            future = plan.times >= t
            pts = np.vstack([state[:2], plan.X[future, :2]])
            alpha = 0.6 * (1 - (spec.overlay_fade if overlay_on else 0))
            add(ax.plot(*pts.T, color="white", lw=1.4, alpha=alpha, ls=(0, (5, 4)), zorder=5)[0])
            add(ax.scatter(*plan.X[future, :2][::3].T, s=4, color="white", alpha=alpha * 0.8, lw=0, zorder=5))
        if overlay_on:
            self._draw_overlay(spec, add)
        self._draw_ship(state, thrust, t, add)
        self._draw_hud(spec, state, idx, add)

        self.fig.canvas.draw()
        frame = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        for a in artists:
            a.remove()
        self.inset.cla()
        self.inset.set_visible(False)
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

    def _draw_replan_marks(self, t, add):
        if not self.cfg.explain_replans:
            return
        t0 = np.array([p.t0 for p in self.ep.plans[1:] if p.t0 <= t + 1e-9])
        if len(t0) == 0:
            return
        flown = self.ep.states[self.ep.times <= t, :2]
        add(self.ax.plot(*flown.T, color=TRAIL, lw=1.0, alpha=0.18, zorder=3.8)[0])
        pts = np.stack([np.interp(t0, self.ep.times, self.ep.states[:, k]) for k in (0, 1)], axis=1)
        rgba = np.tile(to_rgba(REPLAN), (len(t0), 1))
        rgba[:, 3] = 0.9 * np.clip(1 - (t - t0) / self.cfg.trail_seconds, 0.6, 1)
        add(self.ax.scatter(*pts.T, s=46, facecolor="none", edgecolors=rgba, lw=1.4, zorder=4.9))
        add(self.ax.scatter(*pts.T, s=6, c=rgba, lw=0, zorder=4.9))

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

    def _draw_overlay(self, spec: FrameSpec, add):
        ax = self.ax
        plan_idx, it_idx, phase = spec.overlay
        plan = self.ep.plans[plan_idx]
        fade = spec.overlay_fade
        n = len(plan.iterations)
        it = plan.iterations[it_idx]
        color_of = lambda j: ITERATE_CMAP(j / max(n - 1, 1))

        if plan_idx > 0:
            old = self.ep.plans[plan_idx - 1]
            fading = 0.7 * fade * max(0.0, 1 - 1.5 * (it_idx + phase) / n)
            if fading > 0:
                rest = old.X[old.times >= plan.t0, :2]
                add(ax.plot(*rest.T, color="white", lw=1.4, alpha=fading, ls=(0, (5, 4)), zorder=4.4)[0])

        for j in range(it_idx):
            sol = plan.iterations[j].solution
            a = (0.12 + 0.3 * (j + 1) / max(it_idx, 1)) * fade
            add(ax.plot(*sol[:, :2].T, color=color_of(j), lw=1.2, alpha=a, zorder=4.4)[0])

        ref = it.reference[:, :2]
        add(
            ax.plot(
                *ref.T,
                color=TRUST,
                lw=2 * self.px(it.trust_radius),
                alpha=0.09 * fade,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=4.2,
            )[0]
        )
        add(ax.plot(*ref.T, color=TRUST, lw=1.0, alpha=0.25 * fade, zorder=4.25)[0])

        clearances = plan.clearances
        for m in range(min(len(clearances), self.n_drawn_obstacles)):
            centers = it.obstacle_centers[m]
            moving = m >= self.n_planets
            if not moving:
                add(
                    ax.add_patch(
                        Circle(
                            centers[0],
                            clearances[m],
                            fill=False,
                            ec=CONSTRAINT,
                            lw=1.0,
                            alpha=0.28 * fade,
                            ls=(0, (3, 4)),
                            zorder=4.3,
                        )
                    )
                )
            gaps = np.linalg.norm(ref - centers, axis=1) - clearances[m]
            nodes = [k for k in range(1, len(ref), 2) if gaps[k] < 3.0]
            for count, k in enumerate(nodes):
                nrm = it.obstacle_normals[m, k]
                tang = rot90(nrm)
                q = centers[k] + nrm * clearances[m]
                strength = fade * np.clip(1 - gaps[k] / 3.0, 0.15, 1)
                half = 1.0
                add(
                    ax.plot(
                        *np.array([q - half * tang, q + half * tang]).T,
                        color=CONSTRAINT,
                        lw=1.4,
                        alpha=0.9 * strength,
                        zorder=4.6,
                    )[0]
                )
                band = [q - half * tang, q + half * tang, q + half * tang - 0.45 * nrm, q - half * tang - 0.45 * nrm]
                add(ax.add_patch(Polygon(band, fc=CONSTRAINT, alpha=0.13 * strength, lw=0, zorder=4.55)))
                add(
                    ax.plot(
                        *np.array([ref[k], q]).T,
                        color=CONSTRAINT,
                        lw=0.7,
                        alpha=0.3 * strength,
                        ls=(0, (1, 2)),
                        zorder=4.5,
                    )[0]
                )
                if moving and count % 3 == 0:
                    add(
                        ax.add_patch(
                            Circle(
                                centers[k],
                                clearances[m],
                                fill=False,
                                ec=CONSTRAINT,
                                lw=0.8,
                                alpha=0.22 * strength,
                                ls=(0, (2, 3)),
                                zorder=4.3,
                            )
                        )
                    )

        add(ax.scatter(*ref.T, s=10, color="white", alpha=0.75 * fade, lw=0, zorder=4.7))
        ease = phase * phase * (3 - 2 * phase)
        sol = it.solution[:, :2]
        if it.accepted:
            add(
                ax.plot(
                    *sol.T, color=color_of(it_idx), lw=7, alpha=0.18 * ease * fade, solid_capstyle="round", zorder=4.75
                )[0]
            )
            add(ax.plot(*sol.T, color=color_of(it_idx), lw=2.4, alpha=ease * fade, zorder=4.8)[0])
        else:
            add(ax.plot(*sol.T, color="#ff5a5a", lw=1.6, alpha=0.8 * ease * fade, ls=(0, (4, 3)), zorder=4.8)[0])

    def _draw_hud(self, spec: FrameSpec, state, idx, add):
        fig, ep = self.fig, self.ep
        t = spec.t
        speed = np.hypot(state[3], state[4])
        replans = int(ep.plan_index[idx])
        lines = [f"t  {t:5.1f} s", f"speed  {speed:4.1f} m/s", f"replans  {replans}"]
        stats = add(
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
        self._backdrop([stats], add)

        legend = [(TRAIL, "-", "executed"), ("white", "--", "current plan")]
        if self.cfg.explain_replans:
            legend.append((REPLAN, "o", "replan"))
        if spec.overlay is not None and spec.overlay_fade > 0:
            legend = [
                (ITERATE_CMAP(0.6), "-", "SCvx iterates"),
                ("white", ".", "linearization points"),
                (CONSTRAINT, "-", "linearized keep-out constraints"),
                (TRUST, "s", "trust region"),
            ]
        widths = [0.05 + 0.0058 * len(label) for _, _, label in legend]
        x0 = 0.5 - sum(widths) / 2
        y = 0.035
        legend_artists = []
        for (color, style, label), w in zip(legend, widths):
            if style == "s":
                marker = add(
                    fig.add_artist(
                        plt.Rectangle(
                            (x0, y - 0.008), 0.022, 0.016, transform=fig.transFigure, fc=color, alpha=0.35, lw=0
                        )
                    )
                )
            elif style == "o":
                marker = add(
                    fig.add_artist(
                        plt.Line2D(
                            [x0 + 0.011], [y], transform=fig.transFigure, color=color, marker="o", ms=7, mfc="none", lw=0
                        )
                    )
                )
            elif style == ".":
                marker = add(
                    fig.add_artist(
                        plt.Line2D([x0 + 0.011], [y], transform=fig.transFigure, color=color, marker="o", ms=4, lw=0)
                    )
                )
            else:
                marker = add(
                    fig.add_artist(
                        plt.Line2D([x0, x0 + 0.022], [y, y], transform=fig.transFigure, color=color, lw=2.2, ls=style)
                    )
                )
            legend_artists.append(
                add(fig.text(x0 + 0.03, y, label, color=TEXT, fontsize=12.5, va="center", alpha=0.85))
            )
            legend_artists.append(marker)
            x0 += w
        self._backdrop(legend_artists, add)

        if spec.overlay is not None and spec.overlay_fade > 0:
            plan_idx, it_idx, phase = spec.overlay
            plan = ep.plans[plan_idx]
            it = plan.iterations[it_idx]
            fade = spec.overlay_fade
            head = "initial solve" if plan_idx == 0 else f"replan {plan_idx}"
            status = "rejected" if not it.accepted else ("accepted" if it.rho >= 0 else "accepted (min radius)")
            x, y, w, h = self.card
            self._panel(x, y, w, h, add, alpha=fade)
            add(
                fig.text(
                    x + 0.012,
                    y + h - 0.016,
                    f"SCvx  ·  {head}",
                    color=TEXT,
                    fontsize=16,
                    weight="bold",
                    va="top",
                    alpha=fade,
                )
            )
            lines = [
                f"iteration {it_idx + 1}/{len(plan.iterations)}  {status}",
                f"trust radius {it.trust_radius:4.1f} m   rho {it.rho:5.2f}",
            ]
            add(
                fig.text(
                    x + 0.012,
                    y + h - 0.058,
                    "\n".join(lines),
                    color=MUTED,
                    fontsize=12.5,
                    va="top",
                    family="DejaVu Sans Mono",
                    linespacing=1.5,
                    alpha=fade,
                )
            )
            self._draw_inset(plan, it_idx, fade)
        elif ep.arrival_time is not None and spec.t >= ep.arrival_time:
            word = "docked" if self.scn.goal.dock else "arrived"
            a = float(np.clip((spec.t - ep.arrival_time) / 0.6, 0, 1))
            banner = add(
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
            self._backdrop([banner], add, alpha=a)

    def _draw_inset(self, plan, it_idx, fade):
        ax = self.inset
        ax.set_visible(True)
        ax.set_facecolor((0, 0, 0, 0))
        defects = np.array([max(i.defect, 1e-6) for i in plan.iterations])
        ks = np.arange(1, len(defects) + 1)
        ax.semilogy(ks, defects, color=MUTED, lw=0.8, alpha=0.0)
        ax.semilogy(ks[: it_idx + 1], defects[: it_idx + 1], color=ITERATE_CMAP(0.7), lw=1.6, alpha=fade)
        colors = [
            ITERATE_CMAP(k / max(len(defects) - 1, 1)) if plan.iterations[k].accepted else "#ff5a5a"
            for k in range(it_idx + 1)
        ]
        ax.scatter(ks[: it_idx + 1], defects[: it_idx + 1], c=colors, s=14, zorder=3, alpha=fade)
        ax.set_xlim(0.5, len(defects) + 0.5)
        lo, hi = defects.min(), defects.max()
        ax.set_ylim(lo / 2, hi * 2)
        ax.set_title("dynamics defect", color=TEXT, fontsize=11, loc="left", alpha=fade)
        ax.set_xlabel("iteration", color=MUTED, fontsize=10, alpha=fade)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
        for spine in ax.spines.values():
            spine.set_color((0.55, 0.6, 0.7, 0.4 * fade))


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
