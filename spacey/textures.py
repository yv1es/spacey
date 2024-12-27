import numpy as np
from matplotlib.colors import to_rgb

LIGHT = np.array([-0.55, 0.6, 0.58]) / np.linalg.norm([-0.55, 0.6, 0.58])

PALETTES = {
    "amber": ("#f0a75a", "#5a2410", "#ffbf7a"),
    "teal": ("#46c2b2", "#082f3a", "#7af5e4"),
    "violet": ("#a486ea", "#22144a", "#c9b0ff"),
    "rose": ("#e8798a", "#3f1020", "#ffa3b2"),
    "ice": ("#b8d4ee", "#1e3550", "#d8ecff"),
    "rock": ("#8f8173", "#231d19", "#000000"),
    "metal": ("#c9d3df", "#2a323d", "#000000"),
    "moon": ("#b9b4ad", "#2b2a2c", "#000000"),
    "ice_moon": ("#bcd3e8", "#1f2f44", "#000000"),
}
AIRLESS = ("rock", "metal", "moon", "ice_moon")


def value_noise(shape: tuple[int, int], scale: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise in [0, 1] by bicubic-free bilinear upsampling of a coarse random grid."""
    h, w = shape
    gh, gw = max(2, h // scale + 2), max(2, w // scale + 2)
    grid = rng.random((gh, gw))
    y = np.linspace(0, gh - 1.001, h)
    x = np.linspace(0, gw - 1.001, w)
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = y - y0, x - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = grid[np.ix_(y0, x0)]
    b = grid[np.ix_(y0, x0 + 1)]
    c = grid[np.ix_(y0 + 1, x0)]
    d = grid[np.ix_(y0 + 1, x0 + 1)]
    return (a * (1 - fx) + b * fx) * (1 - fy[:, None]) + (c * (1 - fx) + d * fx) * fy[:, None]


def fractal_noise(shape, scales, rng) -> np.ndarray:
    out = sum(value_noise(shape, s, rng) / (i + 1) for i, s in enumerate(scales))
    out -= out.min()
    return out / out.max()


def shade_sphere(
    u: np.ndarray, v: np.ndarray, palette: str, pixel: float, seed: int = 0, bands: float = 0.0, craters: int = 0
):
    """Lit sphere on a grid of unit-radius coordinates. Returns rgb (H, W, 3), coverage alpha, and atmosphere glow."""
    base, dark, atmo = (np.array(to_rgb(c)) for c in PALETTES[palette])
    rng = np.random.default_rng(seed)
    d2 = u * u + v * v
    d = np.sqrt(d2)
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    lambert = np.clip(u * LIGHT[0] + v * LIGHT[1] + z * LIGHT[2], 0, 1)
    shade = 0.06 + 0.94 * lambert**0.9

    texture = fractal_noise(u.shape, [max(2, u.shape[0] // 6), max(2, u.shape[0] // 16)], rng) - 0.5
    if bands:
        tilt = 0.35
        lat = (v * np.cos(tilt) + u * np.sin(tilt)) / np.maximum(z, 0.15) ** 0.15
        texture = 0.6 * texture + 0.5 * np.sin(bands * np.pi * lat + 2.5 * texture)
    for _ in range(craters):
        cu, cv = rng.uniform(-0.7, 0.7, 2)
        cr = rng.uniform(0.08, 0.22)
        dist = np.hypot(u - cu, v - cv) / cr
        texture -= 0.3 * (dist < 1) * np.sqrt(np.clip(1 - dist, 0, 1))
        texture += 0.18 * np.exp(-((dist - 1.0) ** 2) * 20)
    albedo = np.clip(0.5 + 0.22 * texture, 0, 1)[..., None]
    color = dark + (base - dark) * albedo * 1.6
    rgb = np.clip(color * shade[..., None], 0, 1)
    rim = np.clip(1 - z, 0, 1) ** 3 * lambert**0.3
    if palette not in AIRLESS:
        rgb = np.clip(rgb + atmo * rim[..., None] * 0.45, 0, 1)
    spec = np.clip(u * LIGHT[0] + v * LIGHT[1] + z * LIGHT[2], 0, 1) ** 40 * 0.25
    rgb = np.clip(rgb + spec[..., None], 0, 1)
    alpha = np.clip((1 - d) / pixel + 0.5, 0, 1)
    glow = (
        np.exp(-np.clip(d - 1, 0, None) * 9) * (d > 1) * (0.4 + 0.6 * np.clip(u * LIGHT[0] + v * LIGHT[1] + 0.4, 0, 1))
    )
    glow = glow[..., None] * atmo * (0.0 if palette in AIRLESS else 0.55)
    return rgb, alpha, glow


def sphere_sprite(
    radius_px: float, palette: str, seed: int = 0, bands: float = 0.0, craters: int = 0, pad: float = 1.0
):
    """RGBA image of a lit sphere, square, covering [-pad*r, pad*r]^2."""
    n = max(8, int(np.ceil(2 * radius_px * pad)))
    lin = np.linspace(-pad, pad, n)
    u, v = np.meshgrid(lin, -lin)
    rgb, alpha, glow = shade_sphere(u, v, palette, pixel=2 * pad / n, seed=seed, bands=bands, craters=craters)
    glow_a = np.clip(glow.max(axis=-1), 0, 1)
    a = np.clip(alpha + glow_a * (1 - alpha), 0, 1)
    color = (rgb * alpha[..., None] + glow * (1 - alpha[..., None])) / np.maximum(a[..., None], 1e-6)
    return np.dstack([np.clip(color, 0, 1), a])


def starfield(width: int, height: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3))
    yy = np.linspace(0, 1, height)[:, None]
    img += np.array([0.012, 0.016, 0.035]) + np.array([0.01, 0.0, 0.02]) * yy[..., None]

    nebula = fractal_noise((height, width), [420, 210, 90, 40], rng)
    mask = fractal_noise((height, width), [700, 350], rng)
    tint_a, tint_b = np.array([0.05, 0.16, 0.22]), np.array([0.20, 0.07, 0.26])
    mix = np.clip(fractal_noise((height, width), [600], rng) * 1.4 - 0.2, 0, 1)[..., None]
    density = (np.clip(nebula * mask * 1.8 - 0.35, 0, 1) ** 1.6)[..., None]
    img += density * (tint_a * (1 - mix) + tint_b * mix) * 0.75

    n_stars = int(width * height / 900)
    xs, ys = rng.uniform(0, width, n_stars), rng.uniform(0, height, n_stars)
    brightness = rng.pareto(2.6, n_stars) * 0.18 + 0.05
    temps = rng.uniform(0, 1, n_stars)
    for x, y, b, t in zip(xs, ys, brightness, temps):
        color = np.array([0.8 + 0.2 * t, 0.85 + 0.1 * t, 1.0 - 0.25 * t]) * min(b, 1.5)
        size = 0.6 + 1.4 * min(b, 1.0)
        r = int(np.ceil(size * 3))
        x0, y0 = int(x), int(y)
        ys_, xs_ = np.mgrid[max(0, y0 - r) : min(height, y0 + r + 1), max(0, x0 - r) : min(width, x0 + r + 1)]
        g = np.exp(-((xs_ - x) ** 2 + (ys_ - y) ** 2) / (2 * (size * 0.55) ** 2))
        if b > 0.8:
            g += 0.08 * np.exp(-((xs_ - x) ** 2 + (ys_ - y) ** 2) / (2 * (size * 2.5) ** 2))
        img[ys_, xs_] += g[..., None] * color
    yy, xx = np.mgrid[0:height, 0:width]
    r = np.hypot((xx - width / 2) / (width / 2), (yy - height / 2) / (height / 2))
    img *= (1 - 0.35 * np.clip(r - 0.55, 0, None) ** 1.5)[..., None]
    top = np.clip(1 - yy / (0.16 * height), 0, 1) ** 2
    img *= (1 - 0.45 * top)[..., None]
    return np.clip(img, 0, 1)
