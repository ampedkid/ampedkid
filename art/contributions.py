"""Turns a year of GitHub contributions into an animated ridge. Usage: contributions.py calendar.json out.webp"""
import json
import sys

import numpy as np
from PIL import Image

W, H, SCALE, FRAMES = 800, 340, 2, 48
TAU = 2 * np.pi
HOT = [(0, "d3122f"), (.02, "ff3a1f"), (.05, "ff8a1c"), (.085, "ffc23a"), (.125, "ff6a5a"), (.17, "ff45b8"), (.25, "ff6be6"), (.33, "a04df5"), (.42, "2b7fe0")]
COLD = [(0, "3a1fd6"), (.02, "3d5bff"), (.05, "1fb6ff"), (.085, "4ff5e0"), (.125, "5a9bff"), (.17, "8a5bff"), (.25, "e04df5"), (.33, "ff4f9a"), (.42, "ff7a3a")]


def palette(stops, v):
    rgb = np.array([[int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] for _, h in stops])
    return np.stack([np.interp(v, [p for p, _ in stops], rgb[:, i]) for i in range(3)], -1)


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def blend(a, b, k):  # smooth minimum, so shapes melt together
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def noise(x, y, seed, freq):
    rng, z = np.random.default_rng(seed), 0
    for _ in range(6):
        a, q, p = rng.uniform(0, TAU), freq * rng.uniform(.6, 1.4), rng.uniform(0, TAU)
        z = z + np.sin(q * (x * np.cos(a) + y * np.sin(a)) + p)
    return z / 3.4


def read_calendar(path):
    weeks = json.load(open(path))["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    return [[d["contributionCount"] for d in w["contributionDays"]] for w in weeks]


def over(col, paint, amount):
    return col + (np.array(paint) - col) * amount[..., None]


def frame(weeks, t):
    w, h, m = W * SCALE, H * SCALE, 16
    y, x = np.mgrid[-m:h + m, -m:w + m].astype(np.float32) / w
    X, Y = x + .012 * noise(x, y, 1, 14), y + .012 * noise(x, y, 2, 14)
    n = len(weeks)
    totals = np.array([sum(k) for k in weeks], float)
    height = np.log1p(totals) / np.log1p(max(totals.max(), 12))  # log scale: quiet weeks still show
    at = (np.arange(n) + .5) / n
    line = np.linspace(-.1, 1.1, 1200)
    padded = zip([height[0], *height, height[-1]], [-.5 / n, *at, 1 + .5 / n])  # hold the ends level at the image edges
    lift = sum(a * np.exp(-((line - c) / .021) ** 2) for a, c in padded)
    lift = .17 * lift / max(lift.max(), 1)
    lift += .030 + .020 * np.sin(5 * line + 1) + .012 * np.sin(13 * line + TAU * t) + .008 * np.sin(23 * line - TAU * t)
    ridge = .325 - np.interp(X, line, lift)
    slope = np.interp(X, line, np.gradient(lift, line))
    body = (Y - ridge) / np.sqrt(1 + .8 * slope ** 2)
    depth = body
    best = sorted(((max(k), i) for i, k in enumerate(weeks) if k and max(k) > 0), reverse=True)[:9]  # busiest days float as drops
    for rank, (count, i) in enumerate(best):
        top = .325 - np.interp(at[i], line, lift)
        cy = max(.028, top - .050 - .012 * (rank % 3) + .007 * np.sin(TAU * t + rank * 1.9))
        r = .007 + .010 * np.log1p(count) / np.log1p(best[0][0])
        depth = -blend(-depth, np.hypot(X - at[i], Y - cy) - r, .016)
    edge_y = .392 + .008 * np.sin(9 * X + TAU * t) + .007 * np.sin(19 * X + 1 - TAU * t) + .004 * np.sin(33 * X + TAU * t)
    below = edge_y - Y  # a molten lower rim, so the bands are not sliced off flat
    depth = np.minimum(depth, below)
    f = body + .020 * noise(x, y, 5, 20) * smooth(.03, .12, body)
    lines = f * 42 - 2 * t
    grad = np.hypot(*np.gradient(f * 42)) + 1e-6
    wide = np.clip(.235 + .10 * noise(x, y, 8, 11), .12, .5) * 2 * smooth(.024, .060, np.minimum(body, below * 1.6))
    ink = np.clip((np.abs(lines % 1 - .5) * 2 - 1 + wide) / (2 * grad) + .5, 0, 1) * smooth(.03, .07, wide)
    k, edge = max(1, int(.0030 * w)), smooth(.05, .3, wide)
    red = np.roll(ink, (k // 2, k), (0, 1)) * edge  # misprint fringes
    blue = np.roll(ink, (-k // 2, -k), (0, 1)) * edge * (1 - red)
    warm = smooth(.25, .80, x + .05 * noise(x, y, 22, 6))[..., None]  # last year is cold, today is hot
    v = np.clip(np.minimum(f, below * 2.6) * 1.25, 0, 1)
    col = palette(COLD, v) * (1 - warm) + palette(HOT, v) * warm
    col = over(over(over(col, (.96, .05, .12), red), (.25, .78, 1), blue), (.035, .02, .05), ink)
    solid = np.clip(depth * w / 1.6 + .5, 0, 1)
    glow = np.exp(-np.clip(-depth, 0, None) / .014) * .38 * smooth(0, .03, y)
    halo = np.array([.25, .35, 1]) * (1 - warm) + np.array([1, .25, .12]) * warm
    alpha = solid + glow * (1 - solid)
    rgba = np.concatenate([col * solid[..., None] + halo * (glow * (1 - solid))[..., None], alpha[..., None]], -1)
    rgba = rgba[m:-m, m:-m].reshape(H, SCALE, W, SCALE, 4).mean((1, 3))
    a = rgba[..., 3:]
    out = np.concatenate([np.where(a > .004, rgba[..., :3] / np.maximum(a, 1e-4), 0), np.where(a > .012, a, 0)], -1)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8), "RGBA")


if __name__ == "__main__":
    calendar = read_calendar(sys.argv[1])
    frames = [frame(calendar, i / FRAMES) for i in range(FRAMES)]
    frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=125, loop=0, quality=48, alpha_quality=85, method=4, background=(0, 0, 0, 0))
