#!/home/user/EPs/.venv/bin/python
"""AROX EP002 renderer v2 — per-frame animated compositor.

Renders EVERY frame in Python: eased Ken Burns camera, sine micro-drift,
breathing rotation, procedural FX (twinkling stars, dust, light waves,
ignitions, pulses, threads, vortex, radial drift, breathe/sink), bloom,
vignette, colour grade, ANIMATED film grain. Dissolves alpha-blended
in-compositor. ffmpeg only muxes the raw pipe with narration + SFX.

Usage: render_clips.py [1 2 3 ...]   (default: all clips in episode.json)
Skips clips whose keyframes are not generated yet (reports them).
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path("/home/user/EPs/my-series/ep002-the-first-breath")
KEY = ROOT / "keyframes"
AUD = ROOT / "audio"
SFX = AUD / "sfx"
OUT = ROOT / "clips"
OUT.mkdir(exist_ok=True)

EP = json.loads((ROOT / "episode.json").read_text())
CUES = json.loads((AUD / "cues.json").read_text())

W, H, FPS = 1080, 1920, 30
DISS = 0.5
DISS_LAST_EXTRA = {}

SHOTS = {
    1: ["k01_three_stand.png", "k02_young_universe.png", "k03_hand_raise.png",
        "k04_light_wave.png"],
    2: ["k05_stars_awaken.png", "k06_worlds_form.png", "k07_wonder_close.png",
        "k08_lingering_light.png"],
    3: ["k09_he_watches.png", "k10_palm_star.png", "k11_star_shine.png",
        "k12_she_turns.png"],
    4: ["k13_no_words.png", "k14_unspoken_thread.png", "k15_third_watches.png",
        "k16_her_power.png"],
    5: ["k17_cosmic_formation.png", "k18_three_forces.png", "k19_destines.png",
        "k20_together.png"],
    6: ["k21_pull_away.png", "k22_vast_universe.png", "k23_first_breath.png",
        "k24_awaken_ripple.png", "k25_to_black.png"],
}

MOTION = {
    (1, 0): (1.04, 1.10, 0.00, 0.30, 0.0030), (1, 1): (1.10, 1.04, -0.40, -0.10, -0.0035),
    (1, 2): (1.03, 1.13, 0.10, -0.25, 0.0028), (1, 3): (1.06, 1.14, -0.45, 0.15, -0.0030),
    (2, 0): (1.05, 1.12, 0.35, -0.15, 0.0032), (2, 1): (1.14, 1.05, 0.00, 0.20, -0.0028),
    (2, 2): (1.04, 1.12, 0.05, -0.20, 0.0030), (2, 3): (1.12, 1.04, -0.20, 0.25, -0.0034),
    (3, 0): (1.04, 1.11, -0.25, -0.10, 0.0026), (3, 1): (1.05, 1.15, 0.15, -0.30, -0.0030),
    (3, 2): (1.06, 1.16, 0.00, -0.35, 0.0034), (3, 3): (1.13, 1.05, 0.30, 0.10, -0.0030),
    (4, 0): (1.04, 1.10, 0.00, 0.00, 0.0024), (4, 1): (1.08, 1.14, 0.00, -0.15, -0.0032),
    (4, 2): (1.05, 1.12, -0.30, -0.10, 0.0030), (4, 3): (1.12, 1.05, 0.15, 0.20, -0.0028),
    (5, 0): (1.04, 1.14, 0.00, -0.35, 0.0036), (5, 1): (1.13, 1.05, 0.00, 0.15, -0.0030),
    (5, 2): (1.05, 1.13, -0.20, -0.15, 0.0034), (5, 3): (1.10, 1.04, 0.20, 0.10, -0.0026),
    (6, 0): (1.02, 1.18, 0.00, 0.35, 0.0030), (6, 1): (1.16, 1.03, -0.15, -0.20, -0.0032),
    (6, 2): (1.05, 1.11, 0.00, 0.00, 0.0024), (6, 3): (1.10, 1.05, 0.10, 0.10, -0.0028),
    (6, 4): (1.06, 1.12, 0.00, -0.20, 0.0026),
}

FX = {
    (1, 0): [{"t": "stars", "n": 70, "seed": 101, "size": 2.2, "tw": 0.7},
             {"t": "breathe", "amp": 0.03, "period": 6.0}],
    (1, 1): [{"t": "stars", "n": 130, "seed": 102, "size": 2.6, "tw": 1.1},
             {"t": "dust", "n": 26, "seed": 103, "size": 9.0}],
    (1, 2): [{"t": "stars", "n": 60, "seed": 104, "size": 2.0, "tw": 0.8},
             {"t": "pulse", "x": 0.62, "y": 0.30, "color": (255, 244, 214),
              "r": 120, "period": 3.2, "gain": 0.5, "grow": 1.6}],
    (1, 3): [{"t": "wave", "ox": 0.30, "y0": 0.46, "speed": 0.62, "width": 90,
              "color": (255, 246, 220), "start": 0.0, "wdur": 6.5},
             {"t": "stars", "n": 55, "seed": 105, "size": 2.0, "tw": 1.0}],
    (2, 0): [{"t": "ignite", "n": 16, "seed": 201, "spread": 5.2, "path": "wave",
              "color": (255, 250, 235)},
             {"t": "wave", "ox": 0.16, "y0": 0.40, "speed": 0.75, "width": 70,
              "color": (255, 246, 220), "start": -1.0, "wdur": 5.5, "gain": 0.5}],
    (2, 1): [{"t": "vortex", "cx": 0.50, "cy": 0.52, "arms": 2, "rmax": 0.42,
              "rot": 0.55, "color": (255, 236, 200), "gain": 0.75},
             {"t": "dust", "n": 34, "seed": 202, "size": 7.0, "infall": 0.4}],
    (2, 2): [{"t": "pulse", "x": 0.50, "y": 0.38, "color": (255, 240, 205),
              "r": 170, "period": 4.0, "gain": 0.55, "grow": 1.3},
             {"t": "stars", "n": 70, "seed": 203, "size": 2.3, "tw": 0.9}],
    (2, 3): [{"t": "dust", "n": 30, "seed": 204, "size": 8.0, "rise": 1.0},
             {"t": "stars", "n": 65, "seed": 205, "size": 2.1, "tw": 0.8}],
    (3, 0): [{"t": "stars", "n": 80, "seed": 301, "size": 2.3, "tw": 0.85},
             {"t": "pulse", "x": 0.30, "y": 0.42, "color": (214, 232, 255),
              "r": 130, "period": 4.4, "gain": 0.35, "grow": 1.2}],
    (3, 1): [{"t": "flicker", "x": 0.52, "y": 0.40, "color": (220, 240, 255),
              "r": 95, "seed": 302, "gain": 0.85, "settle": 4.5},
             {"t": "stars", "n": 55, "seed": 303, "size": 2.0, "tw": 0.9}],
    (3, 2): [{"t": "pulse", "x": 0.52, "y": 0.36, "color": (230, 245, 255),
              "r": 200, "period": 3.0, "gain": 0.85, "grow": 2.0},
             {"t": "stars", "n": 50, "seed": 304, "size": 2.0, "tw": 1.0}],
    (3, 3): [{"t": "pulse", "x": 0.36, "y": 0.44, "color": (255, 242, 210),
              "r": 150, "period": 3.6, "gain": 0.5, "grow": 1.4},
             {"t": "stars", "n": 60, "seed": 305, "size": 2.2, "tw": 0.85}],
    (4, 0): [{"t": "stars", "n": 75, "seed": 401, "size": 2.2, "tw": 0.8},
             {"t": "pulse", "x": 0.34, "y": 0.46, "color": (255, 240, 208),
              "r": 110, "period": 4.6, "gain": 0.4, "grow": 1.1},
             {"t": "pulse", "x": 0.66, "y": 0.44, "color": (216, 236, 255),
              "r": 110, "period": 4.6, "phase": 2.1, "gain": 0.4, "grow": 1.1}],
    (4, 1): [{"t": "thread", "x0": 0.34, "y0": 0.47, "x1": 0.66, "y1": 0.45,
              "ca": (255, 238, 200), "cb": (214, 238, 255), "start": 0.3, "dur": 3.2},
             {"t": "stars", "n": 55, "seed": 402, "size": 2.0, "tw": 0.75}],
    (4, 2): [{"t": "pulse", "x": 0.50, "y": 0.60, "color": (206, 186, 255),
              "r": 140, "period": 3.4, "gain": 0.6, "grow": 1.8},
             {"t": "dust", "n": 24, "seed": 403, "size": 7.5, "rise": 0.7}],
    (4, 3): [{"t": "pulse", "x": 0.26, "y": 0.55, "color": (255, 238, 200),
              "r": 105, "period": 3.8, "gain": 0.5, "grow": 1.2},
             {"t": "pulse", "x": 0.50, "y": 0.44, "color": (216, 238, 255),
              "r": 105, "period": 3.8, "phase": 1.3, "gain": 0.5, "grow": 1.2},
             {"t": "pulse", "x": 0.74, "y": 0.56, "color": (208, 190, 255),
              "r": 105, "period": 3.8, "phase": 2.6, "gain": 0.5, "grow": 1.2}],
    (5, 0): [{"t": "vortex", "cx": 0.50, "cy": 0.46, "arms": 3, "rmax": 0.55,
              "rot": 0.85, "color": (230, 214, 255), "gain": 0.95, "sparkle": 1},
             {"t": "stars", "n": 60, "seed": 501, "size": 2.1, "tw": 1.1}],
    (5, 1): [{"t": "pulse", "x": 0.24, "y": 0.56, "color": (255, 238, 200),
              "r": 120, "period": 3.6, "gain": 0.6, "grow": 1.3},
             {"t": "pulse", "x": 0.50, "y": 0.44, "color": (216, 238, 255),
              "r": 120, "period": 3.6, "phase": 1.2, "gain": 0.6, "grow": 1.3},
             {"t": "pulse", "x": 0.76, "y": 0.57, "color": (208, 190, 255),
              "r": 120, "period": 3.6, "phase": 2.4, "gain": 0.6, "grow": 1.3}],
    (5, 2): [{"t": "thread", "x0": 0.24, "y0": 0.56, "x1": 0.50, "y1": 0.44,
              "ca": (255, 238, 200), "cb": (216, 238, 255), "start": 0.4, "dur": 4.2,
              "arc": -0.12},
             {"t": "thread", "x0": 0.50, "y0": 0.44, "x1": 0.76, "y1": 0.57,
              "ca": (216, 238, 255), "cb": (208, 190, 255), "start": 1.4, "dur": 4.2,
              "arc": 0.10},
             {"t": "thread", "x0": 0.76, "y0": 0.57, "x1": 0.24, "y1": 0.56,
              "ca": (208, 190, 255), "cb": (255, 238, 200), "start": 2.4, "dur": 4.2,
              "arc": 0.14}],
    (5, 3): [{"t": "pulse", "x": 0.24, "y": 0.56, "color": (255, 238, 200),
              "r": 130, "period": 4.2, "gain": 0.65, "grow": 1.2},
             {"t": "pulse", "x": 0.50, "y": 0.44, "color": (216, 238, 255),
              "r": 130, "period": 4.2, "phase": 1.2, "gain": 0.65, "grow": 1.2},
             {"t": "pulse", "x": 0.76, "y": 0.57, "color": (208, 190, 255),
              "r": 130, "period": 4.2, "phase": 2.4, "gain": 0.65, "grow": 1.2}],
    (6, 0): [{"t": "radial", "n": 90, "seed": 601, "speed": 1.5, "size": 2.4}],
    (6, 1): [{"t": "stars", "n": 150, "seed": 602, "size": 2.5, "tw": 0.9},
             {"t": "breathe", "amp": 0.04, "period": 7.0}],
    (6, 2): [{"t": "breathe", "amp": 0.075, "period": 4.0},
             {"t": "stars", "n": 120, "seed": 603, "size": 2.4, "tw": 1.2}],
    (6, 3): [{"t": "ignite", "n": 22, "seed": 604, "spread": 7.5, "path": "frame",
              "color": (255, 250, 235)},
             {"t": "stars", "n": 110, "seed": 605, "size": 2.3, "tw": 1.0}],
    (6, 4): [{"t": "sink", "start": 0.3, "dur": 2.4},
             {"t": "stars", "n": 90, "seed": 606, "size": 2.2, "tw": 0.8, "die": 1.6}],
}


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def make_glow(size=96, sigma=14.0):
    ax = np.arange(size) - size / 2 + 0.5
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    return g.astype(np.float32)


GLOW = make_glow()
GLOW_S = make_glow(48, 7.0)


def add_sprite(buf, cx, cy, gain, color, sprite=GLOW):
    h, w = sprite.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    region = buf[y0:y1, x0:x1]
    g = sprite[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)] * gain
    for c in range(3):
        region[:, :, c] += g * color[c]


def render_fx(clip, shot, tau, fx_list, buf):
    for fx in fx_list:
        t = fx["t"]
        if t == "stars":
            rng = np.random.default_rng(fx["seed"])
            n = fx["n"]
            xs = rng.uniform(0.03, 0.97, n) * W
            ys = rng.uniform(0.03, 0.97, n) * H
            ph = rng.uniform(0, 2 * np.pi, n)
            sp = rng.uniform(0.6, 1.6, n)
            amp = rng.uniform(0.35, 1.0, n)
            drift = rng.uniform(-6, 6, n)
            tw = fx.get("tw", 0.9)
            die = fx.get("die")
            base = fx.get("size", 2.2)
            for i in range(n):
                a = amp[i] * (0.55 + 0.45 * math.sin(tau * tw * sp[i] + ph[i]))
                if die and tau > die:
                    a *= max(0.0, 1.0 - (tau - die) / 1.2)
                if a <= 0.02:
                    continue
                x = xs[i] + drift[i] * tau * 0.3
                y = ys[i] + drift[i] * tau * 0.15
                g = a * (base / 2.2) ** 2 * 1.15
                add_sprite(buf, x, y, g, (255, 255, 255), GLOW_S if base < 2.4 else GLOW)
        elif t == "dust":
            rng = np.random.default_rng(fx["seed"])
            n = fx["n"]
            xs = rng.uniform(0.05, 0.95, n) * W
            ys = rng.uniform(0.1, 0.9, n) * H
            ph = rng.uniform(0, 2 * np.pi, n)
            amp = rng.uniform(0.10, 0.28, n)
            rise = fx.get("rise", 0.0)
            infall = fx.get("infall", 0.0)
            base = fx.get("size", 8.0)
            for i in range(n):
                x = xs[i] + 14 * math.sin(tau * 0.5 + ph[i])
                y = ys[i] - rise * 26 * tau + 10 * math.cos(tau * 0.4 + ph[i])
                if infall:
                    dx, dy = x - W / 2, y - H / 2
                    x -= dx * infall * tau * 0.10
                    y -= dy * infall * tau * 0.10
                a = amp[i] * (0.7 + 0.3 * math.sin(tau * 0.8 + ph[i]))
                add_sprite(buf, x, y, a, (210, 225, 245), GLOW if base >= 8 else GLOW_S)
        elif t == "pulse":
            gain = fx.get("gain", 0.6)
            grow = fx.get("grow", 1.0)
            period = fx.get("period", 4.0)
            phase = fx.get("phase", 0.0)
            a = gain * (0.72 + 0.28 * math.sin(2 * math.pi * tau / period + phase))
            a *= min(tau / 0.8, 1.0)
            add_sprite(buf, fx["x"] * W, fx["y"] * H, a, fx["color"], GLOW)
            add_sprite(buf, fx["x"] * W, fx["y"] * H, a * 0.8, (255, 255, 255), GLOW_S)
        elif t == "flicker":
            rng = np.random.default_rng(fx["seed"])
            settle = fx.get("settle", 4.0)
            k = min(tau / settle, 1.0)
            jitter = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(tau * 17.0 + rng.random() * 6.28))
            if tau > settle:
                jitter = 0.9 + 0.1 * math.sin(tau * 2.4)
            a = fx.get("gain", 0.85) * jitter * min(tau / 0.25, 1.0) * (0.4 + 0.6 * k + 0.6)
            add_sprite(buf, fx["x"] * W, fx["y"] * H, a, fx["color"], GLOW)
            add_sprite(buf, fx["x"] * W, fx["y"] * H, a * 1.1, (255, 255, 255), GLOW_S)
        elif t == "wave":
            start = fx.get("start", 0.0)
            wdur = fx.get("wdur", 6.0)
            tt = tau - start
            if tt < 0 or tt > wdur:
                continue
            speed = fx["speed"] * W
            r = tt * speed
            width = fx["width"]
            fade = math.sin(math.pi * min(tt / wdur, 1.0)) ** 1.2
            gain = fx.get("gain", 1.0) * fade
            step = 3
            yy, xx = np.mgrid[0:H:step, 0:W:step]
            dx = xx - fx["ox"] * W
            dy = (yy - fx["y0"] * H) * 1.15
            d = np.sqrt(dx * dx + dy * dy)
            band = np.exp(-((d - r) / width) ** 2) * gain * 0.85
            core = np.exp(-((d - r) / (width * 0.35)) ** 2) * gain * 0.7
            col = np.array(fx["color"], dtype=np.float32) / 255.0
            full = np.zeros((H, W, 3), dtype=np.float32)
            for c in range(3):
                full[::step, ::step, c] = (band + core) * col[c]
            buf += full
        elif t == "ignite":
            rng = np.random.default_rng(fx["seed"])
            n = fx["n"]
            spread = fx["spread"]
            path = fx.get("path", "frame")
            xs, ys = [], []
            for i in range(n):
                u = i / max(n - 1, 1)
                if path == "wave":
                    x = (0.16 + 0.78 * u) * W
                    y = (0.40 - 0.16 * u + 0.10 * math.sin(u * 5.0)) * H
                else:
                    x = rng.uniform(0.06, 0.94) * W
                    y = rng.uniform(0.08, 0.92) * H
                xs.append(x)
                ys.append(y)
            for i in range(n):
                t0 = 0.25 + (i / max(n - 1, 1)) * spread + rng.uniform(0, 0.35)
                dt = tau - t0
                if dt < 0:
                    continue
                a = min(dt / 0.07, 1.0) * math.exp(-dt / 0.9)
                if a < 0.03:
                    continue
                add_sprite(buf, xs[i], ys[i], a * 1.5, fx["color"], GLOW_S)
                add_sprite(buf, xs[i], ys[i], a * 0.9, (255, 255, 255), GLOW_S)
        elif t == "thread":
            start = fx.get("start", 0.0)
            dur = fx.get("dur", 3.0)
            tt = tau - start
            if tt < 0 or tt > dur + 1.4:
                continue
            u = min(max(tt / dur, 0.0), 1.0)
            ue = ease(u)
            x0, y0 = fx["x0"] * W, fx["y0"] * H
            x1, y1 = fx["x1"] * W, fx["y1"] * H
            arc = fx.get("arc", -0.10)
            cx = (x0 + x1) / 2 - arc * H * 0.5
            cy = (y0 + y1) / 2 + arc * H * 0.5
            fade = 1.0 if tt <= dur else max(0.0, 1.0 - (tt - dur) / 1.4)
            for k in range(26):
                s = k / 25
                ix = (1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s * s * x1
                iy = (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s * s * y1
                col = fx["ca"] if s < 0.5 else fx["cb"]
                show = s <= ue + 0.02
                a = (0.5 + 0.5 * math.sin(tau * 3.0 + s * 9.0)) * 0.35 * fade if show else 0
                if a > 0.02:
                    add_sprite(buf, ix, iy, a, col, GLOW_S)
            if 0 <= tt <= dur + 0.4:
                sx = (1 - ue) ** 2 * x0 + 2 * (1 - ue) * ue * cx + ue * ue * x1
                sy = (1 - ue) ** 2 * y0 + 2 * (1 - ue) * ue * cy + ue * ue * y1
                a = fade * (1.0 if tt <= dur else max(0.0, 1 - (tt - dur) / 0.4))
                add_sprite(buf, sx, sy, a * 1.3, (255, 255, 255), GLOW_S)
                add_sprite(buf, sx, sy, a * 0.8, fx["ca"], GLOW)
        elif t == "vortex":
            cx, cy = fx["cx"] * W, fx["cy"] * H
            arms = fx.get("arms", 2)
            rmax = fx.get("rmax", 0.45) * W
            rot = fx.get("rot", 0.6)
            col = fx["color"]
            gain = fx.get("gain", 0.8)
            a0 = gain * min(tau / 1.2, 1.0)
            sparkle = fx.get("sparkle", 0)
            for arm in range(arms):
                th0 = arm * 2 * math.pi / arms + rot * tau
                for k in range(34):
                    s = k / 33
                    r = (0.10 + 0.90 * s) * rmax
                    th = th0 + s * 2.1
                    x = cx + r * math.cos(th)
                    y = cy + r * math.sin(th) * 1.12
                    a = a0 * (1.0 - 0.65 * s) * (0.75 + 0.25 * math.sin(tau * 2.0 + s * 8 + arm))
                    add_sprite(buf, x, y, a * 0.5, col, GLOW_S)
                    if sparkle and k % 5 == 0:
                        add_sprite(buf, x, y, a * 0.9, (255, 255, 255), GLOW_S)
            add_sprite(buf, cx, cy, a0 * 1.1, col, GLOW)
        elif t == "radial":
            rng = np.random.default_rng(fx["seed"])
            n = fx["n"]
            ang = rng.uniform(0, 2 * np.pi, n)
            r0 = rng.uniform(0.02, 0.30, n) * W
            spd = rng.uniform(0.5, 1.5, n) * fx.get("speed", 1.2)
            amp = rng.uniform(0.3, 0.9, n)
            cx, cy = W / 2, H * 0.52
            for i in range(n):
                r = r0[i] + spd[i] * W * 0.35 * tau
                if r > W * 1.1:
                    continue
                x = cx + r * math.cos(ang[i])
                y = cy + r * math.sin(ang[i]) * 1.15
                a = amp[i] * max(0.0, 1.0 - r / (W * 1.05)) * min(tau / 0.5, 1.0)
                if a > 0.03:
                    add_sprite(buf, x, y, a, (255, 255, 255), GLOW_S)
    for fx in fx_list:
        if fx["t"] == "breathe":
            m = 1.0 + fx.get("amp", 0.04) * math.sin(2 * math.pi * tau / fx.get("period", 5.0))
            buf *= m
        elif fx["t"] == "sink":
            start = fx.get("start", 0.0)
            dur = fx.get("dur", 2.0)
            if tau > start:
                k = min((tau - start) / dur, 1.0)
                buf *= (1.0 - k) ** 1.4


def build_grade():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    r = np.sqrt(nx * nx + ny * ny)
    return np.clip(1.0 - 0.42 * np.clip(r - 0.35, 0, None) ** 1.8, 0.35, 1.0)


VIGNETTE = build_grade()


def grade_and_bloom(frame):
    bright = np.clip(frame - 168.0, 0, None)
    img = Image.fromarray(bright.astype(np.uint8))
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(18)), dtype=np.float32)
    out = frame + blur * 0.16
    out *= VIGNETTE[:, :, None]
    lum = out.mean(axis=2, keepdims=True) / 255.0
    shadow = np.clip(1.0 - lum * 2.2, 0, 1)
    mid = np.clip(1.0 - np.abs(lum - 0.45) * 2.6, 0, 1)
    out[:, :, 0] *= 1.0 - 0.020 * shadow[:, :, 0] + 0.012 * mid[:, :, 0]
    out[:, :, 2] *= 1.0 + 0.030 * shadow[:, :, 0] - 0.008 * mid[:, :, 0]
    return out


def load_key(name):
    img = Image.open(KEY / name).convert("RGB")
    if img.size != (W, H):
        img = img.resize((W, H), Image.LANCZOS)
    return img


def render_shot(img_key, clip, shot, tau, dur):
    z0, z1, dx, dy, rot = MOTION[(clip, shot)]
    u = ease(tau / max(dur, 0.001))
    z = (z0 + (z1 - z0) * u) * 1.035 + 0.012
    fx_off = 0.010 * math.sin(2 * math.pi * tau / (dur * 0.85) + shot * 1.7)
    fy_off = 0.010 * math.sin(2 * math.pi * tau / (dur * 1.15) + shot * 2.3)
    ang = rot * math.sin(2 * math.pi * tau / (dur * 0.9) + shot)
    px = int(W * (dx * 0.5 + fx_off) * 0.5)
    py = int(H * (dy * 0.5 + fy_off) * 0.5)

    nw, nh = int(round(W * z)), int(round(H * z))
    work = img_key.resize((nw, nh), Image.BILINEAR)
    if abs(ang) > 1e-5:
        work = work.rotate(ang * 180.0 / math.pi, resample=Image.BILINEAR,
                           fillcolor=(0, 0, 0))
    left = (nw - W) // 2 + px
    top = (nh - H) // 2 + py
    left = max(0, min(left, nw - W))
    top = max(0, min(top, nh - H))
    frame = np.asarray(work.crop((left, top, left + W, top + H)), dtype=np.float32)

    fx_list = FX.get((clip, shot), [])
    if fx_list:
        acc = np.zeros((H, W, 3), dtype=np.float32)
        render_fx(clip, shot, tau, fx_list, acc)
        a = acc / 255.0
        frame = 255.0 - (255.0 - frame) * (1.0 - np.clip(a, 0, 1))
    return frame


def endcard_image():
    p = ROOT / "endcard.png"
    if p.is_file() and p.stat().st_mtime >= (ROOT / "episode.json").stat().st_mtime:
        return Image.open(p).convert("RGBA")
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def tracked(draw, xy, text, font, fill, tracking, anchor="mm"):
        widths = [draw.textlength(c, font=font) for c in text]
        total = sum(widths) + tracking * (len(text) - 1)
        x, y = xy
        if anchor[0] == "m":
            x -= total / 2
        elif anchor[0] == "r":
            x -= total
        for c, w in zip(text, widths):
            draw.text((x, y), c, font=font, fill=fill, anchor="l" + anchor[1])
            x += w + tracking

    def fit(path_ttf, text, max_w, start):
        size = start
        while size > 16:
            f = ImageFont.truetype(path_ttf, size)
            tr = max(int(round(size * 0.21)), 2)
            w = sum(d.textlength(c, font=f) for c in text) + tr * (len(text) - 1)
            if w <= max_w:
                return f, tr
            size -= 2
        return ImageFont.truetype(path_ttf, 16), 3

    serif = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_main, tr_main = fit(serif, "TO BE CONTINUED...", W - 140, 76)
    f_brand, tr_brand = fit(serif, "A R O X", 460, 44)
    f_ep, tr_ep = fit(sans, "E P I S O D E   0 0 2", 640, 26)

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    tracked(gd, (W // 2, 1120), "TO BE CONTINUED...", f_main, (212, 175, 55, 255), tr_main)
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    img.alpha_composite(glow)

    tracked(d, (W // 2, 1010), "A R O X", f_brand, (201, 205, 212, 235), tr_brand)
    tracked(d, (W // 2, 1120), "TO BE CONTINUED...", f_main, (228, 190, 80, 255), tr_main)
    tracked(d, (W // 2, 1225), "E P I S O D E   0 0 2", f_ep, (138, 143, 152, 220), tr_ep)

    d.line([(W // 2 - 150, 1065), (W // 2 + 150, 1065)], fill=(212, 175, 55, 140), width=2)
    d.line([(W // 2 - 150, 1175), (W // 2 + 150, 1175)], fill=(212, 175, 55, 140), width=2)
    img.save(p)
    return img


def render_clip(n):
    clip = EP["clips"][n - 1]
    shots = clip["shots"]
    dur = clip["duration"]
    files = SHOTS[n]
    missing = [f for f in set(files) if not (KEY / f).is_file()]
    if missing:
        print(f"clip{n:02d} SKIP — missing keyframes: {', '.join(missing)}")
        return False

    bounds = [0.0]
    for s in shots:
        bounds.append(bounds[-1] + (s["t"][1] - s["t"][0]))
    n_shots = len(shots)
    diss = [0.0 if i == n_shots - 1 else DISS_LAST_EXTRA.get((n, i), DISS)
            for i in range(n_shots)]

    keys = [load_key(f) for f in files]
    durs = [shots[i]["t"][1] - shots[i]["t"][0] for i in range(n_shots)]

    inputs = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
              "-r", str(FPS), "-i", "pipe:0"]
    narr_i = 1
    inputs += ["-i", str(AUD / f"narr_clip0{n}.wav")]
    clip_cues = [c for c in CUES if c[0] == n - 1]
    sfx_map = []
    for ci, (cn, sn, name, off, gain, pan) in enumerate(clip_cues):
        sfx_map.append((narr_i + 1 + ci, name, off, gain, sn))
        inputs += ["-i", str(SFX / f"{name}.wav")]

    a_parts = [f"[{narr_i}:a]apad,atrim=0:{dur},aresample=44100,volume=1.05[na]"]
    mix_ids = ["na"]
    for k, (si, name, off, gain, sn) in enumerate(sfx_map):
        t0 = shots[sn]["t"][0] + off
        ms = max(int(round(t0 * 1000)), 0)
        v = round(0.45 * gain, 3)
        a_parts.append(f"[{si}:a]volume={v},adelay={ms}:all=1,aresample=44100[s{k}]")
        mix_ids.append(f"s{k}")
    a_parts.append(
        f"{''.join(f'[{i}]' for i in mix_ids)}amix=inputs={len(mix_ids)}:normalize=0,"
        f"alimiter=limit=0.92,atrim=0:{dur},aresample=44100[aout]"
    )

    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(a_parts),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(FPS), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        str(OUT / f"clip{n:02d}.mp4"),
    ]

    total_f = round(dur * FPS)
    print(f"clip{n:02d} rendering ({dur}s, {n_shots} shots, {len(clip_cues)} sfx, "
          f"{total_f} frames, animated v2) ...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    ec = None
    if n == len(EP["clips"]):
        ec = np.asarray(endcard_image(), dtype=np.float32)

    fade_in = 1.0 if n == 1 else 0.4
    if n == len(EP["clips"]):
        fade_out_st, fade_out_d = 17.8, 2.6
    else:
        fade_out_st, fade_out_d = dur - 0.45, 0.45

    base_seed = n * 100003
    for f in range(total_f):
        t = f / FPS
        ci = 0
        for i in range(n_shots):
            if t >= bounds[i]:
                ci = i
        tau = t - bounds[ci]
        frame = render_shot(keys[ci], n, ci, tau, durs[ci])

        if ci > 0 and tau < diss[ci - 1] and diss[ci - 1] > 0:
            w = tau / diss[ci - 1]
            prev = render_shot(keys[ci - 1], n, ci - 1,
                               durs[ci - 1] + tau, durs[ci - 1])
            frame = prev * (1.0 - w) + frame * w

        frame = grade_and_bloom(frame)

        rng = np.random.default_rng(base_seed + f)
        frame += rng.normal(0.0, 3.4, frame.shape).astype(np.float32)

        if t < fade_in:
            frame *= t / fade_in
        if fade_out_st <= t < fade_out_st + fade_out_d:
            k = 1.0 - (t - fade_out_st) / fade_out_d
            frame *= k
        elif t >= fade_out_st + fade_out_d:
            frame *= 0.0

        if ec is not None:
            a = 0.0
            if t >= 18.3:
                a = min((t - 18.3) / 0.7, 1.0)
            if a > 0:
                ea = ec[:, :, 3:4] / 255.0 * a
                frame = frame * (1 - ea) + ec[:, :, :3] * ea

        np.clip(frame, 0, 255, out=frame)
        proc.stdin.write(frame.astype(np.uint8).tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode()
    ret = proc.wait()
    if ret != 0:
        print(f"clip{n:02d} FAILED:\n{err[-3000:]}")
        return False

    cnt = subprocess.run(
        ["ffmpeg", "-i", str(OUT / f"clip{n:02d}.mp4"), "-map", "0:v",
         "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    got = None
    for line in cnt.splitlines()[::-1]:
        if line.startswith("frame="):
            got = int(line.split("=")[1].split()[0])
            break
    if got is None or abs(got - total_f) > 3:
        print(f"clip{n:02d} FAILED — frame count {got} != expected {total_f}")
        return False
    print(f"clip{n:02d} OK ({got} frames) -> {OUT / f'clip{n:02d}.mp4'}")
    return True


def main():
    want = [int(a) for a in sys.argv[1:]] or list(range(1, len(EP["clips"]) + 1))
    ok = fail = 0
    for n in want:
        if render_clip(n):
            ok += 1
        else:
            fail += 1
    print(f"done: {ok} ok, {fail} skipped/failed")
    sys.exit(0 if fail == 0 else 2)


if __name__ == "__main__":
    main()
