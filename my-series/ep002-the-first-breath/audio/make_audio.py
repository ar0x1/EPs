#!/home/user/EPs/.venv/bin/python
"""AROX EP002 — synthesize the cosmic BGM bed and cinematic SFX one-shots.

Reads episode.json for shot timing, writes:
  audio/bgm.wav        continuous score bed (~episode length + tail)
  audio/sfx/*.wav      one-shot SFX placed by the cue table below
Pure numpy + scipy. Deterministic (seeded).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

rng = np.random.default_rng(20261206)

ROOT = Path("/home/user/EPs/my-series/ep002-the-first-breath")
AUD = ROOT / "audio"
SFX = AUD / "sfx"
AUD.mkdir(parents=True, exist_ok=True)
SFX.mkdir(parents=True, exist_ok=True)

SR = 44100


def write_wav(path: Path, x: np.ndarray, pan: float = 0.0):
    """x: mono float array -> stereo wav with constant-power pan (-1..1)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        L, R = x[0], x[1]
    else:
        th = (pan + 1) * np.pi / 4
        L, R = x * np.cos(th) * np.sqrt(2), x * np.sin(th) * np.sqrt(2)
    stereo = np.stack([L, R], axis=1)
    peak = np.max(np.abs(stereo))
    if peak > 0:
        stereo = stereo / peak * 0.98
    data = (stereo * 32767).astype(np.int16)
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def env(n, attack, release, sustain=1.0, hold=None):
    """Simple A/R envelope over n samples."""
    e = np.full(n, sustain, dtype=np.float64)
    a = min(int(attack * SR), n)
    r = min(int(release * SR), n)
    if a > 0:
        e[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if r > 0:
        e[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return e


def lp(x, cut, order=4):
    sos = butter(order, min(cut / (SR / 2), 0.99), btype="low", output="sos")
    return sosfilt(sos, x)


def hp(x, cut, order=4):
    sos = butter(order, max(cut / (SR / 2), 1e-4), btype="high", output="sos")
    return sosfilt(sos, x)


def bp(x, lo, hi, order=4):
    sos = butter(order, [max(lo / (SR / 2), 1e-4), min(hi / (SR / 2), 0.99)], btype="band", output="sos")
    return sosfilt(sos, x)


# ---------------------------------------------------------------- BGM ------
NOTE = {
    "A2": 110.0, "C3": 130.81, "D2": 73.42, "E2": 82.41, "F2": 87.31,
    "G2": 98.0, "B2": 123.47, "D3": 146.83, "E3": 164.81, "F3": 174.61,
    "G3": 196.0, "A3": 220.0, "B3": 246.94, "C4": 261.63, "D4": 293.66,
    "E4": 329.63, "G#3": 207.65, "A4": 440.0, "G4": 392.0, "B4": 493.88,
}


def choir_pad(freqs, dur, gain, breath_f=0.13, attack=4.0, release=4.0):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for i, f in enumerate(freqs):
        for k, amp in ((1, 1.0), (2, 0.30), (3, 0.10), (4, 0.035)):
            for dt in (-0.0035, 0.0, 0.0035):
                ph = rng.random() * 2 * np.pi
                sig += (amp / len(freqs)) * np.sin(2 * np.pi * f * k * (1 + dt) * tt + ph)
    ph = rng.random() * 2 * np.pi
    sig *= 1 + 0.14 * np.sin(2 * np.pi * breath_f * tt + ph)
    sig = lp(sig, 3200)
    sig *= env(n, attack, release)
    return sig * gain


def strings(freqs, dur, gain, attack=3.0, release=3.0):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for f in freqs:
        for k in range(1, 9):
            ph = rng.random() * 2 * np.pi
            sig += (1.0 / k) * np.sin(2 * np.pi * f * k * tt + ph) / len(freqs)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 4.7 * tt)
    sig *= vib
    sig = lp(sig, 2600)
    sig *= env(n, attack, release)
    return sig * gain


def sub_drone(dur, gain):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = (
        1.0 * np.sin(2 * np.pi * 55 * tt)
        + 0.5 * np.sin(2 * np.pi * 82.5 * tt + 0.7)
        + 0.2 * np.sin(2 * np.pi * 110 * tt + 1.3)
    )
    sig *= 0.75 + 0.25 * np.sin(2 * np.pi * 0.045 * tt)
    sig = lp(sig, 220)
    return sig * gain


def celesta(freq, dur=2.2, gain=0.5):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for k, amp, dec in ((1, 1.0, 2.4), (2.0, 0.5, 1.6), (4.0, 0.22, 0.9), (6.7, 0.08, 0.5)):
        sig += amp * np.sin(2 * np.pi * freq * k * tt) * np.exp(-tt * dec / (dur / 2.2))
    sig *= env(n, 0.004, 0.4)
    return sig * gain


def pad_section(chord, t0, t1, gain, kind="choir"):
    """Render into the global timeline."""
    dur = t1 - t0 + 5.0
    fn = choir_pad if kind == "choir" else strings
    seg = fn(chord, dur, gain, attack=3.5, release=4.5)
    i0 = int(t0 * SR)
    n = min(len(seg), N - i0)
    if n > 0:
        timeline[i0:i0 + n] += seg[:n]


# ------------------------------------------------------- timeline build ----
ep = json.loads((ROOT / "episode.json").read_text())
clip_starts, acc = [], 0.0
for c in ep["clips"]:
    clip_starts.append(acc)
    acc += c["duration"]
EP_LEN = acc
BGM_LEN = EP_LEN + 4.0
N = int(BGM_LEN * SR)
timeline = np.zeros(N)

# Sub drone across the whole episode (continuity with EP001's cosmos)
timeline += np.pad(sub_drone(BGM_LEN, 0.32), (0, max(0, N - int(BGM_LEN * SR))))[:N]

# Chord sections (absolute times follow clip boundaries)
C = clip_starts  # [0, 24, 44, 64, 80, 99]
pad_section([NOTE["A2"], NOTE["E3"], NOTE["A3"], NOTE["C4"]], 1.0, C[1], 0.16)            # Am — continuity, mystery
pad_section([NOTE["F2"], NOTE["C3"], NOTE["F3"], NOTE["A3"]], C[1], C[2], 0.21)           # F  — her creation light
pad_section([NOTE["C3"], NOTE["G3"], NOTE["C4"], NOTE["E4"]], C[2], C[3], 0.22)           # C  — his star, bright simplicity
pad_section([NOTE["A2"], NOTE["E3"], NOTE["A3"], NOTE["C4"]], C[3], C[3] + 8, 0.22)       # Am — the pair, intimate
pad_section([NOTE["D2"], NOTE["A2"], NOTE["D3"], NOTE["F3"]], C[3] + 8, C[4], 0.24)       # Dm — the third, unknown
pad_section([NOTE["D2"], NOTE["A2"], NOTE["D3"], NOTE["F3"]], C[4], C[4] + 7, 0.26)       # Dm — formation builds
pad_section([NOTE["E2"], NOTE["B2"], NOTE["E3"], NOTE["G#3"]], C[4] + 7, C[5], 0.26, kind="strings")  # E tension
pad_section([NOTE["A2"], NOTE["E3"], NOTE["A3"], NOTE["C4"]], C[5], C[5] + 10, 0.30)      # Am — the pull-away climax
pad_section([NOTE["F2"], NOTE["C3"], NOTE["F3"], NOTE["A3"]], C[5] + 10, EP_LEN - 3, 0.24)  # F — vast universe
pad_section([NOTE["A2"], NOTE["E3"], NOTE["A3"]], EP_LEN - 4, BGM_LEN, 0.20)              # Am resolve

# Strings swell as the camera pulls away (clip 6 shot 2)
i0 = int((C[5] + 4) * SR)
seg = strings([NOTE["A2"], NOTE["E3"], NOTE["A3"], NOTE["E4"]], 11.0, 0.15, attack=3.0, release=5.0)
timeline[i0:i0 + len(seg)] += seg[: N - i0]

# Celesta constellation notes — placed on EP002's beats
C_SCALE = [NOTE["A4"], 523.25, 587.33, NOTE["E4"] * 2, 783.99, 880.0]
events = [
    (C[0] + 7, 1, 0.24), (C[0] + 13, 0, 0.26), (C[0] + 18, 3, 0.30),
    (C[1] + 0.5, 4, 0.34), (C[1] + 2.0, 5, 0.32), (C[1] + 3.5, 1, 0.30),
    (C[1] + 7, 2, 0.30), (C[1] + 9, 0, 0.28), (C[1] + 12, 3, 0.30), (C[1] + 17, 1, 0.26),
    (C[2] + 5.5, 5, 0.34), (C[2] + 7.5, 4, 0.30), (C[2] + 11.5, 5, 0.38),
    (C[2] + 13.5, 3, 0.34), (C[2] + 17, 2, 0.30),
    (C[3] + 1, 0, 0.28), (C[3] + 5.5, 1, 0.34), (C[3] + 7.0, 2, 0.30),
    (C[3] + 9.5, 5, 0.28), (C[3] + 13.5, 4, 0.32),
    (C[4] + 1, 4, 0.36), (C[4] + 3.5, 5, 0.36), (C[4] + 6.5, 2, 0.34),
    (C[4] + 7.5, 0, 0.34), (C[4] + 9.0, 3, 0.36), (C[4] + 11.5, 1, 0.36),
    (C[4] + 13.5, 4, 0.34), (C[4] + 16.5, 5, 0.30),
    (C[5] + 1, 3, 0.34), (C[5] + 6, 0, 0.30), (C[5] + 11, 2, 0.36),
    (C[5] + 14.5, 4, 0.32), (C[5] + 16, 5, 0.30), (EP_LEN - 1, 0, 0.26),
]
for t, ni, g in events:
    i0 = int(t * SR)
    seg = celesta(C_SCALE[ni], 2.4, g)
    n = min(len(seg), N - i0)
    if n > 0:
        timeline[i0:i0 + n] += seg[:n]


# Risers + booms
def add_seg(t, seg, gain=1.0):
    i0 = int(t * SR)
    n = min(len(seg), N - i0)
    if n > 0:
        timeline[i0:i0 + n] += seg[:n] * gain


def riser(dur, f0=180, f1=1400, noise_amt=0.6):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    x = tt / dur
    sweep = np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** x) / SR)
    nz = bp(rng.standard_normal(n), 400, 6000)
    sig = (1 - noise_amt) * sweep + noise_amt * nz
    sig *= (x ** 2.2)
    return sig * 0.5


def boom(dur=3.0, f0=62, f1=26, gain=1.0):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    x = tt / dur
    freq = f0 * (f1 / f0) ** np.clip(x * 1.6, 0, 1)
    sig = np.sin(2 * np.pi * np.cumsum(freq) / SR)
    sig *= np.exp(-tt * 1.4)
    click = lp(rng.standard_normal(n), 500) * np.exp(-tt * 40) * 0.35
    return (sig + click) * gain


add_seg(C[0] + 15.8, riser(1.2, 200, 1300), 0.35)
add_seg(C[2] + 9.5, riser(1.6, 170, 1100), 0.32)
add_seg(C[4] - 0.2, riser(2.2, 150, 1300), 0.5)
add_seg(C[4] + 4.6, boom(3.0), 0.55)
add_seg(C[5] + 3.6, riser(1.6, 140, 1000), 0.5)
add_seg(C[5] + 5.2, boom(3.4), 0.7)
add_seg(C[5] + 17.8, boom(2.6, 54, 24), 0.4)

# Master: gentle soft-clip + normalize
timeline = np.tanh(timeline * 1.15) * 0.9
peak = np.max(np.abs(timeline)) or 1.0
timeline = timeline / peak * 0.9
write_wav(AUD / "bgm.wav", timeline, pan=0.0)
print(f"bgm.wav  {BGM_LEN:.1f}s  (episode {EP_LEN:.1f}s)")

# ------------------------------------------------------------- SFX ---------
def bell(freq, dur, decays, gain=0.9):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for k, amp, dec in decays:
        sig += amp * np.sin(2 * np.pi * freq * k * tt + rng.random()) * np.exp(-tt * dec)
    sig *= env(n, 0.003, min(0.5, dur * 0.2))
    return sig * gain


def noise_swell(dur, lo, hi, curve=2.0, gain=0.6):
    n = int(dur * SR)
    x = np.linspace(0, 1, n)
    sig = bp(rng.standard_normal(n), lo, hi)
    sig *= x ** curve
    sig *= env(n, 0.05, 0.4)
    return sig * gain


def whoosh(dur=2.4, gain=0.7):
    n = int(dur * SR)
    x = np.linspace(0, 1, n)
    nz = rng.standard_normal(n)
    a, b = bp(nz, 200, 1200), bp(nz, 900, 5000)
    cross = np.sin(np.pi * x) ** 2
    sig = a * (1 - cross) + b * cross
    sig *= np.sin(np.pi * x) ** 1.5
    return sig * gain


def crackle(dur=1.6, count=9, gain=0.5):
    n = int(dur * SR)
    sig = np.zeros(n)
    for _ in range(count):
        i = int(rng.uniform(0.05, dur - 0.15) * SR)
        ln = int(0.05 * SR)
        pop = hp(rng.standard_normal(ln), 2500) * np.exp(-np.linspace(0, 6, ln))
        sig[i:i + ln] += pop * rng.uniform(0.4, 1.0)
    return sig * gain


def heartbeat(gain=0.8):
    dur = 1.7
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for off, amp in ((0.0, 1.0), (0.55, 0.75)):
        i = int(off * SR)
        seg = np.sin(2 * np.pi * 52 * np.arange(int(0.45 * SR)) / SR + 2.2)
        seg *= np.exp(-np.linspace(0, 7, len(seg))) * amp
        sig[i:i + len(seg)] += seg
    return lp(sig, 160) * gain


def war_drum(gain=0.9):
    dur = 2.0
    n = int(dur * SR)
    tt = np.arange(n) / SR
    body = np.sin(2 * np.pi * 68 * tt * (1 - 0.3 * np.clip(tt * 2, 0, 1)))
    body *= np.exp(-tt * 3.2)
    skin = lp(rng.standard_normal(n), 900) * np.exp(-tt * 9) * 0.5
    return (body + skin) * gain


def subdrop(gain=0.8):
    dur = 2.2
    n = int(dur * SR)
    x = np.linspace(0, 1, n)
    freq = 90 * (28 / 90) ** x
    sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-np.linspace(0, 3.2, n))
    return sig * gain


def cold_wind(dur=3.2, gain=0.5):
    n = int(dur * SR)
    sig = bp(rng.standard_normal(n), 150, 1400)
    sig *= env(n, 1.0, 1.4)
    tt = np.arange(n) / SR
    sig *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.4 * tt + 1.0)
    return sig * gain


def shimmer(dur=3.0, gain=0.55):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for f in (2100, 3150, 4200, 5600):
        sig += np.sin(2 * np.pi * f * tt + rng.random() * 6.28) * 0.25
    sig += bp(rng.standard_normal(n), 3000, 9000) * 0.8
    x = np.linspace(0, 1, n)
    sig *= np.sin(np.pi * x) ** 1.6
    return sig * gain


sfx_bank = {
    "chime_glass": bell(1568.0, 3.0, ((1, 1.0, 2.2), (2.76, 0.5, 1.5), (5.4, 0.2, 0.9)), 0.85),
    "chime_warm": bell(880.0, 3.4, ((1, 1.0, 1.6), (2.0, 0.45, 1.2), (3.0, 0.18, 0.8)), 0.9),
    "chime_cool": bell(1318.5, 3.0, ((1, 1.0, 1.9), (2.4, 0.4, 1.3), (4.1, 0.15, 0.8)), 0.85),
    "chime_dis": None,
    "riser": riser(2.5, 150, 1500),
    "shimmer": shimmer(),
    "whoosh": whoosh(),
    "boom": boom(3.2),
    "crackle": crackle(),
    "heartbeat": heartbeat(),
    "war_drum": war_drum(),
    "subdrop": subdrop(),
    "wind_cold": cold_wind(),
}
d1 = bell(880.0, 3.2, ((1, 1.0, 1.8), (2.2, 0.4, 1.2)), 0.7)
d2 = bell(932.3, 3.2, ((1, 1.0, 1.8), (2.2, 0.4, 1.2)), 0.7)
n = max(len(d1), len(d2))
dd = np.zeros(n)
dd[: len(d1)] += d1
dd[: len(d2)] += d2
sfx_bank["chime_dis"] = dd

for name, sig in sfx_bank.items():
    write_wav(SFX / f"{name}.wav", sig)
print(f"sfx: {len(sfx_bank)} one-shots -> {SFX}")

# Cue table: (clip_idx, shot_idx, sfx, offset_from_shot_start, gain, pan)
CUES = [
    (0, 0, "shimmer", 0.3, 0.45, 0.0),
    (0, 1, "chime_glass", 1.0, 0.5, -0.2),
    (0, 1, "chime_cool", 3.4, 0.45, 0.25),
    (0, 2, "whoosh", 0.5, 0.55, 0.0),
    (0, 3, "whoosh", 0.1, 0.7, 0.05),
    (0, 3, "shimmer", 2.0, 0.6, 0.2),
    (1, 0, "chime_glass", 0.4, 0.7, 0.0),
    (1, 0, "chime_cool", 2.2, 0.6, 0.3),
    (1, 0, "chime_glass", 4.0, 0.55, -0.3),
    (1, 1, "shimmer", 0.2, 0.7, 0.0),
    (1, 1, "chime_warm", 3.0, 0.65, -0.2),
    (1, 2, "chime_warm", 0.5, 0.6, 0.0),
    (1, 3, "shimmer", 0.2, 0.5, 0.2),
    (2, 0, "chime_cool", 0.2, 0.55, -0.2),
    (2, 1, "chime_glass", 1.2, 0.75, 0.15),
    (2, 1, "crackle", 1.5, 0.4, 0.15),
    (2, 2, "chime_warm", 0.2, 0.8, 0.0),
    (2, 2, "riser", 1.5, 0.35, 0.0),
    (2, 3, "whoosh", 0.1, 0.5, -0.2),
    (3, 0, "chime_warm", 0.4, 0.6, 0.0),
    (3, 1, "chime_dis", 0.1, 0.5, 0.0),
    (3, 1, "heartbeat", 0.9, 0.5, 0.0),
    (3, 2, "chime_cool", 0.3, 0.6, 0.3),
    (3, 3, "shimmer", 0.2, 0.6, -0.2),
    (3, 3, "chime_dis", 2.0, 0.5, -0.25),
    (4, 0, "riser", 0.0, 0.55, 0.0),
    (4, 0, "boom", 2.8, 0.6, 0.0),
    (4, 1, "chime_glass", 0.3, 0.7, 0.0),
    (4, 1, "war_drum", 0.1, 0.5, 0.1),
    (4, 2, "chime_warm", 0.2, 0.65, -0.3),
    (4, 2, "chime_cool", 1.6, 0.65, 0.3),
    (4, 2, "chime_dis", 3.2, 0.6, 0.0),
    (4, 3, "shimmer", 0.2, 0.5, 0.0),
    (5, 0, "whoosh", 0.2, 0.65, 0.0),
    (5, 1, "subdrop", 0.1, 0.6, 0.0),
    (5, 1, "riser", 2.0, 0.5, 0.0),
    (5, 2, "chime_warm", 0.4, 0.7, 0.0),
    (5, 3, "chime_glass", 0.3, 0.7, 0.0),
    (5, 3, "chime_cool", 1.4, 0.65, -0.2),
    (5, 3, "chime_glass", 2.6, 0.6, 0.25),
    (5, 4, "subdrop", 0.1, 0.55, 0.0),
]
(AUD / "cues.json").write_text(json.dumps(CUES, indent=2))
print(f"cues: {len(CUES)} placements -> audio/cues.json")
print("OK")
