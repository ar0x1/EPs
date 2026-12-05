#!/home/user/EPs/.venv/bin/python
"""AROX EP001 renderer: keyframe stills -> per-shot Ken Burns -> dissolves ->
bloom/grade/vignette/grain -> narration + SFX mix -> clips/clipNN.mp4.

Usage: render_clips.py [1 2 3 ...]   (default: all clips in episode.json)
Skips clips whose keyframes are not generated yet (reports them).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/user/EPs/my-series/ep001-before-everything")
KEY = ROOT / "keyframes"
AUD = ROOT / "audio"
SFX = AUD / "sfx"
OUT = ROOT / "clips"
OUT.mkdir(exist_ok=True)

EP = json.loads((ROOT / "episode.json").read_text())
CUES = json.loads((AUD / "cues.json").read_text())

W, H, FPS = 1080, 1920, 30
SW, SH = 2160, 3840          # working resolution for Ken Burns headroom
DEFAULT_F = 0.5              # dissolve seconds after a shot
F_AFTER = {                  # per (clip 1-based, shot 0-based) overrides
    (5, 2): 0.12, (5, 3): 0.12, (5, 4): 0.30,
}

# keyframe per shot (1-based clip -> list of files, aligned with episode.json shots)
SHOTS = {
    1: ["k01_void.png", "k02_void_still.png", "k03_spark_distant.png"],
    2: ["k04_spark_macro.png", "k05_spark_blaze.png", "k06_light_spread.png"],
    3: ["k07_space_unfold.png", "k08_star_ignite.png", "k09_starfield.png"],
    4: ["k10_mother_emerge.png", "k11_mc_emerge.png", "k12_sister_emerge.png"],
    5: ["k13_three_wide.png", "k14_threads.png", "k15_eye_gold.png",
        "k16_eye_silver.png", "k17_eye_violet.png", "k09_starfield.png"],
    6: ["k18_behind_overlook.png", "k19_shadow_foreshadow.png",
        "k20_finale_panorama.png", "k21_universe_tiny.png", "k21_universe_tiny.png"],
}

# motion per (clip, group start shot idx): (z0, z1, dx_norm, dy_norm)
MOTION = {
    (1, 0): (1.00, 1.07, 0.0, 0.5), (1, 1): (1.06, 1.00, 0.0, -0.4),
    (1, 2): (1.00, 1.14, 0.0, 0.0),
    (2, 0): (1.00, 1.06, 0.0, 0.0), (2, 1): (1.16, 1.02, 0.0, 0.0),
    (2, 2): (1.14, 1.00, 0.0, -0.5),
    (3, 0): (1.00, 1.10, 0.0, 0.0), (3, 1): (1.02, 1.10, -0.6, 0.0),
    (3, 2): (1.12, 1.00, 0.0, 0.0),
    (4, 0): (1.00, 1.10, 0.0, 0.0), (4, 1): (1.03, 1.11, 0.4, 0.0),
    (4, 2): (1.02, 1.13, 0.0, 0.0),
    (5, 0): (1.00, 1.07, 0.0, 0.0), (5, 1): (1.02, 1.14, 0.0, 0.0),
    (5, 2): (1.00, 1.05, 0.0, 0.0), (5, 3): (1.00, 1.05, 0.0, 0.0),
    (5, 4): (1.00, 1.05, 0.0, 0.0), (5, 5): (1.06, 1.00, 0.0, 0.0),
    (6, 0): (1.00, 1.09, 0.0, 0.0), (6, 1): (1.04, 1.13, 0.0, 0.0),
    (6, 2): (1.18, 1.00, 0.0, 0.0), (6, 3): (1.05, 1.00, 0.0, 0.0),
}


def groups_for(clip_idx, shots):
    """Merge consecutive shots that share a keyframe (continuous motion)."""
    files = SHOTS[clip_idx]
    groups = []
    for i, _ in enumerate(shots):
        if groups and files[i] == files[groups[-1]["file_idx"]]:
            groups[-1]["shots"].append(i)
        else:
            groups.append({"file_idx": i, "shots": [i]})
    return groups


def seg_len(clip, g):
    """Segment length seconds = sum(dur of shots) + trailing dissolve."""
    shots = EP["clips"][clip - 1]["shots"]
    last = g["shots"][-1]
    dur = sum(shots[i]["t"][1] - shots[i]["t"][0] for i in g["shots"])
    f = 0.0 if last == len(shots) - 1 else F_AFTER.get((clip, last), DEFAULT_F)
    return dur + f, f


def zoompan_str(clip, gi, frames):
    z0, z1, dx, dy = MOTION[(clip, gi)]
    n1 = max(frames - 1, 1)
    return (
        f"zoompan=z='{z0}+({z1}-{z0})*on/{n1}'"
        f":x='(iw-iw/zoom)/2*(1+({dx})*on/{n1})'"
        f":y='(ih-ih/zoom)/2*(1+({dy})*on/{n1})'"
        f":d={frames}:s={W}x{H}:fps={FPS}"
    )


def build_endcard():
    from PIL import Image, ImageDraw, ImageFont, ImageFilter

    p = ROOT / "endcard.png"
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
        """Shrink font until tracked width fits max_w (tracking = 0.21em)."""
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
    f_ep, tr_ep = fit(sans, "E P I S O D E   0 0 1", 640, 26)

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    tracked(gd, (W // 2, 1120), "TO BE CONTINUED...", f_main, (212, 175, 55, 255), tr_main)
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    img.alpha_composite(glow)

    tracked(d, (W // 2, 1010), "A R O X", f_brand, (201, 205, 212, 235), tr_brand)
    tracked(d, (W // 2, 1120), "TO BE CONTINUED...", f_main, (228, 190, 80, 255), tr_main)
    tracked(d, (W // 2, 1225), "E P I S O D E   0 0 1", f_ep, (138, 143, 152, 220), tr_ep)

    d.line([(W // 2 - 150, 1065), (W // 2 + 150, 1065)], fill=(212, 175, 55, 140), width=2)
    d.line([(W // 2 - 150, 1175), (W // 2 + 150, 1175)], fill=(212, 175, 55, 140), width=2)
    img.save(p)
    return p


def render_clip(n):
    clip = EP["clips"][n - 1]
    shots = clip["shots"]
    dur = clip["duration"]
    files = SHOTS[n]
    missing = [f for f in set(files) if not (KEY / f).is_file()]
    if missing:
        print(f"clip{n:02d} SKIP — missing keyframes: {', '.join(missing)}")
        return False

    groups = groups_for(n, shots)
    segs = [seg_len(n, g) for g in groups]           # [(len_s, trailing_f), ...]
    frames = [round(s * FPS) for s, _ in segs]
    f_frames = [round(f * FPS) for _, f in segs]

    # ---- video filter chain ----
    fc, prev = [], None
    in_idx = 0
    for gi, g in enumerate(groups):
        img_in = in_idx
        in_idx += 1
        nfr = frames[gi]
        zp = zoompan_str(n, gi, nfr)
        fc.append(
            f"[{img_in}:v]scale={SW}:{SH}:force_original_aspect_ratio=increase,"
            f"crop={SW}:{SH},{zp}[v{gi}]"
        )
    # dissolves: transition INTO group gi starts at the planned shot boundary,
    # duration = trailing dissolve of group gi-1 (F_after / default).
    last_x = "v0"
    chain_frames = frames[0]
    for gi in range(1, len(groups)):
        d_f = f_frames[gi - 1]
        o_f = sum(frames[:gi]) - sum(f_frames[:gi])
        if o_f + d_f > chain_frames:
            raise RuntimeError(
                f"clip{n} xfade{gi}: offset {o_f}+{d_f} exceeds chain {chain_frames}"
            )
        fc.append(
            f"[{last_x}][v{gi}]xfade=duration={d_f / FPS:.4f}:"
            f"offset={o_f / FPS:.4f}[x{gi}]"
        )
        chain_frames = chain_frames + frames[gi] - d_f
        last_x = f"x{gi}"

    din = 1.0 if n == 1 else 0.4
    if n == len(EP["clips"]):
        dout_st, dout_d = 17.8, 2.6
    else:
        dout_st, dout_d = dur - 0.45, 0.45

    fc.append(
        f"[{last_x}]split=2[b0][b1];"
        f"[b1]gblur=sigma=30,eq=brightness=-0.10:contrast=1.05[bl];"
        f"[b0][bl]blend=all_mode=screen:all_opacity=0.13[br];"
        f"[br]eq=contrast=1.06:saturation=1.02,"
        f"colorbalance=rs=-0.02:bs=0.03:rm=0.012:bm=-0.008,"
        f"vignette=PI/4.6,noise=alls=4:allf=t+u,"
        f"fade=t=in:st=0:d={din},fade=t=out:st={dout_st}:d={dout_d}[vpre]"
    )

    # ---- inputs: images, narr, sfx..., [endcard] ----
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for f in files:
        if cmd[3:4]:  # placeholder to keep readable; inputs appended below
            break
    inputs = []
    for f in files:
        inputs += ["-i", str(KEY / f)]
    narr_i = len(files)
    inputs += ["-i", str(AUD / f"narr_clip0{n}.wav")]
    clip_cues = [c for c in CUES if c[0] == n - 1]
    sfx_ins = []
    for ci, (cn, sn, name, off, gain, pan) in enumerate(clip_cues):
        sfx_ins.append((narr_i + 1 + ci, name, off, gain, sn))
        inputs += ["-i", str(SFX / f"{name}.wav")]
    ec_i = None
    if n == len(EP["clips"]):
        ec_i = narr_i + 1 + len(clip_cues)
        inputs += ["-loop", "1", "-t", str(dur), "-i", str(build_endcard())]

    # ---- audio chain ----
    a_parts = [f"[{narr_i}:a]apad,atrim=0:{dur},aresample=44100, volume=1.05[na]"]
    mix_ids = ["na"]
    for k, (si, name, off, gain, sn) in enumerate(sfx_ins):
        t0 = shots[sn]["t"][0] + off
        ms = max(int(round(t0 * 1000)), 0)
        v = round(0.45 * gain, 3)
        a_parts.append(f"[{si}:a]volume={v},adelay={ms}:all=1,aresample=44100[s{k}]")
        mix_ids.append(f"s{k}")
    a_parts.append(
        f"{''.join(f'[{i}]' for i in mix_ids)}amix=inputs={len(mix_ids)}:normalize=0,"
        f"alimiter=limit=0.92,atrim=0:{dur},aresample=44100[aout]"
    )
    fc.extend(a_parts)

    # ---- endcard overlay (clip 6) ----
    if ec_i is not None:
        fc.append(
            f"[{ec_i}:v]format=rgba,fade=t=in:st=18.3:d=0.7:alpha=1[ecf];"
            f"[vpre][ecf]overlay=0:0:format=auto,format=yuv420p[vout]"
        )
    else:
        fc.append(f"[vpre]format=yuv420p[vout]")

    cmd += inputs + [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(FPS), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        str(OUT / f"clip{n:02d}.mp4"),
    ]
    print(f"clip{n:02d} rendering ({dur}s, {len(groups)} shots-groups, "
          f"{len(clip_cues)} sfx cues) ...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"clip{n:02d} FAILED:\n{r.stderr[-3000:]}")
        return False
    # assert the video stream really has dur*30 frames (xfade bugs truncate silently)
    cnt = subprocess.run(
        ["ffmpeg", "-i", str(OUT / f"clip{n:02d}.mp4"), "-map", "0:v", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    got = None
    for line in cnt.splitlines()[::-1]:
        if line.startswith("frame="):
            got = int(line.split("=")[1].split()[0])
            break
    want_f = round(dur * FPS)
    if got is None or abs(got - want_f) > 3:
        print(f"clip{n:02d} FAILED — frame count {got} != expected {want_f}")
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
