#!/usr/bin/env python3
"""AROX merge special — EP001 + EP002 fast-cut into one ~2 minute episode.

Strategy (speech-safe by construction):
  * EP001 segments only start/end at clip boundaries (each clip's narration is a
    self-contained wav at t=0, so boundaries can never split a line) plus the
    dialogue-free tail window. Every boundary is preceded by measured silence.
  * EP002 segments are framed around the cross-correlation-measured narration
    windows: NARR1 24.005-33.816, NARR2 80.005-95.400, NARR3 109.005-115.915.
  * Speech sped 1.5-1.7x (atempo keeps pitch natural), silent visuals 1.8-2.2x.
  * 10 joins = 0.25s crossfades (video xfade + audio acrossfade) so durations
    stay locked together.
  * Two-step loudness: audio-only concat -> loudnorm pass1 -> single final
    encode (linear loudnorm, crf23 aq-mode=3, faststart).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FF = ["ffmpeg", "-v", "error", "-y"]
D_XFADE = 0.25

EP1 = REPO / "my-series/ep001-before-everything/ep001_final.mp4"
EP2 = REPO / "my-series/ep002-the-first-breath/ep002_final.mp4"

# (name, source, start, end, speed)
SEGMENTS = [
    ("s01", EP1,  0.0,  24.0, 1.7),   # C1 void/spark
    ("s02", EP1, 23.8,  46.0, 1.7),   # C2 spark blazes (starts in pre-boundary silence)
    ("s03", EP1, 60.8,  80.0, 1.7),   # C4 three emerge (skips C3)
    ("s04", EP1, 79.7,  97.0, 1.7),   # C5 beings + eyes
    ("s05", EP1, 96.8, 116.5, 1.7),   # C6 omen + beginning, ends in TBC sink
    ("s06", EP2,  6.0,  24.0, 2.2),   # young universe -> wave (silent)
    ("s07", EP2, 23.7,  41.0, 1.5),   # NARR1 + worlds form + quiet wonder
    ("s08", EP2, 44.0,  57.0, 1.8),   # second being star (silent)
    ("s09", EP2, 64.0,  80.0, 1.8),   # thread + third watches (silent)
    ("s10", EP2, 79.7,  97.0, 1.5),   # NARR2 + formation
    ("s11", EP2, 99.0, 120.0, 1.5),   # pull away + NARR3 + TO BE CONTINUED
]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED:", " ".join(map(str, cmd)), file=sys.stderr)
        print(r.stderr[-3000:], file=sys.stderr)
        sys.exit(1)


def probe_dur(p):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(p)],
        capture_output=True, text=True, check=True)
    out = r.stdout.strip()
    if out.startswith("{"):
        import re
        m = re.search(r'"duration"\s*:\s*([0-9.]+)', out)
        return float(m.group(1))
    return float(out.splitlines()[0])


def atempo_chain(f):
    """atempo accepts <= 2.0 per instance on some builds — chain to be safe."""
    if f <= 2.0:
        return f"atempo={f:.6f}"
    a, b = 2.0, f / 2.0
    return f"atempo={a:.6f},atempo={b:.6f}"


def main():
    inter = ROOT / "intermediate"
    inter.mkdir(exist_ok=True)

    # ---- pass 1: speed-adjusted intermediates ----
    print("== pass 1: intermediates ==")
    durs = []
    for name, src, t0, t1, f in SEGMENTS:
        out = inter / f"{name}.mp4"
        dur = (t1 - t0) / f
        durs.append(dur)
        if out.exists() and abs(probe_dur(out) - dur) < 0.05:
            print(f"  {name} cached {dur:.3f}s")
            continue
        vf = (f"[0:v]setpts=PTS/{f:.6f},fps=30,scale=1080:1920:flags=lanczos,"
              f"setsar=1,format=yuv420p[v]")
        af = (f"[0:a]{atempo_chain(f)},aresample=44100,"
              f"aformat=channel_layouts=stereo,apad[a]")
        run(FF + ["-ss", str(t0), "-t", str(t1 - t0), "-i", str(src),
                  "-filter_complex", vf + ";" + af,
                  "-map", "[v]", "-map", "[a]", "-t", f"{dur:.6f}",
                  "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                  "-pix_fmt", "yuv420p", "-r", "30", "-g", "30",
                  "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                  str(out)])
        got = probe_dur(out)
        print(f"  {name} {dur:.3f}s (file {got:.3f}s)")
        assert abs(got - dur) < 0.06, (name, got, dur)

    total = sum(durs) - (len(durs) - 1) * D_XFADE
    print(f"  planned total: {total:.3f}s")

    # ---- pass 2: audio-only concat -> loudnorm pass1 ----
    print("== pass 2: loudnorm measure ==")
    n = len(durs)
    a_ops, a_prev, off = [], "[0:a]", 1
    for i in range(1, n):
        a_ops.append(f"{a_prev}[{i}:a]acrossfade=d={D_XFADE}[a{off}]")
        a_prev = f"[a{off}]"
        off += 1
    a_ops.append(f"{a_prev}atrim=0:{total:.6f},loudnorm=print_format=json[ao]")
    inputs = []
    for name, *_ in SEGMENTS:
        inputs += ["-i", str(inter / f"{name}.mp4")]
    r = subprocess.run(["ffmpeg", "-v", "info"] + inputs + [
                       "-filter_complex", ";".join(a_ops),
                       "-map", "[ao]", "-f", "null", "-"],
                       capture_output=True, text=True)
    # loudnorm print_format=json goes to stderr at INFO level
    import re
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    if not blocks:
        print(r.stderr[-2000:], file=sys.stderr)
        sys.exit("loudnorm measure failed")
    m = json.loads(blocks[-1])
    print("  measured:", {k: m[k] for k in
                          ("input_i", "input_tp", "input_lra", "input_thresh")})
    li, ltp, llra, lth = (m["input_i"], m["input_tp"],
                          m["input_lra"], m["input_thresh"])

    # ---- pass 3: final encode ----
    print("== pass 3: final ==")
    v_ops, v_prev, off = [], "[0:v]", 1
    offset = 0.0
    for i in range(1, n):
        offset += durs[i - 1] - D_XFADE  # start of fade = end of accumulated - d
        v_ops.append(f"{v_prev}[{i}:a]" if False else
                     f"{v_prev}[{i}:v]xfade=transition=fade:"
                     f"duration={D_XFADE}:offset={offset:.6f}[v{off}]")
        v_prev = f"[v{off}]"
        off += 1
    v_ops.append(f"{v_prev}format=yuv420p[vout]")
    a_ops2 = list(a_ops)
    # replace final loudnorm-print with real loudnorm
    a_ops2[-1] = (a_prev + f"atrim=0:{total:.6f},"
                  f"loudnorm=I=-14:TP=-1.5:LRA=11:"
                  f"measured_I={li}:measured_TP={ltp}:measured_LRA={llra}:"
                  f"measured_thresh={lth}:linear=true:print_format=summary[ao]")
    fc = ";".join(v_ops + a_ops2)
    out_final = ROOT / "ep001_002_merged.mp4"
    inputs = []
    for name, *_ in SEGMENTS:
        inputs += ["-i", str(inter / f"{name}.mp4")]
    run(["ffmpeg", "-v", "info", "-y"] + inputs + ["-filter_complex", fc,
        "-map", "[vout]", "-map", "[ao]",
        "-c:v", "libx264", "-crf", "23", "-preset", "medium",
        "-x264-params", "aq-mode=3", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart", str(out_final)])
    d = probe_dur(out_final)
    size = out_final.stat().st_size
    print(f"  final: {d:.3f}s  {size:,} bytes")
    json.dump({"segments": [list(s) for s in SEGMENTS], "durations": durs,
               "total": total, "final_duration": d, "size": size},
              open(ROOT / "merge_plan.json", "w"), indent=1)


if __name__ == "__main__":
    main()
