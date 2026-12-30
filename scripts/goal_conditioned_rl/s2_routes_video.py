"""Replay the same held-out launch for frozen CRL and each adaptation route.

    python -m scripts.goal_conditioned_rl.s2_routes_video --root CAMPAIGN \
        --group calibrate --seed 0 --first 13000000 --out comparison.mp4

Each frame shows one 20 Hz step. After the last panel ends, the scores hold
for one second. The adjacent JSON records the evaluator rows and frame ranges.
Requires Pillow and either ffmpeg on PATH or imageio-ffmpeg.
"""

import argparse
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .s2_routes import TARGETS, digest, load_policy, write_json
from .s2_routes_eval import eval_config, play

LABELS = {
    "frozen": "Frozen CRL",
    "goal": "Goal selection",
    "residual": "Action residual",
    "hybrid": "Goal + residual",
}
FPS, CAP = 20, 250
W, H, PANEL = 1472, 1024, 352
CX, CY, HEIGHT = PANEL // 2, 525, 680
BG, CARD, WHITE, MUTED = "#081625", "#14283E", "#F5FAFF", "#AFC5D8"
MINT, PINK, ORANGE, BLUE = "#69E7C3", "#FF9C90", "#FFC17B", "#8DC4FF"


def replay(root, group, target, seed, launch):
    cfg = eval_config(target, CAP)
    traces, rows = [], []
    for name in LABELS:
        path = (
            root / "base.pt"
            if name == "frozen"
            else root / "runs" / group / f"{target}_{name}_{seed}/final.pt"
        )
        trace = []
        (row,) = play(load_policy(path).cpu().eval(), cfg, [launch], CAP, 1, trace=trace)
        assert len(trace) == row["steps"] + 1
        assert trace[-1][4:] == (row["hits"], row["returns"], row["score"])
        if rows:
            assert rows[0]["initial_obs_sha256"] == row["initial_obs_sha256"]
            assert traces[0][0].tolist() == list(trace[0])
        traces.append(np.asarray(trace))
        rows.append(
            dict(
                row,
                target=target,
                method=name,
                seed=seed,
                cap=CAP,
                batch_size=1,
                checkpoint=str(path.relative_to(root)),
                checkpoint_sha256=digest(path),
            )
        )
    return rows, traces, cfg["simulator_params"]


@lru_cache(None)
def font(size):
    for path in ("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, x, y, value, size, color=WHITE, anchor="mm"):
    draw.text((x, y), str(value), font=font(size), fill=color, anchor=anchor)


@lru_cache(None)
def piece(radius, paddle):
    """Subpixel edges on the two discs. Both radii use the table's metric scale."""
    w = radius + 5
    img = Image.new("RGBA", (8 * w, 8 * w))
    d = ImageDraw.Draw(img)
    colors = (
        ("#123E78", "#2478E0", "#163F91", "#5BB6FF")
        if paddle
        else ("#8F3A09", "#FF671E", "#FF9D35", "#FFE3B8")
    )
    for inset, offset, color in [
        (0, 3, "#10263D65"),
        (0, 0, colors[0]),
        (2, -1, colors[1]),
        (radius * 0.42, -1, colors[2]),
        (radius * 0.56, -2, colors[3]),
    ]:
        r = radius - inset
        d.ellipse(tuple(round(v * 4) for v in (w - r, w - r + offset, w + r, w + r + offset)), fill=color)
    return img.resize((2 * w, 2 * w), Image.Resampling.LANCZOS)


def panel(row, trace, params):
    """Prepaint a table. Box2D's positive y direction points up the screen."""
    scale = HEIGHT / params["length"]
    half = round(scale * params["width"] / 2)
    x0, x1, y0, y1 = CX - half, CX + half, CY - HEIGHT // 2, CY + HEIGHT // 2
    base = Image.new("RGB", (PANEL, H), BG)
    d = ImageDraw.Draw(base)
    d.rounded_rectangle((0, 92, PANEL - 1, 966), 18, CARD)
    label(d, CX, 123, LABELS[row["method"]], 29)
    d.rounded_rectangle((x0 - 6, y0 - 6, x1 + 6, y1 + 6), 7, "#A5BCCB", outline="#425A74", width=3)
    d.rectangle((x0, y0, x1, CY), "#C6EDE6")
    d.rectangle((x0, CY, x1, y1), "#E6F0F7")
    for y in range(y0 + 9, y1, 13):
        for x in range(x0 + 8, x1, 13):
            d.point((x, y), "#92AFBD")
    d.ellipse((CX - 50, CY - 50, CX + 50, CY + 50), outline="#91B6C2", width=2)
    for x in range(x0, x1, 18):
        d.line((x, CY, min(x + 9, x1), CY), "#527A90", width=2)
    for x, name, color in [(64, "HITS", ORANGE), (CX, "RETURNS", MINT), (PANEL - 64, "REWARD", WHITE)]:
        label(d, x, 898, name, 17, color)
    xy = np.rint(trace[:, :4] * [scale, -scale, scale, -scale] + [CX, CY, CX, CY]).astype(int)
    sprites = [piece(round(scale * params[k + "_radius"]), k == "paddle") for k in ("paddle", "puck")]
    for i in range(1, len(trace)):
        img = base.copy()
        d = ImageDraw.Draw(img)
        final = i == row["steps"]
        status, color = ("IN PLAY", MINT)
        if final:
            status, color = ("TIME LIMIT", BLUE) if row["timeout"] else ("LOST", PINK)
            ice = img.crop((x0, y0, x1 + 1, y1 + 1))
            img.paste(Image.blend(ice, Image.new("RGB", ice.size, CARD), 0.28), (x0, y0))
        label(d, x0, 158, status, 18, color, "lm")
        label(d, x1, 158, f"{i / FPS:.2f} s", 21, WHITE, "rm")
        for x, value in zip((64, CX, PANEL - 64), trace[i, 4:], strict=True):
            label(d, x, 934, int(value), 33)
        if trace[i, 5] > trace[max(0, i - 5), 5]:
            d.line((x0, CY, x1, CY), "#009B74", width=5)
        for j in range(max(1, i - 3), i + 1):
            age = i - j
            trail = ("#FB8B3F", "#F1AD77", "#E1BEA1", "#CECAC1")[age]
            d.line((*xy[j - 1, 2:], *xy[j, 2:]), trail, width=7 - 2 * age)
            if trace[j, 4] > trace[j - 1, 4]:
                x, y = xy[j, 2:]
                r = 16 + 4 * age
                d.ellipse((x - r, y - r, x + r, y + r), outline="#E76718", width=3)
        for (x, y), sprite in zip(xy[i].reshape(2, 2), sprites, strict=True):
            img.paste(sprite, (x - sprite.width // 2, y - sprite.height // 2), sprite)
        yield img


def frames(rows, traces, params, number, total):
    first = rows[0]
    target = first["target"].upper()
    name = "Calibrated sim" if target == "PROXY" else target
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, 25, 42, name, 39, MINT, "lm")
    label(d, W // 2, 42, "CRL adaptation in simulation", 30)
    label(d, W - 24, 29, f"Target {number} of {total}    /    Seed {first['seed']}", 21, WHITE, "rm")
    label(d, W - 24, 59, f"Launch {first['launch']:,}", 21, MUTED, "rm")
    label(d, 26, 994, "Blue paddle", 22, BLUE, "lm")
    label(d, 190, 994, "Orange puck", 22, ORANGE, "lm")
    label(d, W // 2, 994, "A return crosses center after a hit", 22, WHITE)
    label(d, W - 24, 994, "20 Hz    /    1x speed", 22, MUTED, "rm")
    panels = [panel(r, t, params) for r, t in zip(rows, traces, strict=True)]
    for i in range(1, max(r["steps"] for r in rows) + 1):
        for j, view in enumerate(panels):
            if i <= rows[j]["steps"]:
                # A lost panel remains at its own end state until the next launch.
                img.paste(next(view).crop((0, 92, PANEL, 967)), (14 + j * (PANEL + 12), 92))
        yield img.tobytes()
    last = img.tobytes()
    for _ in range(FPS):
        yield last


def render(root, out, group, seed, first, targets):
    torch.set_num_threads(1)
    ff = shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mp4")
    cmd = [
        ff,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    record = {"group": group, "seed": seed, "first": first, "cap": CAP, "fps": FPS, "frames": 0, "rows": []}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, target in enumerate(targets, 1):
            rows, traces, params = replay(root, group, target, seed, first)
            start = record["frames"]
            for frame in frames(rows, traces, params, j, len(targets)):
                proc.stdin.write(frame)
                record["frames"] += 1
            for row in rows:
                row.update(start_frame=start, scene_frames=record["frames"] - start)
            record["rows"].extend(rows)
            print(target, [(r["method"], r["score"], r["steps"]) for r in rows], flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    tmp.replace(out)
    write_json(out.with_suffix(".json"), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", default="calibrate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--first", type=int, default=13_000_000)
    parser.add_argument(
        "--targets", nargs="+", choices=TARGETS, default=[t for t in TARGETS if not t.startswith("new_")]
    )
    render(**vars(parser.parse_args()))
