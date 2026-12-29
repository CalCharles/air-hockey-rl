"""Render the true Box2D trajectories from s2_rallies as synchronized, overhead MP4s.

python -m scripts.goal_conditioned_rl.s2_rally_video OUTPUT --workers 4
Requires OpenCV, Pillow, Lato fonts and ffmpeg (on PATH or via imageio-ffmpeg).
"""

import argparse
import functools
import json
import multiprocessing as mp
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .s2_rallies import CAP, FIRST, HZ, LABELS

W, H = 1600, 1080
HOLD = 30
SCALE = 752 / 1.9304
Y0, YC = 176, 552
HALF = round(0.4318 * SCALE)
PANEL = 388
CX = PANEL // 2
AA = cv2.LINE_AA
FONT = Path(os.environ.get("LATO_DIR", "/usr/share/fonts/truetype/lato"))
LEARNING = ("initial", "direct_34k", "direct_1m", "direct_2m")
TRANSFER = ("crl_frozen", "crl_weighted", "td3_full", "direct_2m")
NAMES = dict(
    LABELS,
    initial="Untrained",
    crl_weighted="Tuned CRL · 34k",
    td3_full="Tuned TD3 · 34k",
    direct_2m="TD3 · 2M",
    selected="TD3 · validation",
)
REASONS = {
    "puck_hit_bottom": "Puck hit bottom edge",
    "puck_passed_paddle": "Puck passed paddle",
    "puck_hit_bottom+puck_passed_paddle": "Past paddle at bottom",
    "timeout": "Puck still in play",
}


def videos():
    # Each scene specifies target, training seed, launch offset and on-screen caption.
    result = {
        "learning": (
            "TD3 training",
            LEARNING,
            [(0, 0, 0, "Three returns at 2M"), (0, 0, 1, "A miss at 2M"), (0, 0, 819, "Six returns at 2M")],
        ),
        "transfer": (
            "Transfer vs. target TD3",
            TRANSFER,
            [
                (0, 0, 0, "First test launch"),
                (3, 0, 839, "Tuned CRL lasts 12.5 s"),
                (0, 0, 978, "Two long rallies"),
            ],
        ),
        "taps": ("TD3 training", LEARNING, [(4, 2, 399, "Repeated taps at 34k")]),
    }
    for t in range(5):
        launches = [(t, 0, i, "First three launches") for i in range(3)]
        result[f"s2_{t}_training"] = ("TD3 training", LEARNING, launches)
        result[f"s2_{t}_transfer"] = ("Transfer vs. target TD3", TRANSFER, launches)
    return result


def bgr(code):
    return tuple(bytes.fromhex(code)[::-1])


BG, PANEL_BG, WHITE, GRAY, LINE = map(bgr, ("0a1321", "122237", "f5f9ff", "b4c5dc", "324865"))
MINT, AMBER, RED, BLUE = map(bgr, ("53eac2", "ffba60", "ff8e8b", "92c9ff"))


def rounded(a, x1, y1, x2, y2, r, col):
    cv2.rectangle(a, (x1 + r, y1), (x2 - r, y2), col, -1)
    cv2.rectangle(a, (x1, y1 + r), (x2, y2 - r), col, -1)
    for x in (x1 + r, x2 - r):
        for y in (y1 + r, y2 - r):
            cv2.circle(a, (x, y), r, col, -1, AA)


@functools.lru_cache(maxsize=40)
def font(size, weight):
    return ImageFont.truetype(str(FONT / f"Lato-{weight}.ttf"), size)


@functools.lru_cache(maxsize=1024)
def glyph(s, size, weight, color):
    f = font(size, weight)
    l, t, r, b = f.getbbox(s)
    mask = Image.new("L", (r - l, b - t))
    ImageDraw.Draw(mask).text((-l, -t), s, 255, font=f)
    alpha = np.array(mask, dtype=np.uint16)[:, :, None]
    return alpha * np.array(color, np.uint16), 255 - alpha


def text(a, x, y, s, size, color=WHITE, weight="Bold", anchor="center"):
    front, trans = glyph(s, size, weight, color)
    h, w = front.shape[:2]
    x -= dict(center=w // 2, left=0, right=w)[anchor]
    y -= h // 2
    area = a[y : y + h, x : x + w]
    area[:] = (area * trans + front + 127) // 255


@functools.lru_cache(maxsize=1)
def rink():
    a = np.full((H, PANEL, 3), BG, np.uint8)
    rounded(a, 5, 111, PANEL - 6, 1009, 18, PANEL_BG)
    x0, x1, y1 = CX - HALF, CX + HALF, 2 * YC - Y0
    rounded(a, x0 - 8, Y0 - 8, x1 + 8, y1 + 8, 11, bgr("071322"))
    rounded(a, x0 - 5, Y0 - 5, x1 + 5, y1 + 5, 7, bgr("6a839f"))
    rounded(a, x0 - 3, Y0 - 3, x1 + 3, y1 + 3, 5, bgr("bacfdb"))
    # Both axes use the same pixels per metre, including the puck and paddle.
    y, x = np.mgrid[Y0 : y1 + 1, x0 : x1 + 1]
    shade = 10 * ((x - CX) / HALF) ** 2 + 3 * ((y - YC) / (YC - Y0)) ** 2
    shade += 8 * np.exp(-np.minimum.reduce([x - x0, x1 - x, y - Y0, y1 - y]) / 5.0)
    base = np.where((y < YC)[:, :, None], bgr("c4eee7"), bgr("e4ebf2"))
    a[Y0 : y1 + 1, x0 : x1 + 1] = np.clip(base - shade[:, :, None], 0, 255)
    for yy in range(Y0 + 12, y1, 14):
        for xx in range(x0 + 7, x1, 14):
            a[yy, xx] = a[yy, xx] - 43
    cv2.circle(a, (CX, YC), 58, bgr("93b7c5"), 2, AA)
    cv2.circle(a, (CX, YC), 5, bgr("80a5b7"), -1, AA)
    for x in range(x0, x1, 20):
        cv2.line(a, (x, YC), (min(x + 11, x1), YC), bgr("52788c"), 2, AA)
    cv2.line(a, (CX - 22, 950), (CX - 22, 994), LINE, 2, AA)
    return a


def disc(a, xy, paddle=False):
    x, y = map(int, xy)
    r = round(SCALE * (0.0508 if paddle else 0.03175))
    # Soft contact shadow, then the rim and face of the playing piece.
    area = a[y - r : y + r + 9, x - r - 4 : x + r + 5]
    sh = area.copy()
    cv2.circle(sh, (r + 5, r + 4), r + 1, bgr("071322"), -1, AA)
    cv2.addWeighted(sh, 0.29, area, 0.71, 0, dst=area)
    if paddle:
        cv2.circle(a, (x, y), r, bgr("0e2656"), -1, AA)
        cv2.circle(a, (x, y - 1), r - 2, bgr("2867df"), -1, AA)
        cv2.ellipse(a, (x, y - 1), (r - 3, r - 3), 0, 198, 316, bgr("80bcff"), 2, AA)
        cv2.circle(a, (x, y), r - 7, bgr("133877"), -1, AA)
        cv2.circle(a, (x, y - 3), r - 9, bgr("10317c"), -1, AA)
        cv2.circle(a, (x, y - 4), r - 10, bgr("4f90ff"), -1, AA)
        cv2.circle(a, (x, y - 4), r - 12, bgr("2471ed"), -1, AA)
    else:
        cv2.circle(a, (x, y), r, bgr("8c330c"), -1, AA)
        cv2.circle(a, (x, y - 1), r - 1, bgr("fa611a"), -1, AA)
        cv2.circle(a, (x, y - 1), r - 4, bgr("ff882a"), -1, AA)
        cv2.ellipse(a, (x, y), (r - 3, r - 3), 0, 202, 313, bgr("ffce7f"), 2, AA)


def read(root, target, method, seed, offset):
    if method in {"crl_frozen", "td3_frozen"}:
        seed = 0
    paths = sorted((root / "traces").glob(f"s2_{target}_{method}_{seed}_*.npz"))
    path = max(p for p in paths if int(p.stem.rsplit("_", 1)[1]) <= offset)
    with np.load(path) as f:
        i = offset - int(f["start"])
        idx = np.r_[0, np.cumsum(f["length"] + 1)]
        segment = slice(idx[i], idx[i + 1])
        poses = f["poses"][segment]
        events = f["events"][segment]
        reason = str(f["reason"][i])
    return poses, events, reason


class View:
    def __init__(self, method, poses, events, reason):
        self.n = len(poses) - 1
        self.reason = reason
        self.base = rink().copy()
        text(self.base, CX, 140, NAMES[method], 31, WHITE, "Heavy")
        self.xy = np.rint(poses * [SCALE, -SCALE, SCALE, -SCALE] + [CX, YC, CX, YC]).astype(np.int32)
        self.events = events
        self.tot = events.cumsum(axis=0)
        times = np.arange(len(events))[:, None]
        self.age = times - np.maximum.accumulate(np.where(events > 0, times, -100), axis=0)
        self.final = None

    def draw(self, t):
        if self.final is not None:
            return self.final
        a = self.base.copy()
        k = min(t, self.n)
        ended = k == self.n
        hit_age, _, ret_age = self.age[k]
        hits, _, sent = self.tot[k]
        pad, puck = self.xy[k].reshape(2, 2)
        if ended:
            # A thin line preserves the path on the frozen last state.
            cv2.polylines(a, [self.xy[: k + 1, 2:].copy()], False, bgr("bc8d68"), 2, AA)
            ice = a[Y0 : 2 * YC - Y0 + 1, CX - HALF : CX + HALF + 1]
            cv2.addWeighted(ice, 0.62, np.full_like(ice, BG), 0.38, 0, dst=ice)
        else:
            if ret_age < 6:
                cv2.line(a, (CX - HALF, YC), (CX + HALF, YC), bgr("0ab28b"), 5 - int(ret_age // 2), AA)
            if hit_age < 5:
                pt = self.xy[k - hit_age, 2:]
                cv2.circle(a, pt, int(18 + 4 * hit_age), bgr("fc7f30"), 2, AA)
        # A short tapered trail shows the last 200 ms with no interpolation of physics.
        for i in range(max(1, k - 3), k + 1):
            j = k - i
            cv2.line(
                a,
                self.xy[i - 1, 2:],
                self.xy[i, 2:],
                bgr(["ff9243", "fbb36e", "e9bf99", "d0c6b8"][j]),
                7 - 2 * j,
                AA,
            )
        disc(a, pad, True)
        disc(a, puck)
        if ended:
            survived = self.reason == "timeout"
            status, color = ("TIME LIMIT", MINT) if survived else ("LOST", RED)
            # Place the badge away from the final puck and paddle.
            y = YC + 98 if puck[1] < YC - 53 else YC - 165
            rounded(a, CX - 144, y - 51, CX + 144, y + 51, 12, BG)
            text(a, CX, y - 17, f"{status}   {k/HZ:.2f} s", 26, color, "Heavy")
            text(a, CX, y + 21, REASONS[self.reason], 21, WHITE, "Bold")
        for value, label, x, age, color in [
            (hits, "HIT" if hits == 1 else "HITS", CX - 120, hit_age, AMBER),
            (sent, "SENT BACK", CX + 45, ret_age, MINT),
        ]:
            text(a, x, 971, str(value), 44, color if age < 7 else WHITE, "Black", "right")
            text(a, x + 12, 973, label, 21, color, "Heavy", "left")
        if ended:
            self.final = a
        return a


def scene(root, movie, number):
    title, methods, clips = movie
    target, seed, launch, caption = clips[number]
    tables = [View(m, *read(root, target, m, seed, launch)) for m in methods]
    a = np.full((H, W, 3), BG, np.uint8)
    text(a, 32, 34, "S2 JUGGLING", 34, MINT, "Black", "left")
    text(a, 271, 34, "/   " + title, 32, WHITE, "Heavy", "left")
    text(
        a,
        32,
        76,
        f"S2_{target}     •     Training seed {seed}     •     Launch {FIRST+launch:,}",
        22,
        GRAY,
        "Bold",
        "left",
    )
    text(a, 1194, 34, caption, 28, WHITE, "Heavy", "right")
    text(a, 1194, 75, f"EPISODE   {number+1} / {len(clips)}", 19, GRAY, "Heavy", "right")
    cv2.line(a, (1222, 18), (1222, 85), LINE, 2)
    text(a, 1569, 35, " / 12.50 s", 32, GRAY, "Heavy", "right")
    cv2.line(a, (32, 98), (W - 32, 98), LINE, 3, AA)
    for x, color, s in [(45, BLUE, "Paddle"), (193, AMBER, "Puck")]:
        cv2.circle(a, (x, 1043), 10, color, -1, AA)
        text(a, x + 21, 1043, s, 23, WHITE, "Bold", "left")
    text(a, 334, 1043, "HITS", 22, AMBER, "Black", "left")
    text(a, 398, 1043, "Paddle–puck impacts", 22, WHITE, "Bold", "left")
    text(a, 667, 1043, "SENT BACK", 22, MINT, "Black", "left")
    text(a, 800, 1043, "Crossed center after a hit", 22, WHITE, "Bold", "left")
    text(a, 1569, 1043, "20 Hz    /    250 steps    /    1× speed", 22, GRAY, "Bold", "right")
    for t in range(1, CAP + 1):
        frame = a.copy()
        for i, v in enumerate(tables):
            left = (W - PANEL * 4) // 2 + i * PANEL
            frame[108:1014, left : left + PANEL] = v.draw(t)[108:1014]
        text(frame, 1418, 35, f"{t/HZ:.2f}", 40, WHITE, "Black", "right")
        text(frame, 1566, 76, f"STEP   {t:03d}   /   {CAP}", 20, MINT, "Heavy", "right")
        cv2.line(frame, (32, 98), (32 + round((W - 64) * t / CAP), 98), MINT, 3, AA)
        yield frame
    # A score hold after the clock stops is identical for all episodes.
    for _ in range(HOLD):
        yield frame


def encode(spec):
    root, name = spec
    ff = shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    out = root / "videos" / (name + ".mp4")
    tmp = out.with_suffix(".partial.mp4")
    cmd = [
        ff,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(HZ),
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
    movie = videos()[name]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(len(movie[2])):
            for a in scene(root, movie, i):
                proc.stdin.write(memoryview(a))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg failed on {name}")
    cap = cv2.VideoCapture(str(tmp))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == HZ
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == len(movie[2]) * (CAP + HOLD)
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (W, H)
    cap.release()
    tmp.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = args.root
    (root / "videos").mkdir(parents=True, exist_ok=True)
    if args.preview:
        for name, i, target in [
            ("learning", 0, 30),
            ("learning", 0, 77),
            ("transfer", 2, CAP),
            ("taps", 0, CAP),
        ]:
            for k, frame in enumerate(scene(root, videos()[name], i), 1):
                if k == target:
                    assert cv2.imwrite(str(root / f"{name}_{k}.png"), frame)
                    break
        return
    (root / "videos" / "clips.json").write_text(json.dumps(videos(), indent=2))
    with mp.get_context("fork").Pool(args.workers) as pool:
        for out in pool.imap_unordered(encode, [(root, k) for k in (args.only or videos())]):
            print(out, flush=True)


if __name__ == "__main__":
    main()
