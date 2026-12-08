"""Render VID30 frames with the remapped labels (Training/VID31/VID31.json) beside the
original Validation/VID30/VID30.json labels, for manual verification of the remap.

Reads the dataset only; writes the video to work/remap_check/.
Usage: python render_vid30_remap.py [fps] [--every N]
"""
import json, os, subprocess, sys

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = "/home/imran/Desktop/Surgi_Track/data >"
FRAMES = f"{ROOT}/Validation/VID30/Frames"
REMAP = f"{ROOT}/Training/VID31/VID31.json"
ORIG = f"{ROOT}/Validation/VID30/VID30.json"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
OUT_DIR = str(paths.VERIFICATION / "remap_check")
W, H, BAR = 854, 480, 34

fps = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5
every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1

remap = json.load(open(REMAP))
orig = json.load(open(ORIG))
CLS = {c["id"]: c["name"] for c in remap["categories"]["tools"]}
OPS = {0: "null", 1: "MSLH", 2: "ASRH", 3: "MSRH"}
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255)]


def color(tid):
    r, g, b = PALETTE[tid % len(PALETTE)]
    return (b, g, r)


def draw(img, recs, title, title_col):
    img = img.copy()
    for r in recs:
        x, y, w, h = r["tool_bbox"]
        if w <= 0 or h <= 0:
            continue
        p1 = (int(round(x * W)), int(round(y * H)))
        p2 = (int(round((x + w) * W)), int(round((y + h) * H)))
        c = color(r["intraoperative_track"])
        cv2.rectangle(img, p1, p2, c, 2)
        label = (f"{CLS[r['instrument']]} {OPS.get(r['operator'], r['operator'])} "
                 f"io{r['intraoperative_track']}/ic{r['intracorporeal_track']}/v{r['visibility_track']}")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p2[1] + th + 4
        tx = min(max(p1[0], 0), W - tw - 2)
        cv2.rectangle(img, (tx, ty - th - 3), (tx + tw + 2, ty + 3), c, -1)
        cv2.putText(img, label, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    bar = np.full((BAR, W, 3), 30, np.uint8)
    cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, title_col, 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pngs = sorted(int(f[:-4]) for f in os.listdir(FRAMES) if f.endswith(".png"))
    pngs = pngs[::every]
    out = f"{OUT_DIR}/VID30_remap_check_{fps}fps" + (f"_every{every}" if every > 1 else "") + ".mp4"
    size = (2 * W, H + BAR + 26)
    proc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
        stdin=subprocess.PIPE)
    stats = {"frames": 0, "remap_boxes": 0, "orig_boxes": 0}
    for i, fid in enumerate(pngs):
        img = cv2.imread(f"{FRAMES}/{fid:06d}.png")
        k = str(fid)
        r_recs, o_recs = remap["annotations"].get(k, []), orig["annotations"].get(k, [])
        left = draw(img, r_recs, f"REMAPPED  VID31.json  ({len(r_recs)} tools)", (90, 230, 90))
        right = draw(img, o_recs, f"ORIGINAL  VID30.json  ({len(o_recs)} tools)", (90, 90, 240))
        phase = r_recs[0]["phase"] if r_recs else "-"
        foot = np.full((26, 2 * W, 3), 30, np.uint8)
        cv2.putText(foot, f"VID30 frame {fid:06d}   ({i + 1}/{len(pngs)})   t={fid / 25:7.1f}s   "
                    f"remap phase={phase}   box colour = intraoperative track id",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        frame = np.vstack([np.hstack([left, right]), foot])
        proc.stdin.write(frame.tobytes())
        stats["frames"] += 1
        stats["remap_boxes"] += len(r_recs)
        stats["orig_boxes"] += len(o_recs)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(out, stats, f"duration {stats['frames'] / fps / 60:.1f} min")


if __name__ == "__main__":
    main()
