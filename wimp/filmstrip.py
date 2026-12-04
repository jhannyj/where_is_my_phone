"""Turn a run's saved search-camera images (look_NN.png, from --show-camera
or --camera-dir) into one filmstrip image and, optionally, a GIF.

    python -m wimp.filmstrip outputs/visual_fetch_camera_smoke0.9
    python -m wimp.filmstrip DIR --trial-log RUN.json --gif DIR/looks.gif --cols 8

Each frame is labelled with its look number and, if the run's trial log is
given (or the labels are passed in), its red-pixel count against the
threshold, PARTIAL (0 < n < threshold) or DETECT. Writes DIR/filmstrip.png
by default. Display only; no Drake needed.
"""

import argparse
import json
import os
import re

import numpy as np

LOOK_RE = re.compile(r"^look_(\d+)\.png$")


def look_images(camera_dir):
    """[(look number, path)] of the look_NN.png files, in look order."""
    out = []
    for name in os.listdir(camera_dir):
        m = LOOK_RE.match(name)
        if m:
            out.append((int(m.group(1)), os.path.join(camera_dir, name)))
    return sorted(out)


def _label(look_no, rec):
    if rec is None:
        return f"look {look_no}"
    if rec.get("kind") == "closeup":      # D-033 wrist-camera close-up
        return (f"look {look_no}: close-up {rec.get('closeup_red_points')} red pts "
                f"{'FOUND' if rec.get('closeup_outcome') == 'found' else 'miss'}")
    n, thr = rec.get("red_pixels"), rec.get("threshold_px")
    tag = " DETECT" if rec.get("detected") else (" PARTIAL" if rec.get("partial") else "")
    return f"look {look_no}: {n}/{thr} px{tag}"


def make_filmstrip(camera_dir, looks=None, out=None, cols=6, scale=0.5, gif=None,
                   gif_ms=700):
    """Tile the look images of ``camera_dir`` into one PNG (``out``, default
    camera_dir/filmstrip.png); ``looks`` = per-look records of the trial log
    (labels). ``gif`` = path for an animated GIF of the same frames.
    Returns the PNG path, or None if there are no images."""
    from PIL import Image, ImageDraw

    frames = look_images(camera_dir)
    if not frames:
        return None
    by_look = {int(r["look"]): r for r in (looks or [])}
    tiles = []
    for look_no, path in frames:
        im = Image.open(path).convert("RGB")
        if scale != 1.0:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
        banner = 14
        tile = Image.new("RGB", (im.width, im.height + banner), (255, 255, 255))
        tile.paste(im, (0, banner))
        rec = by_look.get(look_no)
        color = (0, 0, 0)
        if rec is not None and rec.get("detected"):
            color = (200, 0, 0)
        elif rec is not None and rec.get("partial"):
            color = (200, 110, 0)
        ImageDraw.Draw(tile).text((3, 1), _label(look_no, rec), fill=color)
        tiles.append(tile)
    cols = max(1, min(int(cols), len(tiles)))
    rows = int(np.ceil(len(tiles) / cols))
    w, h = tiles[0].width, tiles[0].height
    pad = 2
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), (200, 200, 200))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (pad + c * (w + pad), pad + r * (h + pad)))
    out = out or os.path.join(camera_dir, "filmstrip.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sheet.save(out)
    if gif:
        tiles[0].save(gif, save_all=True, append_images=tiles[1:], duration=gif_ms, loop=0)
    print(f"Filmstrip of {len(tiles)} looks: {out}" + (f" (GIF {gif})" if gif else ""),
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("camera_dir", help="folder with look_NN.png images")
    ap.add_argument("--out", default=None, help="PNG path (default DIR/filmstrip.png)")
    ap.add_argument("--gif", default=None, help="also write an animated GIF here")
    ap.add_argument("--trial-log", default=None, help="the run's raw trial log (labels)")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--scale", type=float, default=0.5, help="frame scale (images are 320x240)")
    args = ap.parse_args()
    looks = None
    if args.trial_log:
        with open(args.trial_log) as f:
            looks = json.load(f).get("looks")
    if make_filmstrip(args.camera_dir, looks=looks, out=args.out, cols=args.cols,
                      scale=args.scale, gif=args.gif) is None:
        raise SystemExit(f"no look_NN.png images in {args.camera_dir}")


if __name__ == "__main__":
    main()
