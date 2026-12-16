"""The command line: the page's model and maths, plus what a browser tab can't do: no size limit, every processor
core, GeoTIFFs with map coordinates, many images at once, extra passes (flipped copies, other tile sizes) that say
how many passes found each object, and a comparison of images of the same place on different dates.
"""
import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__, align, config, detect, images, model

IMG = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")


def log(*a, quiet=False):
    if not quiet:
        print(*a, file=sys.stderr, flush=True)


def _font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


# ---- outputs -------------------------------------------------------------------------------------------------------
def boxes_png(a, dets, path):
    im = Image.fromarray(a)
    k = min(1.0, 8000 / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 600))
    f = _font(max(12, round(max(im.size) / 90)))
    for i, x in enumerate(dets):
        col = config.colour(x["top"][0][0])
        b = [x["x1"] * k, x["y1"] * k, x["x2"] * k, x["y2"] * k]
        d.rectangle(b, outline=col, width=lw)
        t = str(i + 1)
        tw = d.textlength(t, font=f)
        d.rectangle([b[0], b[1] - f.size - 4, b[0] + tw + 6, b[1]], fill=col)
        d.text((b[0] + 3, b[1] - f.size - 3), t, font=f, fill=(0, 0, 0))
    band = max(22, round(im.width / 45))
    c = Image.new("RGB", (im.width, im.height + band), (17, 17, 17))
    c.paste(im, (0, 0))
    ImageDraw.Draw(c).text((band * 0.4, im.height + band * 0.25), config.PNG_FOOTER, font=_font(round(band * 0.5)), fill=(229, 231, 235))
    c.save(path)


def write_csv(rows, path):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if cols:
            w.writeheader()
        w.writerows(rows)


def geojson(rows, dets, img, path, name):
    feats = []
    for r, d in zip(rows, dets):
        ring = [img.to_lonlat(x, y) for x, y in ((d["x1"], d["y1"]), (d["x2"], d["y1"]), (d["x2"], d["y2"]), (d["x1"], d["y2"]), (d["x1"], d["y1"]))]
        feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[[[round(a, 7), round(b, 7)] for a, b in ring]]),
                          properties={k: v for k, v in r.items() if k not in ("lon", "lat")} | dict(centre_lon=r["lon"], centre_lat=r["lat"])))
    Path(path).write_text(json.dumps(dict(type="FeatureCollection", name=name, features=feats), indent=1))


# ---- one image -----------------------------------------------------------------------------------------------------
def scan(sess, path, args):
    t0 = time.time()
    img = images.load(path, args.mpp, args.bbox)
    if img.note:
        log("  " + img.note, quiet=args.quiet)
    base = config.tile_for(img.mpp)
    prog = None
    if not args.quiet:
        prog = lambda i, n, text: print(f"\r  {text}   ", end="", file=sys.stderr, flush=True)  # noqa: E731
    dets, n = detect.passes(sess, img.a, base, args.views, args.scales, prog)
    if prog:
        print("\r" + " " * 60 + "\r", end="", file=sys.stderr)
    dets = [d for d in dets if d["score"] >= args.thr and config.keep(d, args)]
    if n > 1 and args.min_found > 1:
        dets = [d for d in dets if d["found_by"] >= args.min_found]
    rows = detect.records(dets, img.W, img.H, img.mpp, n, img.to_lonlat)
    return img, dets, rows, n, round(time.time() - t0, 1)


def save_one(img, dets, rows, n, secs, path, out, stem, args):
    files = {}
    if not args.no_files:
        out.mkdir(parents=True, exist_ok=True)
        files["png"] = str(out / f"{stem}.png")
        boxes_png(img.a, dets, files["png"])
        files["csv"] = str(out / f"{stem}.csv")
        write_csv(rows, files["csv"])
        if img.to_lonlat:
            files["geojson"] = str(out / f"{stem}.geojson")
            geojson(rows, dets, img, files["geojson"], stem)
        files["json"] = str(out / f"{stem}.json")
    counts = {}
    for r in rows:
        counts[r["likely_type"]] = counts.get(r["likely_type"], 0) + 1
    res = dict(tool=f"{config.NAME} {__version__} (OSINT JOURNO), command line", model=config.URL, model_licence=config.LICENCE,
               made=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), image=str(path), image_size_px=[img.W, img.H],
               resolution_m_per_px=round(img.mpp, 3) if img.mpp else None, tile_px=config.tile_for(img.mpp),
               passes=n, views=args.views, scales=list(args.scales), shown_above_confidence=args.thr, seconds=secs,
               found=len(rows), by_type=dict(sorted(counts.items(), key=lambda kv: -kv[1])), note=config.NOTE, files=files,
               detections=rows)
    if files:
        Path(files["json"]).write_text(json.dumps(res, indent=2))
    return res


# ---- comparing images of the same place ----------------------------------------------------------------------------
def positions(img, dets, ref, shift=(0, 0)):
    """Object centres in a shared frame: metres east/north of the first image's centre for georeferenced images,
    else the first image's pixels (scaled if sizes differ, moved by the alignment shift)."""
    out = []
    for d in dets:
        cx, cy = (d["x1"] + d["x2"]) / 2, (d["y1"] + d["y2"]) / 2
        side = max(d["x2"] - d["x1"], d["y2"] - d["y1"])
        if ref["geo"]:
            lon, lat = img.to_lonlat(cx, cy)
            x = (lon - ref["lon0"]) * 111320 * math.cos(math.radians(ref["lat0"]))
            y = (lat - ref["lat0"]) * 110540
            out.append((x, y, side * img.mpp))
        else:
            kx, ky = ref["W"] / img.W, ref["H"] / img.H
            out.append(((cx + shift[0]) * kx, (cy + shift[1]) * ky, side * kx))
    return out


def compare(scans, args, out):
    """Match objects across images in order (dates). Two objects are the same if their centres are within half the
    larger one's length (and at least config.MATCH_M metres, or 12 px without a resolution)."""
    geo = all(s[0].to_lonlat for s in scans)
    first = scans[0][0]
    ref = dict(geo=geo, W=first.W, H=first.H)
    if geo:
        ref["lon0"], ref["lat0"] = first.to_lonlat(first.W / 2, first.H / 2)
    elif any((s[0].W, s[0].H) != (first.W, first.H) for s in scans):
        log("  The images differ in size: positions are scaled to the first image. Use images of exactly the same area.", quiet=args.quiet)
    tol_floor = config.MATCH_M if geo else (config.MATCH_M / first.mpp if first.mpp else 12)
    tracks = []
    for k, (img, dets, rows, *_rest) in enumerate(scans):
        shift = (0, 0)
        if not geo and k and args.align:
            a, b = first.a, img.a
            if b.shape != a.shape:
                b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0])))
            dx, dy, z = align.global_shift(a, b)
            if z >= 3.5:
                shift = (dx, dy)   # moves image k onto image 1, so a point (x, y) in image k is (x + dx, y + dy) there
                log(f"  {Path(str(scans[k][5])).name}: positions moved by {dx}, {dy} px to line up with the first image.", quiet=args.quiet)
        pos = positions(img, dets, ref, shift)
        used = set()
        for j, (x, y, size) in enumerate(pos):
            best, bd = None, None
            for t in tracks:
                if k in t["seen"] or id(t) in used:
                    continue
                lx, ly, ls = t["pos"]
                dist = math.hypot(x - lx, y - ly)
                if dist <= max(tol_floor, 0.5 * max(size, ls)) and (bd is None or dist < bd):
                    best, bd = t, dist
            if best is None:
                best = dict(seen={}, pos=(x, y, size), lonlat=None)
                tracks.append(best)
            best["seen"][k] = rows[j]["likely_type"]
            best["pos"] = (x, y, size)
            used.add(id(best))
            if geo and best["lonlat"] is None:
                best["lonlat"] = (rows[j]["lon"], rows[j]["lat"])
            if not geo and best.get("px") is None:
                best["px"] = (round(x), round(y))
    n = len(scans)
    names = [Path(str(s[5]).split("?")[0]).stem for s in scans]
    stats = dict(in_all=0, arrived=0, left=0, came_and_went=0, other=0)
    rows = []
    for i, t in enumerate(sorted(tracks, key=lambda t: (min(t["seen"]), -len(t["seen"])))):
        ks = sorted(t["seen"])
        if len(ks) == n:
            status = "in all"
        elif ks == list(range(ks[0], n)):
            status = f"arrived by {names[ks[0]]}"
        elif ks == list(range(0, ks[-1] + 1)):
            status = f"gone by {names[ks[-1] + 1]}"
        elif ks == list(range(ks[0], ks[-1] + 1)):
            status = f"came by {names[ks[0]]}, gone by {names[ks[-1] + 1]}"
        else:
            status = "seen in some images only"
        key = ("in_all" if status == "in all" else "arrived" if status.startswith("arrived") else "left" if status.startswith("gone")
               else "came_and_went" if status.startswith("came") else "other")
        stats[key] += 1
        r = dict(object=i + 1, status=status)
        for k in range(n):
            r[names[k]] = t["seen"].get(k, "")
        if geo:
            r["lon"], r["lat"] = t["lonlat"]
        else:
            r["x_px_first_image"], r["y_px_first_image"] = t["px"]
        rows.append(r)
    if not args.no_files:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(rows, out / "changes.csv")
        if geo:
            feats = [dict(type="Feature", geometry=dict(type="Point", coordinates=[r["lon"], r["lat"]]),
                          properties={k: v for k, v in r.items() if k not in ("lon", "lat")}) for r in rows]
            (out / "changes.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=feats), indent=1))
    return stats, rows


# ---- main ----------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog=config.NAME, description=config.DESCRIPTION, epilog=config.EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="images to scan (files, or https:// links to GeoTIFFs)")
    ap.add_argument("--batch", metavar="FOLDER", help="scan every image in a folder, in name order")
    ap.add_argument("--compare", action="store_true",
                    help="the images show the same place at different times, in order: list what arrived, left or stayed")
    ap.add_argument("--align", action="store_true", help="with --compare on ordinary images: line each image up with the first")
    ap.add_argument("--out", default=f"{config.NAME}-out", help="folder for the results (default: %(default)s)")
    ap.add_argument("--mpp", type=float, help=config.MPP_HELP)
    ap.add_argument("--bbox", help="only this area of GeoTIFFs: west,south,east,north in degrees (write --bbox=-1.5,... when it starts with a minus)")
    ap.add_argument("--thr", type=float, default=0.4, help="show objects above this confidence, 0 to 1 (default: %(default)s, as the page)")
    ap.add_argument("--views", type=int, default=1, choices=[1, 2, 4],
                    help="1: as the page; 2: also a mirrored copy; 4: also upside down and both. Each object says how many passes found it")
    ap.add_argument("--scales", default="1", help="tile sizes relative to the usual, e.g. 0.5,1,2 (0.5: objects look twice as big to the model)")
    ap.add_argument("--min-found", type=int, default=1, help="with several passes: keep only objects found by at least this many")
    config.add_options(ap)
    ap.add_argument("--threads", type=int, default=0, help="processor threads (default: all)")
    ap.add_argument("--model", help=f"a local copy of {config.URL.rsplit('/', 1)[1]} (default: downloaded once from Hugging Face)")
    ap.add_argument("--no-files", action="store_true", help="print the summary only; write no result files")
    ap.add_argument("--json", action="store_true", help="print the full results as JSON on standard output")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"{config.NAME} {__version__}")
    args = ap.parse_args(argv)
    try:
        args.scales = tuple(float(s) for s in args.scales.split(","))
        assert all(0.1 <= s <= 4 for s in args.scales)
    except (ValueError, AssertionError):
        ap.error("--scales takes numbers between 0.1 and 4, e.g. 0.5,1,2")
    if args.bbox:
        try:
            args.bbox = tuple(float(v) for v in args.bbox.split(","))
            assert len(args.bbox) == 4
        except (ValueError, AssertionError):
            ap.error("--bbox takes west,south,east,north in degrees, e.g. --bbox=-76.33,36.94,-76.31,36.96")

    paths = list(args.images)
    if args.batch:
        paths += [str(p) for p in sorted(Path(args.batch).iterdir()) if p.suffix.lower() in IMG]
    if not paths:
        ap.error("nothing to scan: give one or more images, or --batch FOLDER")
    for p in paths:
        if not p.startswith(("http://", "https://")) and not Path(p).exists():
            ap.error(f"no such file: {p}")
    if args.compare and len(paths) < 2:
        ap.error("--compare needs two or more images of the same place")

    sess = model.session(args.model, args.threads, args.quiet)
    out, used, results, scans = Path(args.out), set(), [], []
    for p in paths:
        log(Path(p.split("?")[0]).name, quiet=args.quiet)
        img, dets, rows, n, secs = scan(sess, p, args)
        stem = Path(p.split("?")[0]).stem
        s, k = stem, 2
        while s in used:
            s, k = f"{stem}-{k}", k + 1
        used.add(s)
        res = save_one(img, dets, rows, n, secs, p, out, s, args)
        results.append(res)
        log("  " + config.summary(res), quiet=args.quiet)
        scans.append((img, dets, rows, n, secs, p) if args.compare else (None,) * 6)
        if not args.compare:
            del img

    if not args.no_files:
        out.mkdir(parents=True, exist_ok=True)
        types = []
        for r in results:
            types += [t for t in r["by_type"] if t not in types]
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "found", "resolution_m_per_px", "passes", "seconds", *types, "files"])
            for r in results:
                w.writerow([r["image"], r["found"], r["resolution_m_per_px"] or "", r["passes"], r["seconds"],
                            *[r["by_type"].get(t, 0) for t in types], r["files"].get("json", "")])
    changes = None
    if args.compare:
        stats, crow = compare(scans, args, out)
        changes = dict(stats=stats, objects=crow)
        log(f"Compared {len(scans)} images: {stats['in_all']} in all, {stats['arrived']} arrived, {stats['left']} left, "
            f"{stats['came_and_went']} came and went" + (f", {stats['other']} seen in some only" if stats["other"] else "") +
            ". An object that moved counts as one leaving and one arriving; a missed detection looks like a departure: check each.",
            quiet=args.quiet)
    if not args.no_files:
        log(f"Results in {out}/ (summary.csv" + (", changes.csv" if args.compare else "") + ", and a .png, .csv, .json per image; .geojson for GeoTIFFs).", quiet=args.quiet)
    if args.json:
        o = results if len(results) > 1 else results[0]
        print(json.dumps(dict(images=o, changes=changes) if changes else o, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
