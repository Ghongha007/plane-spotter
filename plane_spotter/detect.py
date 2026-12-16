"""Detection maths, the same as the page's detect.js: tiles stretched to the model's input, RT-DETR outputs decoded
into boxes with their top three types, duplicates from overlapping tiles merged. Plus what the page doesn't do:
several passes (flipped copies, other tile sizes) merged into one list, each object counting the passes that found it.
"""
import numpy as np
from PIL import Image

from . import config


def sig(x):
    return 1 / (1 + np.exp(-x))


def decode(logits, boxes, tile, threshold):
    """logits [Q, C], boxes [Q, 4] (cx, cy, w, h as fractions of the tile) -> detections above the threshold, with
    their top three types, in the image's pixels."""
    p = sig(logits)
    order = np.argsort(-p, axis=1)[:, :3]
    out = []
    for q in range(p.shape[0]):
        best = p[q, order[q, 0]]
        if best < threshold:
            continue
        cx, cy, w, h = (float(v) for v in boxes[q])
        out.append(dict(x1=tile["x"] + (cx - w / 2) * tile["w"], y1=tile["y"] + (cy - h / 2) * tile["h"],
                        x2=tile["x"] + (cx + w / 2) * tile["w"], y2=tile["y"] + (cy + h / 2) * tile["h"],
                        score=float(best), top=[(int(c), float(p[q, c])) for c in order[q]]))
    return out


def iou(a, b):
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    i = ix * iy
    u = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i
    return i / u if u > 0 else 0.0


def inside(a, b):
    """How much of a lies inside b."""
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    area = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    return ix * iy / area if area > 0 else 0.0


def area(d):
    return (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])


def same(k, d, thr=0.5):
    if iou(k, d) > thr:
        return True
    return bool(config.MERGE_CONTAINED) and area(k) > area(d) and inside(d, k) > config.MERGE_CONTAINED


def merge(dets, thr=0.5):
    """Duplicates from overlapping tiles (and the model's own near-duplicates): keep the highest score."""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if not any(same(k, d, thr) for k in keep):
            keep.append(d)
    return keep


def _tile_input(img, t, flip):
    crop = Image.fromarray(img[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]])
    crop = crop.resize((config.SIZE, config.SIZE), Image.BILINEAR)
    a = np.asarray(crop, np.float32) / 255.0
    if flip in ("h", "hv"):
        a = a[:, ::-1]
    if flip in ("v", "hv"):
        a = a[::-1, :]
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def one_pass(session, img, tile_size, flip="", progress=None, threshold=0.1):
    """Scan the whole image once with tiles of tile_size px (optionally flipped), merged as the page does."""
    H, W = img.shape[:2]
    T = config.tiles(W, H, tile_size)
    found = []
    for i, t in enumerate(T):
        out = session.run(["logits", "pred_boxes"], {"pixel_values": _tile_input(img, t, flip)})
        logits, boxes = out[0][0], out[1][0].copy()
        if flip in ("h", "hv"):
            boxes[:, 0] = 1 - boxes[:, 0]
        if flip in ("v", "hv"):
            boxes[:, 1] = 1 - boxes[:, 1]
        found += decode(logits, boxes, t, threshold)
        if progress:
            progress(i + 1, len(T))
    return merge(found)


def passes(session, img, base_tile, views=1, scales=(1.0,), progress=None):
    """Several passes merged: views 1 (as the page), 2 (+ mirrored), 4 (+ upside down, + both); scales multiply the
    tile size (0.5: objects look twice as big to the model). Each object gets "found_by": how many passes found it.
    With a single pass the result is the page's."""
    flips = ["", "h", "v", "hv"][:max(1, min(4, views))]
    runs = [(s, f) for s in scales for f in flips]
    per = []
    for k, (s, f) in enumerate(runs):
        size = max(64, round(base_tile * s))
        cb = (lambda i, n, k=k: progress(k * 1000 + i, len(runs) * 1000, f"pass {k + 1} of {len(runs)}: part {i} of {n}")) if progress else None
        per.append(one_pass(session, img, size, f, cb))
    if len(runs) == 1:
        for d in per[0]:
            d["found_by"] = 1
        return per[0], 1
    allm = merge([d for p in per for d in p])
    for d in allm:
        d["found_by"] = sum(1 for p in per if any(same(d, e) or same(e, d) for e in p))
    return allm, len(runs)


def length_range(d, mpp):
    """Rough size in metres from a box: between its longer side and its diagonal (the box is upright, so an object
    lying diagonally fills it corner to corner)."""
    if not mpp or mpp <= 0:
        return None
    w, h = d["x2"] - d["x1"], d["y2"] - d["y1"]
    return max(w, h) * mpp, float(np.hypot(w, h)) * mpp


def round_m(m):
    return round(m / 5) * 5 if m >= 50 else round(m)


def records(dets, W, H, mpp, n_passes=1, to_lonlat=None):
    out = []
    for i, d in enumerate(dets):
        r = length_range(d, mpp)
        c = d["top"][0][0]
        row = dict(number=i + 1, likely_type=config.name(c), confidence=round(d["top"][0][1], 3),
                   also_possible="; ".join(f"{config.name(t)} ({round(p * 100)}%)" for t, p in d["top"][1:]),
                   x1=round(d["x1"]), y1=round(d["y1"]), x2=round(d["x2"]), y2=round(d["y2"]),
                   width_px=round(d["x2"] - d["x1"]), height_px=round(d["y2"] - d["y1"]),
                   centre_x_pct=round((d["x1"] + d["x2"]) / 2 / W * 100, 1), centre_y_pct=round((d["y1"] + d["y2"]) / 2 / H * 100, 1))
        row[config.SIZE_FIELD + "_min"] = round_m(r[0]) if r else ""
        row[config.SIZE_FIELD + "_max"] = round_m(r[1]) if r else ""
        extra = config.extra_fields(d, r)
        row.update(extra)
        if n_passes > 1:
            row["found_by"] = f"{d['found_by']} of {n_passes}"
        if to_lonlat:
            lon, lat = to_lonlat((d["x1"] + d["x2"]) / 2, (d["y1"] + d["y2"]) / 2)
            row["lon"], row["lat"] = round(lon, 7), round(lat, 7)
        out.append(row)
    return out
