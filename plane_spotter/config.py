"""plane-spotter's own settings for the command line: the model, its labels and how the page tiles images. The rest
of the package is shared with ship-spotter's command line."""
NAME = "plane-spotter"
URL = "https://huggingface.co/Ghongha007/plane-spotter-rtdetr/resolve/main/aircraft_detector_int8.onnx"
SHA256 = "9abbc609cb7390cc4c0fd9ed3cfea1a3924d7546ebfe0d05606772893de8c51f"
BYTES = 148976332
LICENCE = "CC BY-SA 4.0; trained on RarePlanes (CC BY-SA 4.0)"
SIZE = 640                    # the model's input: tiles are stretched to 640 x 640 (as in training)
TILE = 512                    # RarePlanes was cut into 512 px tiles at about 0.35 m per pixel
TRAIN_MPP = 0.35
MERGE_CONTAINED = 0.7         # a small box mostly inside a bigger one is the same aircraft, as on the page
SIZE_FIELD = "size_m"
MATCH_M = 10                  # --compare: the same aircraft if within 10 m (or half its size)
NOTE = ("AI model leads, not identifications. Types are broad roles, not aircraft models. Confirm every aircraft from "
        "its shape, size and other sources. Sizes are rough: the larger of length and wingspan, from the box and the "
        "resolution.")
PNG_FOOTER = "Boxes: plane-spotter by OSINT JOURNO. AI model leads, not identifications. Numbers match the results list."
DESCRIPTION = ("Find aircraft in high-resolution satellite or aerial images and suggest a broad role to check: civil by "
               "size, military transport, or combat aircraft. Roles, never aircraft models: a lead to check.")
EPILOG = ("Examples:\n"
          "  plane-spotter airfield.jpg --mpp 0.3                  the resolution matters: give it\n"
          "  plane-spotter --batch folder/ --mpp 0.3               every image in a folder, with summary.csv\n"
          "  plane-spotter day1.tif day2.tif --compare             which aircraft arrived, left or stayed\n"
          "  plane-spotter airfield.jpg --views 4 --min-found 2    extra passes; keep aircraft found at least twice\n"
          "  plane-spotter https://.../visual.tif --bbox=-110.87,32.15,-110.85,32.17\n"
          "Model: CC BY-SA 4.0. Images stay on this computer.")
MPP_HELP = ("metres per pixel (read from GeoTIFFs automatically). Recommended: tiles are sized so aircraft reach the model "
            "at the size it learned (about 0.35 m per pixel)")

LABELS = [
    dict(n="Small civil aircraft", span=(0, 15)), dict(n="Medium civil aircraft", span=(15, 36)),
    dict(n="Large civil aircraft", span=(36, 90)), dict(n="Military transport, utility or AWACS", mil=True),
    dict(n="Military combat or training aircraft", mil=True),
]


def name(c):
    return LABELS[c]["n"]


def colour(c):
    return (0xF4, 0x72, 0xB6) if LABELS[c].get("mil") else (0xFB, 0xBF, 0x24)


def tile_for(mpp):
    """Tiles that cover the same ground as training tiles (512 px at about 0.35 m), as the page does."""
    if not mpp or mpp <= 0:
        return TILE
    return max(160, min(1600, round(TILE * TRAIN_MPP / mpp)))


def tiles(W, H, size=TILE):
    """Tiles of side size covering a W x H image, as the page does; the last tile is pinned to the edge and replaces
    the one before if it would nearly repeat it."""
    if W <= size * 1.2 and H <= size * 1.2:
        return [dict(x=0, y=0, w=W, h=H)]
    step = size - round(size / 4)
    def axis(N):
        out, p = [], 0
        while True:
            if p + size >= N:
                e = max(0, N - size)
                if len(out) > 1 and e - out[-1] < step / 4:
                    out[-1] = e
                else:
                    out.append(e)
                return out
            out.append(p)
            p += step
    return [dict(x=x, y=y, w=min(size, W), h=min(size, H)) for y in axis(H) for x in axis(W)]


def keep(d, args):
    return True


def extra_fields(d, r):
    span = LABELS[d["top"][0][0]].get("span")
    if not r or not span:
        fit = ""
    elif r[1] < span[0] * 0.75:
        fit = "smaller than this type usually is: check"
    elif r[0] > span[1] * 1.35:
        fit = "larger than this type usually is: check"
    else:
        fit = "fits"
    return dict(size_check=fit)


def add_options(ap):
    pass


def summary(res):
    top = ", ".join(f"{n} {t.lower()}" for t, n in res["by_type"].items())
    return (f"{res['found']} possible aircraft" + (f" ({top})" if top else "") + f"; {res['seconds']} s"
            + ("" if res["resolution_m_per_px"] else "; no resolution given, so tiles are 512 px: give --mpp for better results"))

EXAMPLE_MPP, EXAMPLE_MIN = 0.3, 6       # tests: the page finds 7 aircraft (one borderline) in the Davis-Monthan example at 0.3 m
