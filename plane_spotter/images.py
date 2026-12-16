"""Reading one image: ordinary images (JPEG, PNG, ...) with Pillow, and georeferenced GeoTIFFs (files or https://
links, such as Maxar's open data) with rasterio, which gives the resolution, an area to read (--bbox), and map
coordinates for every pixel.
"""
import math
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # satellite scenes are big on purpose


class Img:
    """a: uint8 H x W x 3. mpp: metres per pixel (0 if unknown). to_lonlat(x, y) -> (lon, lat) or None."""

    def __init__(self, a, mpp=0, to_lonlat=None, note=""):
        self.a, self.mpp, self.to_lonlat, self.note = a, mpp, to_lonlat, note
        self.H, self.W = a.shape[:2]


def is_raster(p):
    return str(p).lower().split("?")[0].endswith((".tif", ".tiff"))


def load(path, mpp=None, bbox=None):
    if is_raster(path):
        try:
            import rasterio  # noqa: F401
        except ImportError:
            rasterio = None
        if rasterio:
            g = _load_geo(path, mpp, bbox)
            if g:
                return g
    if bbox:
        raise SystemExit("--bbox needs a georeferenced GeoTIFF (and rasterio: pip install the [geo] extra).")
    return Img(np.asarray(Image.open(path).convert("RGB")), mpp or 0)


def _load_geo(path, mpp, bbox):
    import rasterio
    from rasterio.warp import transform as warp_xy, transform_bounds
    from rasterio.windows import from_bounds

    for k, v in dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="8", GDAL_HTTP_RETRY_DELAY="3",
                     GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES").items():
        os.environ.setdefault(k, v)
    with rasterio.open(path) as R:
        if not R.crs:
            return None
        crs = R.crs
        x0, y0, x1, y1 = R.bounds
        if bbox:
            cb = transform_bounds("EPSG:4326", crs, *bbox)
            x0, y0, x1, y1 = max(x0, cb[0]), max(y0, cb[1]), min(x1, cb[2]), min(y1, cb[3])
            if x1 <= x0 or y1 <= y0:
                raise SystemExit(f"The --bbox doesn't overlap {path}.")
        rx, ry = abs(R.res[0]), abs(R.res[1])
        if crs.is_geographic:
            native = rx * 111320 * math.cos(math.radians((y0 + y1) / 2))
        else:
            native = rx
        W, H = round((x1 - x0) / rx), round((y1 - y0) / ry)
        a = R.read([1, 2, 3], window=from_bounds(x0, y0, x1, y1, R.transform), out_shape=(3, H, W))
    a = a.transpose(1, 2, 0)
    if a.dtype != np.uint8:
        hi = np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1
        a = np.clip(a.astype(np.float32) / hi * 255, 0, 255).astype(np.uint8)

    def to_lonlat(x, y):
        lon, lat = warp_xy(crs, "EPSG:4326", [x0 + x * rx], [y1 - y * ry])
        return lon[0], lat[0]

    return Img(np.ascontiguousarray(a), mpp or native, to_lonlat,
               f"Georeferenced: {W} x {H} px at {native:.2f} m per pixel.")
