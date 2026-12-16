"""The model: downloaded once from Hugging Face into a cache folder and checked against its SHA-256."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from . import config


def cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / config.NAME


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def path(quiet=False):
    p = cache_dir() / config.URL.rsplit("/", 1)[1]
    if p.exists() and p.stat().st_size == config.BYTES and _sha(p) == config.SHA256:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    if not quiet:
        print(f"Downloading the model (about {round(config.BYTES / 1e6)} MB, once) from {config.URL}", file=sys.stderr)
    req = urllib.request.Request(config.URL, headers={"User-Agent": config.NAME})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total, got, last = int(r.headers.get("content-length") or 0), 0, -1
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
            got += len(b)
            if not quiet and total and got * 20 // total != last:
                last = got * 20 // total
                print(f"\r  {got * 100 // total}%", end="", file=sys.stderr)
    if not quiet:
        print(file=sys.stderr)
    if _sha(tmp) != config.SHA256:
        tmp.unlink()
        raise SystemExit("The downloaded model doesn't match its checksum. Try again, or pass --model with your own copy.")
    tmp.replace(p)
    return p


def session(model_path=None, threads=0, quiet=False):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path or path(quiet)), so, providers=["CPUExecutionProvider"])
