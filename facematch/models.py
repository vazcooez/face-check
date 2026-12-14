"""Download and cache open-weight model files."""
from __future__ import annotations

import os
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CACHE_DIR = Path(os.environ.get("FACEMATCH_MODELS", Path.home() / ".cache" / "facematch"))

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
YUNET_URL = f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def _ssl_context():
    """Trust the operating system's certificate store (as pip does), so downloads work behind
    antivirus / company proxies that inspect HTTPS. Falls back to certifi, then Python's default."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[facematch] downloading {url}", file=sys.stderr)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(fd)
    try:
        try:
            r = urllib.request.urlopen(url, context=_ssl_context())
        except OSError as e:
            raise RuntimeError(
                f"Could not download {url} ({e}).\nDownload it with your browser instead and save it as:\n  {dest}\n"
                "then try again.") from None
        with r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total:6.1%} of {total / 1e6:.1f} MB", end="", file=sys.stderr)
        print(file=sys.stderr)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _check_onnx(path: Path) -> Path:
    # A failed Git-LFS fetch returns a tiny text/JSON file instead of the model.
    if path.stat().st_size < 50_000:
        path.unlink()
        raise RuntimeError(f"Downloaded file {path.name} is not a valid model; please retry.")
    return path


def yunet() -> Path:
    p = CACHE_DIR / "face_detection_yunet_2023mar.onnx"
    if not p.exists():
        _download(YUNET_URL, p)
    return _check_onnx(p)


def sface() -> Path:
    p = CACHE_DIR / "face_recognition_sface_2021dec.onnx"
    if not p.exists():
        _download(SFACE_URL, p)
    return _check_onnx(p)


def arcface_r50() -> Path:
    """ArcFace ResNet-50 (WebFace600K) from InsightFace's buffalo_l pack (~290 MB zip, one-off)."""
    p = CACHE_DIR / "w600k_r50.onnx"
    if p.exists():
        return p
    zpath = CACHE_DIR / "buffalo_l.zip"
    if not zpath.exists():
        _download(BUFFALO_L_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith("w600k_r50.onnx"))
        with z.open(name) as src, open(p, "wb") as dst:
            shutil.copyfileobj(src, dst)
    zpath.unlink()
    return _check_onnx(p)
