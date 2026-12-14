"""Face detection + recognition engines.

Every engine turns an image into face embeddings and scores two faces with a
cosine similarity. A logistic curve centred on the model's published
verification threshold turns that similarity into an approximate probability
that both faces belong to the same person.
"""
from __future__ import annotations

import io
import math
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # hide harmless 'setPreferableTarget' warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import models

MAX_SIDE = 1600  # larger photos are downscaled before detection


# --------------------------------------------------------------------------- images
def load_image(path: str) -> np.ndarray:
    """Read any Pillow-supported image as BGR, honouring EXIF rotation (works with non-ASCII paths)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h
    det_score: float
    landmarks: np.ndarray  # 5x2: eye, eye, nose, mouth corner, mouth corner
    row: np.ndarray = field(repr=False)  # raw YuNet output row
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


class Detector:
    """OpenCV YuNet face detector (MIT licence)."""

    def __init__(self, score_threshold: float = 0.6):
        self.net = cv2.FaceDetectorYN.create(str(models.yunet()), "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        self.net.setInputSize((w, h))
        _, rows = self.net.detect(img)
        faces = []
        for r in rows if rows is not None else []:
            x, y, bw, bh = (int(round(v)) for v in r[:4])
            faces.append(Face((x, y, bw, bh), float(r[14]), r[4:14].reshape(5, 2).astype(np.float32), r))
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --------------------------------------------------------------------------- engines
class Engine:
    name = "base"
    threshold = 0.5  # cosine similarity where P(same) = 50 %
    slope = 20.0  # steepness of the similarity -> probability curve

    def __init__(self, detector: Detector | None = None):
        self.detector = detector or Detector()

    def embed(self, img: np.ndarray, face: Face) -> np.ndarray:
        raise NotImplementedError

    def faces(self, img: np.ndarray) -> list[Face]:
        faces = self.detector.detect(img)
        for f in faces:
            e = self.embed(img, f).astype(np.float32).ravel()
            f.embedding = e / (np.linalg.norm(e) + 1e-12)
        return faces

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def probability(self, sim: float) -> float:
        return sigmoid(self.slope * (sim - self.threshold))


class SFaceEngine(Engine):
    """OpenCV Zoo SFace (Apache-2.0). Light and fast; fine for commercial use."""

    name = "sface"
    threshold = 0.363  # OpenCV's recommended cosine threshold (LFW)
    slope = 20.0

    def __init__(self, detector=None):
        super().__init__(detector)
        self.rec = cv2.FaceRecognizerSF.create(str(models.sface()), "")

    def embed(self, img, face):
        return self.rec.feature(self.rec.alignCrop(img, face.row))


ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


class ArcFaceEngine(Engine):
    """InsightFace ArcFace R50 trained on WebFace600K. Much more accurate than SFace.

    Weights are released for NON-COMMERCIAL research use only (InsightFace licence).
    """

    name = "arcface"
    threshold = 0.28
    slope = 18.0

    def __init__(self, detector=None):
        super().__init__(detector)
        try:
            import onnxruntime as ort
        except ModuleNotFoundError:
            raise RuntimeError("The arcface engine needs onnxruntime: pip install onnxruntime "
                               "(not yet available for the newest Python versions: use Python 3.12 or 3.13, see README).") from None
        except ImportError as e:  # usually "DLL load failed" on Windows
            raise RuntimeError(f"onnxruntime is installed but failed to load ({e}). On Windows, install the Microsoft "
                               "Visual C++ Redistributable (x64), https://aka.ms/vs/17/release/vc_redist.x64.exe, "
                               "then restart the app. The sface engine works without it.") from None

        providers = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(models.arcface_r50()), providers=providers)
        self.input = self.sess.get_inputs()[0].name

    def embed(self, img, face):
        M, _ = cv2.estimateAffinePartial2D(face.landmarks, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        crop = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return self.sess.run(None, {self.input: blob})[0][0]


class RekognitionEngine:
    """Amazon Rekognition CompareFaces (online, paid; needs AWS credentials configured for boto3)."""

    name = "aws"

    def __init__(self, region: str | None = None):
        try:
            import boto3
        except ImportError:
            raise RuntimeError("The aws engine needs boto3: pip install boto3") from None

        self.client = boto3.client("rekognition", region_name=region)
        self._cache: dict[str, bytes] = {}

    def _bytes(self, path: str) -> bytes:
        if path not in self._cache:
            img = cv2.cvtColor(load_image(path), cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "JPEG", quality=92)  # keeps payload under the 5 MB limit
            self._cache[path] = buf.getvalue()
        return self._cache[path]

    def compare(self, source: str, target: str) -> tuple[float, int]:
        """Return (best similarity 0..1, number of faces found in target)."""
        r = self.client.compare_faces(SourceImage={"Bytes": self._bytes(source)},
                                      TargetImage={"Bytes": self._bytes(target)}, SimilarityThreshold=0)
        sims = [m["Similarity"] / 100 for m in r.get("FaceMatches", [])]
        n = len(r.get("FaceMatches", [])) + len(r.get("UnmatchedFaces", []))
        return (max(sims) if sims else 0.0), n

    @staticmethod
    def probability(sim: float) -> float:
        return sigmoid(25.0 * (sim - 0.80))  # 80 is AWS's default match threshold


LOCAL_ENGINES = {"sface": SFaceEngine, "arcface": ArcFaceEngine}
ALL_ENGINES = [*LOCAL_ENGINES, "aws"]
