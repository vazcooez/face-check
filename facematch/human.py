"""Estimate whether a *person* would take two faces for the same individual.

The model scenario: someone met the source person once, some days ago, over a
video call, and now sees the candidate photo. Three things drive the estimate:

1. Face at webcam quality: both faces are degraded the way a video call shows
   them (small, compressed, slightly blurred) and compared with the face model
   again. Fine detail that a model sees in a sharp photo is lost on a call,
   so this score is what a viewer could actually have seen.
2. Overall appearance: people who don't know someone well rely heavily on
   external cues such as hair colour, skin tone and the general face shape,
   not only on the inner features a face model weighs.
3. Memory: the longer ago and the less vivid the meeting, the less sharply the
   viewer can tell people apart and the less likely they are to recognise even
   the right person.

This is a heuristic based on findings about unfamiliar-face recognition, not a
model trained or validated on human judgements. Use it as a rough guide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .engines import Engine, Face, sigmoid

CONTEXTS = {
    # memory half-life-ish time constant in days, and the face size (pixels) the viewer saw
    "virtual": {"tau": 30.0, "face_px": 90, "jpeg": 40},
    "in-person": {"tau": 60.0, "face_px": None, "jpeg": None},
}


@dataclass
class HumanSettings:
    days: float = 21.0
    context: str = "virtual"

    @property
    def memory(self) -> float:
        """0..1 strength of the viewer's memory of the face."""
        return math.exp(-max(self.days, 0.0) / CONTEXTS[self.context]["tau"])

    def describe(self) -> str:
        how = "over a video call" if self.context == "virtual" else "in person"
        return f"met once {how}, {self.days:g} days ago"


@dataclass
class HumanScore:
    probability: float  # chance they'd say "that's the same person"
    face: float  # 0..1 face match at the quality the viewer saw
    skin: float | None
    hair: float | None
    shape: float | None

    def detail(self) -> str:
        parts = [f"face {self.face:.0%}"]
        for k in ("skin", "hair", "shape"):
            v = getattr(self, k)
            if v is not None:
                parts.append(f"{k} {v:.0%}")
        return " · ".join(parts)


# --------------------------------------------------------------------------- degradation
def video_call_view(img: np.ndarray, face: Face, settings: HumanSettings) -> np.ndarray:
    """The image as a video call would have shown it, same size as the input so face coordinates stay valid."""
    ctx = CONTEXTS[settings.context]
    if not ctx["face_px"]:
        return img
    h, w = img.shape[:2]
    s = min(1.0, ctx["face_px"] / max(face.box[2], 1))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    small = cv2.GaussianBlur(small, (0, 0), 0.6)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, ctx["jpeg"]])
    small = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else small
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- appearance cues
def _lab(img: np.ndarray, face: Face) -> np.ndarray:
    """CIE Lab of the area around the face, with gray-world white balance and exposure normalised
    on that area, so lighting and camera settings matter less than the person's actual colouring."""
    x, y, w, h = face.box
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - w), max(0, y - h), min(W, x + 2 * w), min(H, y + 2 * h)
    f = img[y0:y1, x0:x1].astype(np.float32) + 1.0
    f *= 110.0 / f.reshape(-1, 3).mean(axis=0)  # same average grey for every photo
    lab = np.zeros((H, W, 3), np.float32)
    lab[y0:y1, x0:x1] = cv2.cvtColor(np.clip(f / 255.0, 0, 1), cv2.COLOR_BGR2Lab)
    return lab


def _region_colour(lab: np.ndarray, x0, y0, x1, y1, min_px: int = 30) -> np.ndarray | None:
    h, w = lab.shape[:2]
    x0, x1 = int(max(0, x0)), int(min(w, x1))
    y0, y1 = int(max(0, y0)), int(min(h, y1))
    if (x1 - x0) * (y1 - y0) < min_px:
        return None
    return np.median(lab[y0:y1, x0:x1].reshape(-1, 3), axis=0)


@dataclass
class Appearance:
    skin: np.ndarray | None
    hair: np.ndarray | None
    eye_mouth: float  # inter-eye distance / eye-to-mouth distance
    mouth_eye: float  # mouth width / inter-eye distance


def appearance(img: np.ndarray, face: Face) -> Appearance:
    lab = _lab(img, face)
    (e1, e2, nose, m1, m2) = face.landmarks
    x, y, w, h = face.box
    eye_y, mouth_y = (e1[1] + e2[1]) / 2, (m1[1] + m2[1]) / 2
    # cheeks and nose between the eyes and the nose tip
    skin = _region_colour(lab, min(e1[0], e2[0]), eye_y + 0.2 * (mouth_y - eye_y), max(e1[0], e2[0]), nose[1])
    # a band just above the face box (hairline / top of the head)
    hair = _region_colour(lab, x + 0.2 * w, y - 0.22 * h, x + 0.8 * w, y + 0.02 * h)
    eye_d = float(np.linalg.norm(e1 - e2)) + 1e-6
    em = float(np.linalg.norm((e1 + e2) / 2 - (m1 + m2) / 2)) + 1e-6
    return Appearance(skin, hair, eye_d / em, float(np.linalg.norm(m1 - m2)) / eye_d)


def _colour_sim(a, b, scale: float) -> float | None:
    if a is None or b is None:
        return None
    d = (a - b) * np.array([0.5, 1.0, 1.0])  # lightness counts half: it varies most with lighting
    return math.exp(-float(np.linalg.norm(d)) / scale)


def compare_appearance(a: Appearance, b: Appearance) -> tuple[float | None, float | None, float]:
    skin = _colour_sim(a.skin, b.skin, 14.0)
    hair = _colour_sim(a.hair, b.hair, 22.0)
    shape = math.exp(-(abs(a.eye_mouth - b.eye_mouth) / 0.30 + abs(a.mouth_eye - b.mouth_eye) / 0.25) / 2)
    return skin, hair, shape


# --------------------------------------------------------------------------- combined
def face_at_call_quality(engine: Engine, src_img, src_face: Face, img, face: Face, settings: HumanSettings) -> float:
    """0..1 face-match score computed on the video-call versions of both faces."""
    a = engine.embed(video_call_view(src_img, src_face, settings), src_face).ravel()
    b = engine.embed(video_call_view(img, face, settings), face).ravel()
    sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    # softer curve than the engine's own: a casual viewer sees "resemblance", not identity
    return sigmoid(engine.slope * 0.5 * (sim - engine.threshold))


def human_score(face_score: float, skin, hair, shape, settings: HumanSettings) -> HumanScore:
    cues = [(skin, 0.40), (hair, 0.35), (shape, 0.25)]
    known = [(v, wt) for v, wt in cues if v is not None]
    look = sum(v * wt for v, wt in known) / sum(wt for _, wt in known) if known else face_score
    evidence = 0.6 * face_score + 0.4 * look
    m = settings.memory
    k = 4.0 + 8.0 * m  # sharper discrimination with a stronger memory
    ceiling = 0.55 + 0.40 * m  # even the right person is often not recognised after a single meeting
    p = ceiling * sigmoid(k * (evidence - 0.5))
    return HumanScore(p, face_score, skin, hair, shape)
