"""Compare a source photo against every image in a folder."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .engines import LOCAL_ENGINES, Detector, RekognitionEngine, load_image
from .human import HumanScore, HumanSettings, appearance, compare_appearance, face_at_call_quality, human_score

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def verdict(p: float) -> str:
    if p >= 0.90:
        return "Very likely same person"
    if p >= 0.65:
        return "Likely same person"
    if p >= 0.35:
        return "Uncertain"
    if p >= 0.10:
        return "Likely different person"
    return "Different person"


@dataclass
class EngineScore:
    similarity: float | None = None  # cosine (local) or AWS similarity, 0..1
    probability: float | None = None
    error: str | None = None


@dataclass
class Result:
    path: str
    faces_found: int = 0
    box: tuple[int, int, int, int] | None = None  # best-matching face in this image
    scores: dict[str, EngineScore] = field(default_factory=dict)
    human: HumanScore | None = None  # would a person who met the source take this for them?
    error: str | None = None

    @property
    def probability(self) -> float:
        ps = [s.probability for s in self.scores.values() if s.probability is not None]
        return float(np.mean(ps)) if ps else 0.0

    @property
    def similarity(self) -> float:
        ss = [s.similarity for s in self.scores.values() if s.similarity is not None]
        return float(np.mean(ss)) if ss else 0.0

    @property
    def verdict(self) -> str:
        if self.error:
            return "Error"
        if not self.faces_found:
            return "No face found"
        return verdict(self.probability)


def list_images(folder: str, recursive: bool = True) -> list[str]:
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(str(p) for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


class Matcher:
    def __init__(self, engines: Iterable[str] = ("sface",), aws_region: str | None = None,
                 human: HumanSettings | None = None):
        self.human = human or HumanSettings()
        engines = list(dict.fromkeys(engines))
        unknown = [e for e in engines if e not in LOCAL_ENGINES and e != "aws"]
        if unknown or not engines:
            raise ValueError(f"Unknown engine(s): {unknown}. Choose from sface, arcface, aws.")
        det = Detector() if any(e in LOCAL_ENGINES for e in engines) else None
        self.local = {e: LOCAL_ENGINES[e](det) for e in engines if e in LOCAL_ENGINES}
        self.aws = RekognitionEngine(aws_region) if "aws" in engines else None
        self.engine_names = engines

    def source_faces(self, source: str):
        img = load_image(source)
        return img, {name: eng.faces(img) for name, eng in self.local.items()}

    def run(self, source: str, targets: list[str], source_face: int = 0,
            progress: Callable[[int, int, str], None] | None = None) -> tuple[list[Result], dict]:
        """Score each target. Returns (results sorted best-first, info about the source)."""
        src_img, src_faces = self.source_faces(source)
        info = {"source": source, "faces_in_source": 0, "box": None, "warning": None,
                "human": self.human.describe() if self.local else None}
        ref, src_face, src_look = {}, {}, None
        if self.local:
            faces = next(iter(src_faces.values()))
            info["faces_in_source"] = len(faces)
            if not faces:
                raise ValueError(f"No face detected in source image {source!r}.")
            if source_face >= len(faces):
                raise ValueError(f"Source has {len(faces)} face(s); --source-face {source_face} is out of range.")
            info["box"] = faces[source_face].box
            if len(faces) > 1:
                info["warning"] = (f"Source image contains {len(faces)} faces; using face #{source_face} "
                                   "(faces are numbered largest first).")
            ref = {name: fs[source_face].embedding for name, fs in src_faces.items()}
            src_face = {name: fs[source_face] for name, fs in src_faces.items()}
            src_look = appearance(src_img, faces[source_face])

        src_abs = os.path.abspath(source)
        targets = [t for t in targets if os.path.abspath(t) != src_abs]
        results = []
        for i, path in enumerate(targets):
            if progress:
                progress(i, len(targets), path)
            res = Result(path)
            try:
                if self.local:
                    img = load_image(path)
                    call_scores, best = [], None
                    for name, eng in self.local.items():
                        faces = eng.faces(img)
                        res.faces_found = len(faces)
                        if not faces:
                            continue
                        sims = [eng.similarity(ref[name], f.embedding) for f in faces]
                        k = int(np.argmax(sims))
                        res.scores[name] = EngineScore(sims[k], eng.probability(sims[k]))
                        best = best or faces[k]
                        call_scores.append(face_at_call_quality(eng, src_img, src_face[name], img, faces[k], self.human))
                    if best is not None:
                        res.box = best.box
                        skin, hair, shape = compare_appearance(src_look, appearance(img, best))
                        res.human = human_score(float(np.mean(call_scores)), skin, hair, shape, self.human)
                if self.aws:
                    try:
                        sim, n = self.aws.compare(source, path)
                        res.faces_found = res.faces_found or n
                        if n:
                            res.scores["aws"] = EngineScore(sim, self.aws.probability(sim))
                    except Exception as e:  # e.g. no face / throttling / bad credentials
                        res.scores["aws"] = EngineScore(error=str(e))
            except Exception as e:
                res.error = str(e)
            results.append(res)
        if progress:
            progress(len(targets), len(targets), "")
        results.sort(key=lambda r: (r.probability, r.similarity), reverse=True)
        return results, info
