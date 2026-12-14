"""CSV and HTML reports."""
from __future__ import annotations

import base64
import csv
import html
import os

import cv2

from .core import Result
from .engines import load_image


def write_csv(results: list[Result], engines: list[str], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "file", "probability_same_person", "verdict", "faces_found",
                    "human_recognition", "human_face_call_quality", "human_skin", "human_hair", "human_shape",
                    *[f"{e}_similarity" for e in engines], *[f"{e}_probability" for e in engines], "error"])
        for i, r in enumerate(results, 1):
            sims = [_fmt(r.scores.get(e) and r.scores[e].similarity) for e in engines]
            probs = [_fmt(r.scores.get(e) and r.scores[e].probability) for e in engines]
            errs = "; ".join(filter(None, [r.error, *[(s.error and f"{e}: {s.error}") for e, s in r.scores.items()]]))
            hu = r.human
            hum = [_fmt(hu and hu.probability), _fmt(hu and hu.face), _fmt(hu and hu.skin), _fmt(hu and hu.hair),
                   _fmt(hu and hu.shape)]
            w.writerow([i, r.path, f"{r.probability:.4f}", r.verdict, r.faces_found, *hum, *sims, *probs, errs])


def _fmt(v):
    return "" if v is None or v is False else f"{v:.4f}"


def thumbnail_array(path: str, box=None, size: int = 220):
    """Face-centred crop (or whole image) as a BGR array with the matched face boxed; None if unreadable."""
    try:
        img = load_image(path)
    except Exception:
        return None
    x0 = y0 = 0
    if box:
        x, y, w, h = box
        cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.8
        x0, y0 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
        x1, y1 = int(min(cx + s / 2, img.shape[1])), int(min(cy + s / 2, img.shape[0]))
        img = img[y0:y1, x0:x1]
    sc = size / max(img.shape[:2])
    img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    if box:
        p0 = (int((x - x0) * sc), int((y - y0) * sc))
        cv2.rectangle(img, p0, (p0[0] + int(w * sc), p0[1] + int(h * sc)), (80, 200, 80), 2)
    return img


def thumbnail(path: str, box=None, size: int = 220) -> str:
    """Thumbnail as a base64 JPEG data URI for the HTML report."""
    img = thumbnail_array(path, box, size)
    if img is None:
        return ""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def _colour(p: float) -> str:
    return "#1a7f37" if p >= 0.65 else "#9a6700" if p >= 0.35 else "#cf222e"


def _human_html(r: Result) -> str:
    if not r.human:
        return ""
    h = r.human
    return (f'<div class="h">👤 Person who met them: <b style="color:{_colour(h.probability)}">{h.probability:.0%}</b>'
            f'<br>{html.escape(h.detail())}</div>')


def write_html(results: list[Result], info: dict, engines: list[str], path: str) -> None:
    rows = []
    for i, r in enumerate(results, 1):
        p = r.probability
        detail = "".join(
            f"<div>{e}: sim {s.similarity:.3f} · p {s.probability:.0%}</div>" if s.similarity is not None
            else f"<div>{e}: {html.escape(s.error or '')}</div>"
            for e, s in r.scores.items())
        rows.append(f"""<div class="card"><img src="{thumbnail(r.path, r.box)}">
<div class="rank">#{i}</div><div class="p" style="color:{_colour(p)}">{p:.0%}</div>
<div class="v">{html.escape(r.verdict)}</div><div class="bar"><span style="width:{p*100:.0f}%;background:{_colour(p)}"></span></div>
{_human_html(r)}
<div class="d">{detail}<div>faces in image: {r.faces_found}</div>{html.escape(r.error or '')}</div>
<div class="f" title="{html.escape(r.path)}">{html.escape(os.path.basename(r.path))}</div></div>""")
    human_line = (f"<br><b>Human score:</b> would someone who {html.escape(info['human'])} "
                  "say it's the same person?") if info.get("human") else ""
    warn = f'<p class="warn">{html.escape(info["warning"])}</p>' if info.get("warning") else ""
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Face match report</title><style>
body{{font:14px system-ui,sans-serif;margin:24px;background:#f6f8fa;color:#1f2328}}
.src{{display:flex;gap:16px;align-items:center;margin-bottom:20px}} .src img{{border-radius:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}}
.card{{background:#fff;border:1px solid #d0d7de;border-radius:10px;padding:10px;position:relative}}
.card img{{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;background:#eee}}
.rank{{position:absolute;top:14px;left:14px;background:#000a;color:#fff;padding:2px 7px;border-radius:6px}}
.p{{font-size:26px;font-weight:700;margin-top:6px}} .v{{font-weight:600}}
.bar{{height:6px;background:#eaeef2;border-radius:3px;margin:6px 0}} .bar span{{display:block;height:100%;border-radius:3px}}
.d{{color:#59636e;font-size:12px}} .f{{font-size:12px;margin-top:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.h{{background:#f0f4ff;border-radius:6px;padding:6px;margin:6px 0;font-size:12px}} .h b{{font-size:16px}}
.warn{{background:#fff8c5;padding:8px;border-radius:6px}} .note{{color:#59636e;font-size:12px;max-width:900px}}
</style></head><body><h1>Face match report</h1>
<div class="src"><img src="{thumbnail(info['source'], info.get('box'), 160)}" width="160"><div>
<b>Source:</b> {html.escape(info['source'])}<br><b>Engines:</b> {', '.join(engines)}<br>
<b>Images compared:</b> {len(results)}{human_line}</div></div>{warn}
<p class="note">Probability is an approximate estimate derived from each model's similarity score
(a logistic curve centred on the model's published match threshold), averaged across engines.
It is not a forensic identification.
The 👤 human score is a separate rough estimate of whether a person who met the source as described would say
"that's them": it compares the faces at video-call quality and adds the cues casual acquaintances rely on
(skin tone, hair, face shape), scaled by how faded their memory is. It is a heuristic, not validated on human judgements. Treat results as leads to be confirmed by a person.</p>
<div class="grid">{''.join(rows)}</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
