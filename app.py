"""Web UI:  python app.py   then open http://127.0.0.1:7860

Pick a source photo, then either type the path of a folder on this computer
or drag in a set of photos. Everything runs locally unless you pick the aws engine.
"""
from __future__ import annotations

import argparse
import os
import tempfile

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry; keep everything local

import gradio as gr

from facematch.core import Matcher, list_images
from facematch.human import CONTEXTS, HumanSettings
from facematch.report import thumbnail_array, write_csv, write_html

_matchers: dict[tuple, Matcher] = {}


def get_matcher(engines):
    key = tuple(engines)
    if key not in _matchers:
        try:
            _matchers[key] = Matcher(engines)
        except RuntimeError as e:
            raise gr.Error(str(e))
    return _matchers[key]


def run(source, folder, uploads, engines, recursive, met_days, met_via, progress=gr.Progress()):
    if not source:
        raise gr.Error("Choose a source photo first.")
    if not engines:
        raise gr.Error("Choose at least one engine.")
    targets = []
    if folder and folder.strip():
        folder = os.path.expanduser(folder.strip().strip('"'))
        if not os.path.isdir(folder):
            raise gr.Error(f"Folder not found: {folder}")
        targets += list_images(folder, recursive)
    targets += [f if isinstance(f, str) else f.name for f in (uploads or [])]
    if not targets:
        raise gr.Error("Give a folder path or upload some photos to compare against.")

    progress(0, desc="Loading models (first run downloads them)…")
    m = get_matcher(engines)
    m.human = HumanSettings(float(met_days or 0), met_via)
    try:
        results, info = m.run(source, targets, progress=lambda i, n, p: progress((i, n), desc="Comparing"))
    except ValueError as e:
        raise gr.Error(str(e))

    out = tempfile.mkdtemp(prefix="facematch_")
    csv_path, html_path = os.path.join(out, "results.csv"), os.path.join(out, "report.html")
    write_csv(results, m.engine_names, csv_path)
    write_html(results, info, m.engine_names, html_path)

    gallery = []
    for r in results:
        img = thumbnail_array(r.path, r.box, 300)
        if img is not None:
            gallery.append((img[:, :, ::-1], f"{r.probability:.0%} · {r.verdict}" + (f" · 👤 {r.human.probability:.0%}" if r.human else "")
                            + f" · {os.path.basename(r.path)}"))

    table = [[i, os.path.basename(r.path), round(r.probability * 100, 1), r.verdict,
              round(r.human.probability * 100, 1) if r.human else None, r.human.detail() if r.human else "", round(r.similarity, 3),
              r.faces_found, *[(round(r.scores[e].similarity, 3) if e in r.scores and r.scores[e].similarity is not None
                                else None) for e in m.engine_names], r.path]
             for i, r in enumerate(results, 1)]
    headers = ["#", "file", "P(same) %", "verdict", "👤 human %", "human cues", "similarity", "faces", *[f"{e} sim" for e in m.engine_names], "path"]
    note = f"Compared **{len(results)}** images."
    if info.get("human"):
        note += f"  \n👤 = chance that someone who {info['human']} would say it's the same person (rough estimate)."
    if info.get("warning"):
        note += f"  \n⚠️ {info['warning']}"
    return note, gallery, gr.update(value=table, headers=headers), [csv_path, html_path]


def build():
    with gr.Blocks(title="Face Match") as demo:
        gr.Markdown("# Face Match\nFind which photos in a folder show the same person as your source photo. "
                    "Scores are estimates — always confirm matches by eye.")
        with gr.Row():
            with gr.Column(scale=1):
                source = gr.Image(type="filepath", label="Source photo", height=280)
                folder = gr.Textbox(label="Folder path on this computer", placeholder=r"e.g. C:\Photos\event or ~/Pictures/event")
                uploads = gr.File(file_count="multiple", file_types=["image"], label="…or upload photos")
                engines = gr.CheckboxGroup(["sface", "arcface", "aws"], value=["sface"], label="Engines",
                                           info="sface: fast, commercial-OK · arcface: most accurate, non-commercial licence · aws: online, paid")
                recursive = gr.Checkbox(True, label="Include sub-folders")
                with gr.Accordion("👤 Human recognition score", open=True):
                    gr.Markdown("Would someone who met the source person once say a photo shows them?")
                    with gr.Row():
                        met_days = gr.Number(21, label="Days since they met", minimum=0, precision=0)
                        met_via = gr.Radio(list(CONTEXTS), value="virtual", label="Met")
                go = gr.Button("Compare", variant="primary")
            with gr.Column(scale=2):
                note = gr.Markdown()
                gallery = gr.Gallery(label="Ranked matches (best first)", columns=4, height=520, object_fit="cover")
        table = gr.Dataframe(label="Scores", wrap=True)
        files = gr.File(label="Download CSV / HTML report", file_count="multiple")
        go.click(run, [source, folder, uploads, engines, recursive, met_days, met_via], [note, gallery, table, files])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().queue().launch(server_name=a.host, server_port=a.port, inbrowser=True)
