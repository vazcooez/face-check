"""Command line: python -m facematch SOURCE FOLDER [options]"""
from __future__ import annotations

import argparse
import os
import sys
import time

from .core import Matcher, list_images
from .human import CONTEXTS, HumanSettings
from .report import write_csv, write_html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="facematch",
        description="Score every photo in FOLDER for how likely it shows the same person as SOURCE.")
    ap.add_argument("source", help="photo of the person to look for")
    ap.add_argument("folder", help="folder of photos to search (searched recursively)")
    ap.add_argument("-e", "--engine", nargs="+", default=["sface"], choices=["sface", "arcface", "aws"],
                    help="one or more engines; several are averaged (default: sface)")
    ap.add_argument("-o", "--out", default="facematch_results", help="output folder for report.html and results.csv")
    ap.add_argument("--top", type=int, default=20, help="rows to print (default 20; 0 = all)")
    ap.add_argument("--source-face", type=int, default=0, help="which face to use if the source has several (0 = largest)")
    ap.add_argument("--no-recursive", action="store_true", help="only look at the top level of FOLDER")
    ap.add_argument("--met-days", type=float, default=21,
                    help="human score: days since the viewer met the source person (default 21)")
    ap.add_argument("--met-via", choices=list(CONTEXTS), default="virtual",
                    help="human score: how they met (default virtual)")
    ap.add_argument("--aws-region", default=None, help="AWS region for the aws engine")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.source):
        ap.error(f"source image not found: {a.source}")
    if not os.path.isdir(a.folder):
        ap.error(f"folder not found: {a.folder}")
    targets = list_images(a.folder, not a.no_recursive)
    if not targets:
        ap.error(f"no images found in {a.folder}")

    try:
        matcher = Matcher(a.engine, a.aws_region, HumanSettings(a.met_days, a.met_via))
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    t0 = time.time()

    def progress(i, n, path):
        print(f"\r[{i}/{n}] {os.path.basename(path)[:50]:<50}", end="", file=sys.stderr, flush=True)

    try:
        results, info = matcher.run(a.source, targets, a.source_face, progress)
    except ValueError as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 2
    print(f"\rCompared {len(results)} images in {time.time() - t0:.1f}s{' ' * 40}", file=sys.stderr)
    if info.get("warning"):
        print("warning:", info["warning"], file=sys.stderr)

    os.makedirs(a.out, exist_ok=True)
    csv_path, html_path = os.path.join(a.out, "results.csv"), os.path.join(a.out, "report.html")
    write_csv(results, matcher.engine_names, csv_path)
    write_html(results, info, matcher.engine_names, html_path)

    shown = results if a.top == 0 else results[: a.top]
    if info.get("human"):
        print(f"Human score: would someone who {info['human']} say it's the same person?", file=sys.stderr)
    print(f"\n{'#':>3}  {'P(same)':>7}  {'human':>6}  {'similarity':>10}  {'verdict':<24}  file")
    for i, r in enumerate(shown, 1):
        hum = f"{r.human.probability:>6.0%}" if r.human else f"{'-':>6}"
        print(f"{i:>3}  {r.probability:>7.1%}  {hum}  {r.similarity:>10.3f}  {r.verdict:<24}  {r.path}")
    print(f"\nReport: {os.path.abspath(html_path)}\nCSV:    {os.path.abspath(csv_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
