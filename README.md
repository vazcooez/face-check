# Face Match

Give it **one source photo** and **a folder of photos**. It finds the faces in every
photo and ranks them by how likely they are to be the same person as the source,
with a similarity score and an estimated probability for each.

Runs fully on your own machine with open-weight models. Amazon Rekognition can be
added as an optional online engine.

## Install

Use **Python 3.12 or 3.13**. Brand-new Python releases (such as 3.15) often have
no ready-made packages yet for `onnxruntime` and some web-UI dependencies, so
`pip install` fails with "No matching distribution found".

Windows (the `py` launcher picks the version; install 3.12 from python.org if `py -3.12` is not found):

```bat
git clone https://github.com/vazcooez/face-check
cd face-check
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-extra.txt
```

macOS / Linux:

```bash
git clone https://github.com/vazcooez/face-check
cd face-check
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extra.txt
```

`requirements.txt` is all you need for the `sface` engine and the web app.
`requirements-extra.txt` adds the optional `arcface` (onnxruntime) and `aws`
(boto3) engines. On Windows, `arcface` also needs the
[Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe);
without it you get "DLL load failed". Skip `requirements-extra.txt`, or install just one line of it, if you don't need them.

Models download on first use to `~/.cache/facematch` (change it with the
`FACEMATCH_MODELS` environment variable). After that, no internet is needed for
the local engines.

## Use: web app

```bash
python app.py
```

Your browser opens at http://127.0.0.1:7860. Choose the source photo, type the
folder path (or drag photos in), tick the engines, then click **Compare**. You
get a ranked gallery, a score table, and a CSV and HTML report to download.

## Use: command line

```bash
python -m facematch path/to/source.jpg path/to/folder -e sface arcface -o results
```

This prints a ranked table and writes `results/report.html` (thumbnails with the
matched face boxed) and `results/results.csv`.

| option | meaning |
|---|---|
| `-e sface arcface aws` | engines to use; several are averaged (default `sface`) |
| `-o DIR` | output folder (default `facematch_results`) |
| `--top N` | rows to print (0 = all) |
| `--source-face N` | which face to use if the source photo has several (0 = largest) |
| `--no-recursive` | skip sub-folders |
| `--met-days N` | human score: days since the viewer met the source person (default 21) |
| `--met-via virtual\|in-person` | human score: how they met (default `virtual`) |
| `--aws-region` | region for the `aws` engine |

## Engines

| engine | runs | accuracy | licence / cost |
|---|---|---|---|
| `sface` | locally (OpenCV) | good, very fast on CPU | Apache-2.0: fine for commercial use |
| `arcface` | locally (ONNX Runtime; uses a GPU if `onnxruntime-gpu` is installed) | best of the local ones (ArcFace R50, WebFace600K) | InsightFace weights: **non-commercial research use only** |
| `aws` | Amazon Rekognition CompareFaces | very good | paid per image; photos are sent to AWS. Needs AWS credentials (`aws configure`) |

Faces are found with OpenCV's YuNet detector (MIT licence). For `aws`,
Rekognition does its own detection.

## How the scores work

* **similarity**: cosine similarity between face embeddings (−1 to 1; for `aws`,
  Rekognition's similarity divided by 100). Higher means more alike.
* **P(same)**: the similarity mapped through a logistic curve centred on the
  model's published match threshold (sface 0.363, arcface 0.28, aws 80 %). With
  several engines, their probabilities are averaged.
* **verdict**: ≥90 % very likely same · ≥65 % likely same · 35–65 % uncertain ·
  ≥10 % likely different · below that, different.
* If a photo has several faces, the best-matching face is the one scored and boxed.
  If the source has several faces, the largest one is used and a warning is shown.

### 👤 Human recognition score

A second, separate score: **would someone who met the source person once, N days
ago over a video call (or in person), say "that's them" on seeing this photo?**
Set the days and how they met in the web app, or with `--met-days` / `--met-via`.
It combines:

* **face at call quality**: both faces are shrunk to the size a face has on a
  video call (about 90 px wide), compressed and slightly blurred, then compared
  again with the face model(s). Detail a model sees in a sharp photo but a
  viewer never saw on the call no longer counts.
* **appearance cues** people rely on for faces they don't know well: skin tone,
  hair colour (just above the face), and face proportions (eye spacing vs.
  eye-to-mouth distance, mouth width). Colours are white-balanced and
  exposure-normalised first.
* **memory**: memory strength falls with time (about e^(−days/30) for a video
  call, e^(−days/60) in person). Weaker memory means the viewer tells people
  apart less sharply (lookalikes score relatively higher) and is less likely
  to recognise even the right person. After 21 days of a video call, even a
  perfect match tops out at about 75 %.

This is a heuristic built on research findings about unfamiliar-face
recognition, not a model trained or validated on real people's judgements.
Treat it as a rough guide, and compare it across photos rather than reading
it as an exact chance. It needs a local engine (`sface` or `arcface`).

The probability is a calibrated *estimate*, not a forensic identification. Low
light, strong angles, sunglasses, very small faces, children and twins all reduce
reliability. Treat high scores as leads and confirm them by eye. Check the laws
that apply to you (e.g. GDPR/BIPA) before processing other people's biometric data.
