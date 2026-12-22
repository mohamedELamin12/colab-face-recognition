#!/usr/bin/env python3
"""Build notebooks/face_recognition_t4.ipynb from the cells below.

The helper module facerec.py is embedded verbatim in the notebook so the
notebook works standalone in Colab. Run this script after editing facerec.py
or any cell:

    python tools/build_notebook.py          # write the notebook
    python tools/build_notebook.py --check  # exit 1 if the notebook is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "face_recognition_t4.ipynb"
FACEREC = ROOT / "facerec.py"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    helpers = FACEREC.read_text(encoding="utf-8").rstrip() + "\n"

    return [
        md(
            """
# Face Recognition on Google Colab (Tesla T4)

Verification ("are these two faces the same person?") and identification
("who is this?") with:

| Step | Tool |
| --- | --- |
| Face detection + alignment | MTCNN (`facenet-pytorch`) |
| Face embeddings (512-d) | InceptionResnetV1 pretrained on VGGFace2 |
| Matching | cosine similarity |

**Runtime:** `Runtime -> Change runtime type -> T4 GPU`.

**Responsible use:** only use photos of yourself or of people who gave you
permission. Do not use this to identify strangers, for surveillance, or in any
way that breaks privacy law.

**What this notebook does**

1. Checks the GPU.
2. Installs `facenet-pytorch`.
3. Loads the LFW demo dataset (or your own folder-per-person photos).
4. Detects, aligns and embeds every face in batches on the T4.
5. Reports verification metrics: ROC AUC, EER, best cosine threshold.
6. Reports identification accuracy with a nearest-centroid gallery.
7. Lets you upload one photo and see the closest matches.
8. Saves the gallery so you do not have to recompute it.
"""
        ),
        code(
            """
import platform
import subprocess

import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print("VRAM:", round(props.total_memory / 1024**3, 1), "GB")
    print("Compute capability:", f"{props.major}.{props.minor}")
    print(
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
else:
    print("No GPU detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
        ),
        code(
            """
# torch, torchvision, scikit-learn, matplotlib and pandas are preinstalled on Colab.
%pip install -q facenet-pytorch

print("facenet-pytorch installed.")
"""
        ),
        md(
            """
If the import in the next cell fails with `ModuleNotFoundError`, use
`Runtime -> Restart session` and then run the notebook from the top. The
install cell can be skipped on later runs.
"""
        ),
        code(
            """
import os
import random
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image

# facenet-pytorch ships legacy (non-zip) checkpoints. PyTorch 2.6+ defaults
# torch.load to weights_only=True, which refuses them, so default to False for
# the library's own bundled/downloaded weight files.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("Running on:", torch.cuda.get_device_name(0))
"""
        ),
        code(
            """
mtcnn = MTCNN(
    image_size=160,
    margin=0,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    device=device,
)

# VGGFace2 weights: 512-d embeddings, L2-normalised by the model itself.
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

print("MTCNN and InceptionResnetV1 are ready on", device)
"""
        ),
        md(
            """
## Helper functions

The next cell is `facerec.py` from this repository, embedded so the notebook
works on its own in Colab. It contains the dataset split, pair sampling,
gallery building and metrics, all in plain NumPy. The same file is unit-tested
in the repository (`python -m unittest discover -s tests -t .`).
"""
        ),
        code(
            "# --- facerec.py (embedded; tools/build_notebook.py keeps this in sync) ---\n"
            + helpers
            + "# --- end facerec.py ---"
        ),
        md(
            """
## Dataset

**Option A (default): LFW demo.** `fetch_lfw_people` downloads the Labeled
Faces in the Wild dataset (~200 MB) and keeps identities with at least
`LFW_MIN_FACES` photos. `resize=0.8` with `color=True` gives 200x200 RGB images,
large enough for MTCNN and still light on RAM. Raise `LFW_MIN_FACES` (for
example to 50) for fewer identities and a faster run.

**Option B: your own photos.** Zip a folder-per-person dataset:

```text
my_photos.zip
  alice/
    img1.jpg
    img2.jpg
  bob/
    ...
```

Then set `USE_LFW = False` and `USE_UPLOAD = True` in the next cell, run it, and
upload the zip when prompted. Every identity needs at least 2 photos to be
evaluated.
"""
        ),
        code(
            """
USE_LFW = True          # Option A: LFW demo dataset
USE_UPLOAD = False      # Option B: upload my_photos.zip (requires USE_LFW = False)
LFW_MIN_FACES = 20      # identities with fewer photos are ignored
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_dataset(root):
    # Return (path, person_name) for every image in root/<person>/<image>.
    root = Path(root)
    items = []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for img_path in sorted(person_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                items.append((img_path, person_dir.name))
    return items


def find_dataset_root(root="my_dataset"):
    # Unwrap a single wrapper folder, e.g. zip containing dataset/alice, dataset/bob.
    root = Path(root)
    children = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    while len(children) == 1:
        inner = children[0]
        inner_dirs = [p for p in inner.iterdir() if p.is_dir() and not p.name.startswith(".")]
        inner_files = [
            p for p in inner.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        if inner_files or not inner_dirs:
            break
        root, children = inner, inner_dirs
    return root


if USE_LFW:
    from sklearn.datasets import fetch_lfw_people

    lfw = fetch_lfw_people(
        min_faces_per_person=LFW_MIN_FACES,
        resize=0.8,
        color=True,
        slice_=(slice(0, 250), slice(0, 250)),
    )
    def lfw_to_pil(img):
        # sklearn returns float32 images. Older versions use 0..255, newer ones
        # 0..1 -- convert either way to uint8 so PIL (and MTCNN) can read them.
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            if float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    all_samples = [
        (lfw_to_pil(img), str(lfw.target_names[label]))
        for img, label in zip(lfw.images, lfw.target)
    ]
    print(
        f"LFW: {len(all_samples)} images, "
        f"{len(set(label for _, label in all_samples))} identities"
    )
elif USE_UPLOAD:
    from google.colab import files

    uploaded = files.upload()
    zip_name = next(iter(uploaded))
    with zipfile.ZipFile(zip_name) as zf:
        zf.extractall("my_dataset")
    root = find_dataset_root("my_dataset")
    all_samples = list_dataset(root)
    print(f"Uploaded dataset: {len(all_samples)} images from {root}")
else:
    root = find_dataset_root("my_dataset")
    all_samples = list_dataset(root)
    print(f"Local dataset: {len(all_samples)} images from {root}")
"""
        ),
        code(
            """
train_samples, test_samples = split_by_identity(
    all_samples, test_frac=0.3, seed=SEED, min_images=2
)

train_ids = sorted(set(label for _, label in train_samples))
test_ids = sorted(set(label for _, label in test_samples))
print(f"Gallery (train): {len(train_samples)} images, {len(train_ids)} identities")
print(f"Probe   (test):  {len(test_samples)} images, {len(test_ids)} identities")
"""
        ),
        md(
            """
## Detect, align and embed

MTCNN finds the largest face in each image and returns a 160x160 aligned crop.
Crops are collected into batches of 64 and sent through InceptionResnetV1 in one
go, which is where the T4 helps. Images with no detectable face are skipped and
counted.
"""
        ),
        code(
            """
def load_image(item):
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    return Image.open(item).convert("RGB")


def detect_and_embed(samples, batch_size=64, show_every=400):
    # Detect + align every face with MTCNN, then embed batches with ResNet.
    embeddings, labels = [], []
    face_batch, label_batch = [], []
    skipped = 0

    with torch.no_grad():
        for index, (item, label) in enumerate(samples, 1):
            try:
                face = mtcnn(load_image(item))
            except Exception:
                face = None

            if face is None:
                skipped += 1
            else:
                face_batch.append(face)
                label_batch.append(label)

            if len(face_batch) >= batch_size:
                batch = torch.stack(face_batch).to(device)
                embeddings.append(resnet(batch).cpu().numpy())
                labels.extend(label_batch)
                face_batch, label_batch = [], []

            if show_every and index % show_every == 0:
                print(f"  processed {index}/{len(samples)} images")

        if face_batch:
            batch = torch.stack(face_batch).to(device)
            embeddings.append(resnet(batch).cpu().numpy())
            labels.extend(label_batch)

    if embeddings:
        matrix = np.concatenate(embeddings, axis=0).astype(np.float32)
    else:
        matrix = np.zeros((0, 512), dtype=np.float32)

    print(f"Embedded {len(labels)} faces, skipped {skipped} images with no detectable face.")
    return matrix, np.array(labels)


t0 = time.perf_counter()
print("Embedding gallery images...")
train_emb, train_labels = detect_and_embed(train_samples)
print("Embedding probe images...")
test_emb, test_labels = detect_and_embed(test_samples)
print(f"Done in {time.perf_counter() - t0:.1f}s")
print("Gallery embeddings:", train_emb.shape, "| Probe embeddings:", test_emb.shape)

assert len(train_emb) > 0, "No faces were embedded - check the images or MTCNN settings."
"""
        ),
        md(
            """
## Verification: are two faces the same person?

Same-person and different-person pairs are built from the probe embeddings.
Their cosine similarities give an ROC curve. The threshold is the cosine
cut-off: predict "same person" when similarity >= threshold. The notebook uses
the threshold that maximises Youden's J (TPR - FPR) and also reports the equal
error rate (EER).
"""
        ),
        code(
            """
sims, y = sample_pairs(test_emb, test_labels, max_pairs=20000, seed=SEED)
metrics = verification_metrics(sims, y)

if metrics is None:
    best_thr = 0.5
    print("Need both same-person and different-person pairs to compute metrics.")
    print(f"Using a fallback threshold of {best_thr}.")
else:
    best_thr = metrics["best_threshold"]
    print(f"Pairs: {len(y)} ({int(y.sum())} same person, {int((y == 0).sum())} different people)")
    print(f"ROC AUC:        {metrics['auc']:.4f}")
    print(f"Best threshold: {best_thr:.4f}  (accuracy {metrics['accuracy']:.2%}, Youden's J)")
    print(f"EER:            {metrics['eer']:.2%}  (threshold {metrics['threshold_at_eer']:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(metrics["fpr"], metrics["tpr"], lw=2, label=f"AUC = {metrics['auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Verification ROC")
    axes[0].legend(loc="lower right")

    axes[1].hist(sims[y == 1], bins=50, alpha=0.6, density=True, label="same person")
    axes[1].hist(sims[y == 0], bins=50, alpha=0.6, density=True, label="different people")
    axes[1].axvline(best_thr, color="black", linestyle="--", label=f"threshold {best_thr:.2f}")
    axes[1].set_xlabel("Cosine similarity")
    axes[1].set_title("Similarity distribution")
    axes[1].legend()
    plt.tight_layout()
    plt.show()
"""
        ),
        md(
            """
## Identification: who is this?

One centroid per identity is built from the gallery embeddings (mean, then
L2-normalised). Each probe is assigned to the closest centroid. The report
shows top-1 accuracy, top-5 accuracy and per-identity precision/recall/F1.
"""
        ),
        code(
            """
from sklearn.metrics import classification_report

gallery, gallery_names = build_gallery(train_emb, train_labels)
print(f"Gallery: {len(gallery_names)} identities, {len(train_labels)} images")

if len(test_emb) > 0:
    pred_names, best_scores = identify(test_emb, gallery, gallery_names)
    known = set(gallery_names)
    mask = np.array([label in known for label in test_labels])
    y_true = np.array(test_labels)[mask]
    y_pred = np.array(pred_names)[mask]

    top1 = accuracy(y_true, y_pred)
    top5 = topk_accuracy(test_emb, test_labels, gallery, gallery_names, k=5)
    top5_text = f"{top5:.2%}" if top5 is not None else "n/a"
    print(f"Closed-set identification: top-1 accuracy {top1:.2%}, top-5 accuracy {top5_text}")
    print(f"({int(mask.sum())} probes, {len(gallery_names)} identities)")
    print()
    print(classification_report(y_true, y_pred, zero_division=0))
else:
    print("No probe embeddings to evaluate.")
"""
        ),
        md(
            """
## Try one photo

Upload any photo. The notebook detects the face, embeds it, and prints the top
5 closest gallery identities with their cosine similarity. Scores below the
threshold are flagged as "below threshold".
"""
        ),
        code(
            """
from google.colab import files

uploaded = files.upload()
query_name = next(iter(uploaded))

query_img = Image.open(query_name).convert("RGB")
query_face = mtcnn(query_img)

if query_face is None:
    print("No face detected in the uploaded image.")
elif len(gallery) == 0:
    print("The gallery is empty - run the embedding cells first.")
else:
    with torch.no_grad():
        query_emb = resnet(query_face.unsqueeze(0).to(device)).cpu().numpy()[0]
    scores = gallery @ query_emb
    print(f"Top matches for {query_name} (threshold {best_thr:.2f}):")
    for rank, (name, score) in enumerate(top_k(scores, gallery_names, k=5), 1):
        verdict = "MATCH" if score >= best_thr else "below threshold (unknown?)"
        print(f"  {rank}. {name:<22} similarity={score:.3f}  {verdict}")

    face_view = (query_face.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(query_img)
    axes[0].axis("off")
    axes[0].set_title("Query image")
    axes[1].imshow(face_view)
    axes[1].axis("off")
    axes[1].set_title("Detected + aligned face")
    plt.tight_layout()
    plt.show()
"""
        ),
        md("## Save the gallery"),
        code(
            """
np.savez("face_gallery.npz", gallery=gallery, names=np.array(gallery_names))
print("Saved face_gallery.npz (gallery centroids + names)")

# Optional: keep it in Google Drive so it survives a Colab disconnect.
# from google.colab import drive
# drive.mount("/content/drive")
# !cp face_gallery.npz /content/drive/MyDrive/
"""
        ),
        md(
            """
## T4 tips and troubleshooting

**Performance**

- The T4 has 16 GB VRAM. MTCNN is the slow part; ResNet batches of 64 are
  almost free by comparison.
- `torch.backends.cudnn.benchmark = True` is already enabled for the fixed
  160x160 crop size.
- Detection cost grows with image size. Downscale phone photos to about
  1600 px on the long side before running MTCNN on them.
- To make the demo faster, raise `LFW_MIN_FACES` (fewer identities, fewer
  images) or use a smaller dataset of your own.

**Troubleshooting**

- `No GPU detected` -> Runtime -> Change runtime type -> T4 GPU, then
  Runtime -> Restart session.
- `ModuleNotFoundError: facenet_pytorch` -> run the `%pip install` cell again,
  then Runtime -> Restart session, then run from the top.
- LFW download fails or is slow -> set `USE_LFW = False`, `USE_UPLOAD = True`,
  and upload your own zip.
- Many "no detectable face" skips -> use larger, clearer, front-facing photos;
  MTCNN needs a visible face of at least about 20 px.
- Low accuracy -> add more photos per person (10+), vary lighting and angles,
  and check the skipped count.

**What the metrics mean**

- ROC AUC: 1.0 is perfect separation, 0.5 is random.
- Best threshold: cosine similarity cut-off that maximises Youden's J
  (TPR - FPR).
- EER: equal error rate, where false accept and false reject rates are equal.
  Lower is better.
- Top-1 accuracy: nearest-centroid identification on the held-out probe images.
"""
        ),
    ]


def build_notebook() -> dict:
    return {
        "cells": build_cells(),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Colab notebook")
    parser.add_argument("--check", action="store_true", help="only check that the notebook is up to date")
    args = parser.parse_args()

    text = render()
    if args.check:
        if not NOTEBOOK.exists():
            print(f"{NOTEBOOK} is missing", file=sys.stderr)
            return 1
        if NOTEBOOK.read_text(encoding="utf-8") != text:
            print(f"{NOTEBOOK} is out of date; run python tools/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0

    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
