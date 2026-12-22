#!/usr/bin/env python3
"""Regenerate the demo images in docs/ with real LFW faces on CPU.

    pip install numpy pillow matplotlib scikit-learn facenet-pytorch
    python tools/make_demo.py

Runs the same logic as the notebook (MTCNN + InceptionResnetV1, VGGFace2) on
the LFW demo dataset, using facerec.py for the split, pairs, metrics and
gallery, and writes:

    docs/demo-roc.png           ROC curve + same/different similarity histogram
    docs/demo-identification.png  top-5 gallery matches for a held-out probe
    docs/demo-embeddings.png    2D PCA view of the 512-d face embeddings
    docs/metrics.json           the numbers shown in the README

On CPU this takes a few minutes. The Colab notebook does the same on a T4.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facerec import (  # noqa: E402
    accuracy,
    build_gallery,
    identify,
    sample_pairs,
    split_by_identity,
    top_k,
    topk_accuracy,
    verification_metrics,
)

DOCS = ROOT / "docs"
SEED = 42
LFW_MIN_FACES = 20
TEST_FRAC = 0.3
MAX_PAIRS = 20000
TITLE = dict(fontsize=14, fontweight="bold", color="#0b1220", pad=10)
SUBTITLE = dict(fontsize=10.5, color="#57606a")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def embed(mtcnn, resnet, samples, batch_size=64):
    embeddings, labels, skipped = [], [], 0
    face_batch, label_batch = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for index, (item, label) in enumerate(samples, 1):
            try:
                face = mtcnn(item)
            except Exception:
                face = None
            if face is None:
                skipped += 1
            else:
                face_batch.append(face)
                label_batch.append(label)
            if len(face_batch) >= batch_size:
                embeddings.append(resnet(torch.stack(face_batch)).cpu().numpy())
                labels.extend(label_batch)
                face_batch, label_batch = [], []
            if index % 500 == 0:
                print(f"  {index}/{len(samples)} images, {time.perf_counter() - t0:.0f}s", flush=True)
        if face_batch:
            embeddings.append(resnet(torch.stack(face_batch)).cpu().numpy())
            labels.extend(label_batch)
    matrix = np.concatenate(embeddings, axis=0).astype(np.float32) if embeddings else np.zeros((0, 512), np.float32)
    print(f"embedded {len(labels)} faces, skipped {skipped} in {time.perf_counter() - t0:.1f}s", flush=True)
    return matrix, np.array(labels)


def main() -> None:
    # facenet-pytorch ships legacy (non-zip) checkpoints; PyTorch 2.6+ defaults
    # torch.load to weights_only=True, which refuses them.
    original_load = torch.load

    def legacy_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = legacy_load

    from facenet_pytorch import InceptionResnetV1, MTCNN
    from sklearn.datasets import fetch_lfw_people

    DOCS.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))

    lfw = fetch_lfw_people(
        min_faces_per_person=LFW_MIN_FACES,
        resize=0.8,
        color=True,
        slice_=(slice(0, 250), slice(0, 250)),
    )
    print("LFW:", lfw.images.shape, lfw.images.dtype, "| identities:", len(lfw.target_names), flush=True)
    all_samples = []
    for img, label in zip(lfw.images, lfw.target):
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            # sklearn returns float32: 0..255 in old versions, 0..1 in new ones.
            if float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        all_samples.append((Image.fromarray(arr), str(lfw.target_names[label])))

    train_samples, test_samples = split_by_identity(all_samples, test_frac=TEST_FRAC, seed=SEED, min_images=2)
    print(f"gallery {len(train_samples)} images, probe {len(test_samples)} images", flush=True)

    mtcnn = MTCNN(
        image_size=160,
        margin=0,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=True,
        device="cpu",
    )
    resnet = InceptionResnetV1(pretrained="vggface2").eval()

    train_emb, train_labels = embed(mtcnn, resnet, train_samples)
    test_emb, test_labels = embed(mtcnn, resnet, test_samples)

    sims, y = sample_pairs(test_emb, test_labels, max_pairs=MAX_PAIRS, seed=SEED)
    metrics = verification_metrics(sims, y)
    best_thr = metrics["best_threshold"]

    gallery, gallery_names = build_gallery(train_emb, train_labels)
    y_pred, best_scores = identify(test_emb, gallery, gallery_names)
    top1 = accuracy(test_labels, y_pred)
    top5 = topk_accuracy(test_emb, test_labels, gallery, gallery_names, k=5)
    print(
        f"AUC {metrics['auc']:.4f} | EER {metrics['eer']:.4f} | best threshold {best_thr:.4f} "
        f"| accuracy {metrics['accuracy']:.4f} | top-1 {top1:.4f} | top-5 {top5:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------ ROC + scores
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    axes[0].plot(metrics["fpr"], metrics["tpr"], color="#7c3aed", lw=2.4,
                 label=f"ROC (AUC = {metrics['auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=1)
    eer_idx = int(np.argmin(np.abs(metrics["fpr"] - (1 - metrics["tpr"]))))
    axes[0].scatter([metrics["fpr"][eer_idx]], [metrics["tpr"][eer_idx]], color="#dc2626", zorder=5,
                    label=f"EER = {metrics['eer']:.3f}")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Verification ROC", **TITLE)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(alpha=0.25)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.01)

    same = sims[y == 1]
    diff = sims[y == 0]
    bins = np.linspace(-0.4, 1.0, 70)
    axes[1].hist(diff, bins=bins, color="#94a3b8", alpha=0.85, label="different person", density=True)
    axes[1].hist(same, bins=bins, color="#7c3aed", alpha=0.7, label="same person", density=True)
    axes[1].axvline(best_thr, color="#0b1220", ls="--", lw=1.6, label=f"best threshold {best_thr:.2f}")
    axes[1].set_xlabel("Cosine similarity")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Similarity of probe pairs", **TITLE)
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(alpha=0.25)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Real LFW results on CPU · {len(test_samples)} probe images · {len(gallery_names)} identities · "
        f"top-1 {top1:.1%} · top-5 {top5:.1%}",
        y=0.02, fontsize=10.5, color="#57606a",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(DOCS / "demo-roc.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/demo-roc.png", flush=True)

    # ---------------------------------------------------- top-5 identification
    # Representative gallery photo per identity.
    gallery_photo = {}
    for item, label in train_samples:
        gallery_photo.setdefault(label, item)

    # Pick a held-out probe whose top-1 match is correct and confident.
    scores_all = test_emb @ gallery.T
    best_index = None
    for i in range(len(test_labels)):
        true = str(test_labels[i])
        if true in gallery_photo and y_pred[i] == true and best_scores[i] >= best_thr + 0.1:
            if best_index is None or best_scores[i] > best_scores[best_index]:
                best_index = i
    if best_index is None:
        best_index = 0
    query_item, query_true = test_samples[best_index]
    matches = top_k(scores_all[best_index], gallery_names, k=5)
    query_pred = matches[0][0]
    verdict = "MATCH" if matches[0][1] >= best_thr else "below threshold (unknown?)"

    fig = plt.figure(figsize=(15, 4.2), facecolor="white")
    gs = fig.add_gridspec(1, 6, width_ratios=[1.25, 1, 1, 1, 1, 1], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(query_item)
    ax.set_title("Query (held-out probe)", **TITLE)
    ax.axis("off")
    for rank, (name, score) in enumerate(matches, 1):
        ax = fig.add_subplot(gs[0, rank])
        ax.imshow(gallery_photo[name])
        colour = "#16a34a" if name == str(query_true) else "#57606a"
        ax.set_title(f"#{rank}  {name}\ncos = {score:.3f}", fontsize=11.5, fontweight="bold", color=colour, pad=8)
        ax.axis("off")
    fig.suptitle(
        f"Top-5 gallery matches · true identity: {query_true} · top-1: {query_pred} · "
        f"verdict: {verdict} (threshold {best_thr:.2f})",
        fontsize=12.5, fontweight="bold", color="#0b1220", y=0.99,
    )
    fig.savefig(DOCS / "demo-identification.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/demo-identification.png", flush=True)

    # ------------------------------------------------------- PCA of embeddings
    labels_arr = np.array([str(v) for v in test_labels])
    counts = {name: int(np.sum(labels_arr == name)) for name in set(labels_arr)}
    shown = sorted(counts, key=lambda name: (-counts[name], name))[:12]
    mask = np.isin(labels_arr, shown)
    emb = test_emb[mask]
    emb = emb - emb.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(emb, full_matrices=False)
    coords = u[:, :2] * s[:2]
    explained = (s[:2] ** 2) / np.sum(s ** 2)

    fig, ax = plt.subplots(figsize=(9.5, 6.4), facecolor="white")
    cmap = plt.get_cmap("tab20")
    for idx, name in enumerate(shown):
        pts = coords[labels_arr[mask] == name]
        ax.scatter(pts[:, 0], pts[:, 1], s=34, alpha=0.85, color=cmap(idx % 20), label=name, edgecolors="white", linewidths=0.5)
    ax.set_xlabel(f"PC 1 ({explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC 2 ({explained[1]:.0%} of variance)")
    ax.set_title(f"Probe embeddings projected to 2D (PCA) · top {len(shown)} identities", **TITLE)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DOCS / "demo-embeddings.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/demo-embeddings.png", flush=True)

    summary = {
        "dataset": "LFW via sklearn fetch_lfw_people",
        "min_faces_per_person": LFW_MIN_FACES,
        "identities": len(gallery_names),
        "gallery_images": int(len(train_labels)),
        "probe_images": int(len(test_labels)),
        "embedded_gallery": int(len(train_emb)),
        "embedded_probe": int(len(test_emb)),
        "pairs": int(len(sims)),
        "same_pairs": int(np.sum(y == 1)),
        "different_pairs": int(np.sum(y == 0)),
        "auc": round(float(metrics["auc"]), 4),
        "eer": round(float(metrics["eer"]), 4),
        "best_threshold": round(float(best_thr), 4),
        "verification_accuracy": round(float(metrics["accuracy"]), 4),
        "top1_accuracy": round(float(top1), 4),
        "top5_accuracy": round(float(top5), 4),
        "device": "CPU",
    }
    (DOCS / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote docs/metrics.json", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
