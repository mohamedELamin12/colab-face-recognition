"""Pure-NumPy helpers for face verification and identification.

The notebook adds MTCNN + InceptionResnetV1 embeddings and then calls these
functions for splitting, pair sampling, gallery building and metrics. Keeping
this module free of torch/GPU code means it can be unit-tested anywhere.
"""

from __future__ import annotations

import random

import numpy as np

__all__ = [
    "normalize_rows",
    "split_by_identity",
    "sample_pairs",
    "build_gallery",
    "identify",
    "top_k",
    "topk_accuracy",
    "roc_points",
    "verification_metrics",
    "accuracy",
]


def normalize_rows(x):
    """L2-normalise every row. A zero row stays zero instead of becoming NaN."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def split_by_identity(samples, test_frac=0.3, seed=42, min_images=2):
    """Split ``(item, label)`` pairs into train and test sets per identity.

    Identities with fewer than ``min_images`` photos are skipped because they
    cannot appear in both sets. Every remaining identity contributes at least
    one image to each side. The split is deterministic for a given seed.
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac must be between 0 and 1")
    if min_images < 2:
        raise ValueError("min_images must be at least 2")

    rng = random.Random(seed)
    grouped = {}
    for item, label in samples:
        grouped.setdefault(label, []).append(item)

    train, test = [], []
    for label in sorted(grouped):
        items = list(grouped[label])
        if len(items) < min_images:
            continue
        rng.shuffle(items)
        n_test = max(1, int(round(len(items) * test_frac)))
        n_test = min(n_test, len(items) - 1)
        test.extend((item, label) for item in items[:n_test])
        train.extend((item, label) for item in items[n_test:])
    return train, test


def sample_pairs(embeddings, labels, max_pairs=10000, seed=42):
    """Build same-person and different-person pairs and score them by cosine similarity.

    Returns ``(similarities, y)`` where ``y`` is 1 for same person and 0 for
    different people. Positive pairs are all pairs within each identity,
    subsampled to ``max_pairs``. Negative pairs are sampled to roughly match
    the number of positives.
    """
    emb = normalize_rows(embeddings)
    labels = np.asarray(labels)
    n = len(labels)
    rng = np.random.default_rng(seed)

    by_label = {}
    for idx, label in enumerate(labels.tolist()):
        by_label.setdefault(label, []).append(idx)

    pos_pairs = []
    for idxs in by_label.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                pos_pairs.append((idxs[i], idxs[j]))
    if len(pos_pairs) > max_pairs:
        chosen = rng.choice(len(pos_pairs), size=max_pairs, replace=False)
        pos_pairs = [pos_pairs[k] for k in sorted(chosen.tolist())]

    neg_pairs = set()
    target = max(len(pos_pairs), 1)
    if len(by_label) > 1:
        attempts = 0
        max_attempts = target * 50 + 1000
        while len(neg_pairs) < target and attempts < max_attempts:
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            attempts += 1
            if labels[i] != labels[j]:
                neg_pairs.add((min(i, j), max(i, j)))
    neg_pairs = sorted(neg_pairs)

    pairs = pos_pairs + neg_pairs
    if not pairs:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    a = np.array([pair[0] for pair in pairs], dtype=np.int64)
    b = np.array([pair[1] for pair in pairs], dtype=np.int64)
    similarities = np.sum(emb[a] * emb[b], axis=1).astype(np.float32)
    y = np.array([1] * len(pos_pairs) + [0] * len(neg_pairs), dtype=np.int32)
    return similarities, y


def build_gallery(embeddings, labels):
    """Average embeddings per identity and L2-normalise the centroids.

    Returns ``(gallery, names)`` where ``gallery`` is ``(n_identities, dim)``.
    """
    emb = normalize_rows(embeddings)
    labels = np.asarray(labels)
    names = sorted(set(labels.tolist()))
    if not names:
        return np.zeros((0, emb.shape[1]), dtype=np.float32), []
    centroids = []
    for name in names:
        centroids.append(emb[labels == name].mean(axis=0))
    gallery = normalize_rows(np.stack(centroids))
    return gallery.astype(np.float32), names


def identify(embeddings, gallery, gallery_names):
    """Match each embedding to its nearest gallery centroid.

    Returns ``(predicted_names, best_scores)`` where scores are cosine
    similarities.
    """
    emb = normalize_rows(embeddings)
    gallery = normalize_rows(gallery)
    if gallery.shape[0] == 0:
        raise ValueError("gallery is empty")
    scores = emb @ gallery.T
    best = np.argmax(scores, axis=1)
    predicted = [gallery_names[i] for i in best]
    best_scores = scores[np.arange(len(best)), best]
    return predicted, best_scores


def top_k(scores, gallery_names, k=5):
    """Return the top-k ``(name, similarity)`` matches for one score row."""
    scores = np.asarray(scores)
    k = min(k, len(gallery_names))
    order = np.argsort(-scores)[:k]
    return [(gallery_names[i], float(scores[i])) for i in order]


def topk_accuracy(embeddings, labels, gallery, gallery_names, k=5):
    """Fraction of probes whose true identity is among the top-k gallery matches.

    Probes whose identity is not in the gallery are ignored. Returns ``None``
    when nothing can be evaluated.
    """
    emb = normalize_rows(embeddings)
    gallery = normalize_rows(gallery)
    labels = list(labels)
    if len(labels) == 0 or gallery.shape[0] == 0:
        return None
    known = set(gallery_names)
    scores = emb @ gallery.T
    evaluated = 0
    hits = 0
    for row, true_label in zip(scores, labels):
        if true_label not in known:
            continue
        evaluated += 1
        top = np.argsort(-row)[:k]
        if any(gallery_names[i] == true_label for i in top):
            hits += 1
    if evaluated == 0:
        return None
    return hits / evaluated


def roc_points(similarities, y):
    """ROC curve points for cosine similarities and binary labels.

    Returns ``(fpr, tpr, thresholds)`` with a leading ``(0, 0)`` point.
    A threshold means: predict "same person" when similarity >= threshold.
    """
    scores = np.asarray(similarities, dtype=np.float64)
    y = np.asarray(y).astype(bool)
    if len(scores) == 0:
        raise ValueError("need at least one pair")

    order = np.argsort(-scores, kind="stable")
    scores_sorted = scores[order]
    y_sorted = y[order]

    tps = np.cumsum(y_sorted)
    fps = np.cumsum(~y_sorted)
    distinct = np.r_[np.where(np.diff(scores_sorted) != 0)[0], len(scores_sorted) - 1]
    tps = tps[distinct]
    fps = fps[distinct]
    thresholds = scores_sorted[distinct]

    tpr = tps / max(1, int(y.sum()))
    fpr = fps / max(1, int((~y).sum()))
    fpr = np.r_[0.0, fpr]
    tpr = np.r_[0.0, tpr]
    thresholds = np.r_[np.inf, thresholds]
    return fpr, tpr, thresholds


def _auc(fpr, tpr):
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))


def verification_metrics(similarities, y):
    """Compute verification metrics, or ``None`` if only one class is present.

    Keys: ``auc``, ``best_threshold`` (Youden's J), ``accuracy`` at that
    threshold, ``eer``, ``threshold_at_eer``, ``fpr``, ``tpr``, ``thresholds``.
    """
    scores = np.asarray(similarities, dtype=np.float64)
    y = np.asarray(y).astype(int)
    if len(scores) == 0 or len(np.unique(y)) < 2:
        return None

    fpr, tpr, thresholds = roc_points(scores, y)
    auc = _auc(fpr, tpr)

    j = tpr - fpr
    best_idx = int(np.argmax(j))
    best_threshold = float(thresholds[best_idx])
    if not np.isfinite(best_threshold):
        best_threshold = float(np.max(scores))
    accuracy_at_best = float(np.mean((scores >= best_threshold) == y.astype(bool)))

    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    return {
        "auc": auc,
        "best_threshold": best_threshold,
        "accuracy": accuracy_at_best,
        "eer": eer,
        "threshold_at_eer": float(thresholds[eer_idx]),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }


def accuracy(y_true, y_pred):
    """Plain classification accuracy, or ``None`` for empty input."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return None
    return float(np.mean(y_true == y_pred))
