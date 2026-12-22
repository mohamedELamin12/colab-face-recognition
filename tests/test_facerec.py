import unittest

import numpy as np

from facerec import (
    accuracy,
    build_gallery,
    identify,
    normalize_rows,
    roc_points,
    sample_pairs,
    split_by_identity,
    top_k,
    topk_accuracy,
    verification_metrics,
)


class NormalizeTests(unittest.TestCase):
    def test_rows_have_unit_norm(self):
        out = normalize_rows([[3.0, 4.0], [0.0, 2.0]])
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-6)

    def test_zero_row_stays_finite(self):
        out = normalize_rows([[0.0, 0.0], [1.0, 0.0]])
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(out[0], [0.0, 0.0])

    def test_one_dimensional_input_is_treated_as_one_row(self):
        out = normalize_rows([3.0, 4.0])
        self.assertEqual(out.shape, (1, 2))
        np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.samples = (
            [(f"a{i}", "alice") for i in range(10)]
            + [(f"b{i}", "bob") for i in range(3)]
            + [("c0", "carol")]
            + [("d0", "dave"), ("d1", "dave")]
        )

    def test_split_is_per_identity_and_skips_singletons(self):
        train, test = split_by_identity(self.samples, test_frac=0.3, seed=1, min_images=2)

        train_by = {}
        test_by = {}
        for item, label in train:
            train_by.setdefault(label, []).append(item)
        for item, label in test:
            test_by.setdefault(label, []).append(item)

        self.assertEqual(sorted(train_by), ["alice", "bob", "dave"])
        self.assertEqual(sorted(test_by), ["alice", "bob", "dave"])
        self.assertEqual(len(test_by["alice"]), 3)
        self.assertEqual(len(train_by["alice"]), 7)
        self.assertEqual(len(test_by["bob"]), 1)
        self.assertEqual(len(test_by["dave"]), 1)
        self.assertNotIn("carol", train_by)
        self.assertNotIn("carol", test_by)

    def test_split_is_deterministic_and_disjoint(self):
        first = split_by_identity(self.samples, test_frac=0.3, seed=7)
        second = split_by_identity(self.samples, test_frac=0.3, seed=7)
        self.assertEqual(first, second)

        train, test = first
        train_items = {item for item, _ in train}
        test_items = {item for item, _ in test}
        self.assertEqual(train_items & test_items, set())
        self.assertEqual(len(train_items) + len(test_items), 16 - 1)  # carol skipped

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            split_by_identity(self.samples, test_frac=0.0)
        with self.assertRaises(ValueError):
            split_by_identity(self.samples, test_frac=1.0)
        with self.assertRaises(ValueError):
            split_by_identity(self.samples, min_images=1)


class PairTests(unittest.TestCase):
    def test_pair_counts_and_similarities(self):
        emb = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 2, dtype=np.float32)
        labels = ["a", "a", "a", "b", "b"]

        sims, y = sample_pairs(emb, labels, seed=0)

        self.assertEqual(int(y.sum()), 4)  # C(3,2) + C(2,2)
        self.assertEqual(int((y == 0).sum()), 4)  # balanced negatives
        self.assertEqual(len(sims), len(y))
        np.testing.assert_allclose(sims[y == 1], 1.0, atol=1e-6)
        np.testing.assert_allclose(sims[y == 0], 0.0, atol=1e-6)

    def test_max_pairs_caps_positives(self):
        emb = np.eye(5, dtype=np.float32)
        labels = ["a", "a", "a", "a", "a"]
        sims, y = sample_pairs(emb, labels, max_pairs=3, seed=0)
        self.assertEqual(int(y.sum()), 3)
        self.assertEqual(int((y == 0).sum()), 0)  # only one identity

    def test_single_identity_has_no_negatives(self):
        emb = np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
        sims, y = sample_pairs(emb, ["a", "a"], seed=0)
        self.assertEqual(int(y.sum()), 1)
        self.assertEqual(int((y == 0).sum()), 0)
        self.assertTrue(np.all(sims > 0.9))

    def test_no_pairs_returns_empty_arrays(self):
        sims, y = sample_pairs(np.zeros((1, 4)), ["a"])
        self.assertEqual(sims.shape, (0,))
        self.assertEqual(y.shape, (0,))


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.emb = np.array(
            [[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.0, 1.0]],
            dtype=np.float32,
        )
        self.labels = ["alice", "alice", "alice", "bob", "bob"]

    def test_gallery_centroids_are_normalized(self):
        gallery, names = build_gallery(self.emb, self.labels)
        self.assertEqual(names, ["alice", "bob"])
        self.assertEqual(gallery.shape, (2, 2))
        np.testing.assert_allclose(np.linalg.norm(gallery, axis=1), [1.0, 1.0], atol=1e-6)
        # alice centroid before normalisation: (2.6/3, 0.8/3) -> angle ~17 degrees
        self.assertGreater(gallery[0, 0], 0.9)
        self.assertGreater(gallery[1, 1], 0.99)

    def test_empty_gallery(self):
        gallery, names = build_gallery(np.zeros((0, 4)), [])
        self.assertEqual(names, [])
        self.assertEqual(gallery.shape, (0, 4))

    def test_identify_and_top_k(self):
        gallery, names = build_gallery(self.emb, self.labels)
        probes = np.array([[0.95, 0.05], [0.1, 0.99]], dtype=np.float32)
        predicted, scores = identify(probes, gallery, names)
        self.assertEqual(predicted, ["alice", "bob"])
        self.assertTrue(np.all(scores > 0.9))

        matches = top_k(np.array([0.2, 0.9]), names, k=1)
        self.assertEqual(matches[0][0], "bob")
        self.assertAlmostEqual(matches[0][1], 0.9, places=6)

    def test_identify_empty_gallery_raises(self):
        with self.assertRaises(ValueError):
            identify(np.ones((1, 2)), np.zeros((0, 2)), [])

    def test_topk_accuracy(self):
        gallery = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
        names = ["a", "b", "c"]
        # probe is closest to a, then c, then b
        probes = np.array([[0.9, 0.1]], dtype=np.float32)
        self.assertEqual(topk_accuracy(probes, ["a"], gallery, names, k=1), 1.0)
        self.assertEqual(topk_accuracy(probes, ["c"], gallery, names, k=1), 0.0)
        self.assertEqual(topk_accuracy(probes, ["c"], gallery, names, k=2), 1.0)
        self.assertIsNone(topk_accuracy(probes, ["unknown"], gallery, names, k=3))
        self.assertIsNone(topk_accuracy(np.zeros((0, 2)), [], gallery, names, k=3))

    def test_accuracy(self):
        self.assertEqual(accuracy(["a", "b", "b"], ["a", "b", "a"]), 2 / 3)
        self.assertIsNone(accuracy([], []))


class VerificationTests(unittest.TestCase):
    def test_perfect_separation(self):
        sims = np.array([0.9, 0.8, 0.2, 0.1])
        y = np.array([1, 1, 0, 0])

        fpr, tpr, thresholds = roc_points(sims, y)
        np.testing.assert_allclose(fpr, [0.0, 0.0, 0.0, 0.5, 1.0])
        np.testing.assert_allclose(tpr, [0.0, 0.5, 1.0, 1.0, 1.0])
        self.assertEqual(thresholds[0], np.inf)
        np.testing.assert_allclose(thresholds[1:], [0.9, 0.8, 0.2, 0.1])

        metrics = verification_metrics(sims, y)
        self.assertAlmostEqual(metrics["auc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["eer"], 0.0, places=6)
        self.assertAlmostEqual(metrics["accuracy"], 1.0, places=6)
        self.assertTrue(0.2 <= metrics["best_threshold"] <= 0.9)

    def test_overlapping_scores(self):
        sims = np.array([0.9, 0.6, 0.55, 0.4])
        y = np.array([1, 0, 1, 0])

        metrics = verification_metrics(sims, y)
        self.assertAlmostEqual(metrics["auc"], 0.75, places=6)
        # ROC jumps (0, 0.5) -> (0.5, 0.5) -> (0.5, 1), so FPR == FNR at 0.5.
        self.assertAlmostEqual(metrics["eer"], 0.5, places=6)
        self.assertAlmostEqual(metrics["accuracy"], 0.75, places=6)
        self.assertAlmostEqual(metrics["best_threshold"], 0.9, places=6)

    def test_eer_between_curve_points(self):
        sims = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
        y = np.array([1, 0, 1, 1, 0, 1, 0, 0])

        metrics = verification_metrics(sims, y)
        self.assertAlmostEqual(metrics["auc"], 0.75, places=6)
        # Threshold 0.6: TPR = 3/4, FPR = 1/4, FNR = 1/4 -> EER 0.25.
        self.assertAlmostEqual(metrics["eer"], 0.25, places=6)

    def test_single_class_returns_none(self):
        self.assertIsNone(verification_metrics(np.array([0.9, 0.8]), np.array([1, 1])))
        self.assertIsNone(verification_metrics(np.array([0.9, 0.8]), np.array([0, 0])))
        self.assertIsNone(verification_metrics(np.array([]), np.array([])))

    def test_roc_points_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            roc_points(np.array([]), np.array([]))

    def test_roc_is_monotonic_and_ends_at_one(self):
        rng = np.random.default_rng(0)
        sims = rng.normal(size=200)
        y = (rng.random(200) < 0.4).astype(int)
        fpr, tpr, thresholds = roc_points(sims, y)
        self.assertTrue(np.all(np.diff(fpr) >= 0))
        self.assertTrue(np.all(np.diff(tpr) >= 0))
        self.assertEqual(fpr[-1], 1.0)
        self.assertEqual(tpr[-1], 1.0)
        self.assertTrue(np.all(np.diff(thresholds[1:]) <= 0))


if __name__ == "__main__":
    unittest.main()
