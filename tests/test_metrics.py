import unittest
import numpy as np
from sklearn.metrics import jaccard_score

from src.utils.learner import multilabel_metrics


class TestMultiLabelMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        """测试完美预测场景"""
        true_labels = np.array([
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
        ])
        pred_labels = true_labels.copy()

        metrics = multilabel_metrics(true_labels, pred_labels)

        # 验证全局指标
        self.assertEqual(metrics["Hamming Accuracy"], 1.0)
        self.assertEqual(metrics["Jaccard Score"], 1.0)
        self.assertEqual(metrics["Subset Accuracy"], 1.0)

        # Verify every per-label F1 score.
        for i in range(1, 12):
            self.assertEqual(metrics[f"L{i} F1 Score"], 1.0)

    def test_total_mismatch(self):
        """测试完全错误预测"""
        true_labels = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ])
        pred_labels = 1 - true_labels

        metrics = multilabel_metrics(true_labels, pred_labels)

        # 验证全局指标
        self.assertEqual(metrics["Hamming Accuracy"], 0.0)
        self.assertEqual(metrics["Jaccard Score"], 0.0)
        self.assertEqual(metrics["Subset Accuracy"], 0.0)

        # Every label has positives, but none are predicted correctly.
        for i in range(1, 12):
            self.assertEqual(metrics[f"L{i} F1 Score"], 0.0)

    def test_partial_correct(self):
        """测试部分正确预测"""
        true_labels = np.array([
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        ])
        pred_labels = np.array([
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],  # L5 and L7 are incorrect.
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0]  # L4 and L6 are incorrect.
        ])

        metrics = multilabel_metrics(true_labels, pred_labels)
        # Four of the 22 label positions are incorrect.
        expected_hamming = 1 - (4 / (2 * 11))
        expected_jaccard = jaccard_score(true_labels, pred_labels, average="samples")
        expected_subset = 0.0  # 没有完全匹配的样本

        self.assertAlmostEqual(metrics["Hamming Accuracy"], expected_hamming, places=3)
        self.assertAlmostEqual(metrics["Jaccard Score"], expected_jaccard, places=3)
        self.assertEqual(metrics["Subset Accuracy"], expected_subset)

    def test_all_zero_labels(self):
        """测试全零标签的特殊情况"""
        true_labels = np.zeros((3, 11), dtype=int)
        pred_labels = np.zeros((3, 11), dtype=int)

        metrics = multilabel_metrics(true_labels, pred_labels)

        # sklearn defines sample-wise Jaccard as zero when both sets are empty.
        self.assertEqual(metrics["Hamming Accuracy"], 1.0)
        self.assertEqual(metrics["Jaccard Score"], 0.0)
        self.assertEqual(metrics["Subset Accuracy"], 1.0)

        # Per-label F1 is zero when no positive examples are present.
        for i in range(1, 12):
            self.assertEqual(metrics[f"L{i} F1 Score"], 0.0)

    def test_random_predictions(self):
        """测试随机预测的合理性"""
        np.random.seed(42)
        true_labels = np.random.randint(0, 2, (100, 11))
        pred_labels = np.random.randint(0, 2, (100, 11))

        metrics = multilabel_metrics(true_labels, pred_labels)

        # 验证指标范围
        self.assertGreaterEqual(metrics["Hamming Accuracy"], 0.4)
        self.assertLessEqual(metrics["Hamming Accuracy"], 0.6)
        self.assertGreaterEqual(metrics["Jaccard Score"], 0.2)
        self.assertLessEqual(metrics["Jaccard Score"], 0.5)
        self.assertEqual(metrics["Subset Accuracy"], 0.0)  # 几乎不可能完全匹配


if __name__ == "__main__":
    unittest.main()
