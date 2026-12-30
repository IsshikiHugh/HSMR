import unittest

import numpy as np

from lib.evaluation.hmr2_utils.pck_accuracy import keypoint_pck_accuracy


class PckAccuracyTest(unittest.TestCase):
    def test_reusing_normalization_ignores_zero_size_boxes(self):
        boxes = np.array([[0., 100.], [100., 100.]])
        original = boxes.copy()
        predictions = np.array([[[0., 0.]], [[22., 1.]]])
        targets = np.zeros_like(predictions)
        visible = np.ones((2, 1), dtype=bool)
        for threshold in (.05, .1):
            _, average, count = keypoint_pck_accuracy(
                predictions, targets, visible, threshold, boxes
            )
            self.assertEqual(count, 1)
            self.assertEqual(average, 0.)
        np.testing.assert_array_equal(boxes, original)
