"""Standard 19-class semantic segmentation confusion matrix & IoU/mIoU metrics."""

import numpy as np

from .labels import CLASSES, IGNORE


class SegmentationMetrics:
    """Accumulates a 19x19 pixel confusion matrix across an evaluation split."""

    def __init__(self):
        self.num_classes = len(CLASSES)
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.image_count = 0

    def update(self, target, prediction):
        if target.shape != prediction.shape:
            raise ValueError(f"Target shape {target.shape} != prediction shape {prediction.shape}.")
        valid = target != IGNORE
        if not valid.any():
            self.image_count += 1
            return
        truth = target[valid].astype(np.int64)
        guess = prediction[valid].astype(np.int64)
        if np.any((truth < 0) | (truth >= self.num_classes) | (guess < 0) | (guess >= self.num_classes)):
            raise ValueError("Invalid class ID encountered on an evaluated pixel.")
        counts = np.bincount(self.num_classes * truth + guess, minlength=self.num_classes * self.num_classes)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)
        self.image_count += 1

    def summarize(self):
        tp = np.diag(self.confusion)
        gt = self.confusion.sum(axis=1)
        pred = self.confusion.sum(axis=0)
        union = gt + pred - tp
        valid = union > 0
        supported = gt > 0
        iou = np.divide(tp, union, out=np.zeros(self.num_classes, dtype=np.float64), where=valid)
        total_valid = int(gt.sum())
        classes = {
            name: {
                "iou": float(iou[i]) if valid[i] else None,
                "gt_pixels": int(gt[i]),
                "pred_pixels": int(pred[i]),
            }
            for i, name in enumerate(CLASSES)
        }
        return {
            "miou": float(iou[supported].mean()) if supported.any() else None,
            "pixel_accuracy": float(tp.sum() / total_valid) if total_valid > 0 else None,
            "image_count": self.image_count,
            "valid_pixels": total_valid,
            "classes_in_mean": int(supported.sum()),
            "classes": classes,
        }
