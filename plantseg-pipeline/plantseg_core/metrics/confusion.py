import numpy as np


def fast_confusion(pred, target, num_classes=2):
    """
    pred, target: int arrays of same shape.
    Returns confusion matrix of shape [num_classes,num_classes].
    """
    k = (target >= 0) & (target < num_classes)
    return np.bincount(
        num_classes * target[k].astype(int) + pred[k], minlength=num_classes**2
    ).reshape(num_classes, num_classes)


def iou_from_cm(cm):
    ious = []
    for i in range(cm.shape[0]):
        denom = cm[i, i] + (cm[i, :].sum() - cm[i, i]) + (cm[:, i].sum() - cm[i, i])
        if denom == 0:
            ious.append(0.0)
        else:
            ious.append(cm[i, i] / denom)
    return ious, np.mean(ious)
