"""
Leaf/background masking helper (for OOD gate later).
Here: a simple HSV-green threshold stub.
"""

import cv2, numpy as np


def simple_leaf_mask(img_bgr, low=(25, 40, 40), high=(95, 255, 255)):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    return mask
