import random, cv2, numpy as np


def random_hflip(img, mask, p=0.5):
    if random.random() < p:
        img = img[:, ::-1].copy()
        mask = mask[:, ::-1].copy()
    return img, mask


def random_vflip(img, mask, p=0.1):
    if random.random() < p:
        img = img[::-1, :].copy()
        mask = mask[::-1, :].copy()
    return img, mask


def color_jitter(img, p=0.3, brightness=0.2, contrast=0.2, saturation=0.2):
    """Very simple HSV jitter + contrast."""
    if random.random() >= p:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 2] *= 1.0 + (random.random() * 2 - 1) * brightness
    hsv[..., 1] *= 1.0 + (random.random() * 2 - 1) * saturation
    hsv[..., 2] = np.clip(hsv[..., 2], 0, 255)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    # contrast
    out = np.clip(
        (out - 127.5) * (1.0 + (random.random() * 2 - 1) * contrast) + 127.5, 0, 255
    ).astype(np.uint8)
    return out


def normalize(img, mean, std):
    img = img.astype(np.float32) / 255.0
    img = (img - np.array(mean)[None, None, :]) / np.array(std)[None, None, :]
    return img


def to_chw(img):  # BGR->RGB + HWC->CHW
    img = img[..., ::-1].copy()
    return np.transpose(img, (2, 0, 1)).astype(np.float32)
