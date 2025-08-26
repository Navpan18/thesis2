import os, glob, cv2, numpy as np, torch
from torch.utils.data import Dataset
from .transforms import random_hflip, random_vflip, color_jitter, normalize, to_chw
from .samplers import choose_tile_coords


def _pairs(img_dir, mask_dir):
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.*")))
    pairs = []
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(mask_dir, stem + ".png")
        if not os.path.exists(mp):
            continue
        pairs.append((ip, mp))
    return pairs


def _positive_boxes(mask, min_area=8):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return []
    num, lab = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    boxes = []
    for k in range(1, num):
        ys, xs = np.where(lab == k)
        if ys.size == 0:
            continue
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        if (y1 - y0) * (x1 - x0) >= min_area:
            boxes.append((y0, x0, y1, x1))
    return boxes


class TileDataset(Dataset):
    def __init__(
        self,
        img_dir,
        mask_dir,
        mean,
        std,
        tile=512,
        tile_jitter=32,
        max_tiles_per_image=24,
        pos_tile_prob=0.8,
        binary=True,
        augment=True,
    ):
        self.pairs = _pairs(img_dir, mask_dir)
        if len(self.pairs) == 0:
            raise RuntimeError(f"No image/mask pairs found in {img_dir} vs {mask_dir}")
        self.mean, self.std = mean, std
        self.tile, self.tile_jitter = tile, tile_jitter
        self.max_tiles = max_tiles_per_image
        self.pos_tile_prob = pos_tile_prob
        self.binary = binary
        self.augment = augment

    def __len__(self):
        return len(self.pairs) * self.max_tiles

    def __getitem__(self, idx):
        img_path, msk_path = self.pairs[idx // self.max_tiles]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if self.binary:
            mask = (mask > 0).astype(np.uint8)
        h, w = mask.shape
        pos_boxes = _positive_boxes(mask)
        prefer_pos = np.random.rand() < self.pos_tile_prob
        y, x = choose_tile_coords(
            h, w, self.tile, self.tile_jitter, prefer_pos, pos_boxes
        )
        img_t = img[y : y + self.tile, x : x + self.tile]
        msk_t = mask[y : y + self.tile, x : x + self.tile]

        if self.augment:
            img_t, msk_t = random_hflip(img_t, msk_t, 0.5)
            img_t, msk_t = random_vflip(img_t, msk_t, 0.1)
            img_t = color_jitter(img_t, 0.3)

        img_t = normalize(img_t, self.mean, self.std)
        img_t = to_chw(img_t)
        msk_t = msk_t.astype(np.float32)[None, ...]  # 1xHxW

        return torch.from_numpy(img_t), torch.from_numpy(msk_t)
