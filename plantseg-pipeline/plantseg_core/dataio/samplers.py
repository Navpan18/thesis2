import random


class PosTileProbScheduler:
    """Anneal pos_tile_prob from start→end across N epochs."""

    def __init__(self, start=0.8, end=0.5, epochs=20):
        self.start, self.end, self.epochs = start, end, epochs

    def value(self, epoch):
        t = max(0.0, min(1.0, epoch / max(1, self.epochs)))
        return (1 - t) * self.start + t * self.end


def choose_tile_coords(img_h, img_w, tile, jitter=0, prefer_pos=False, pos_boxes=None):
    """Return y,x corner for cropping a tile."""
    if prefer_pos and pos_boxes:
        y0, x0, y1, x1 = random.choice(pos_boxes)
        cy = random.randint(max(0, y0 - tile // 2), max(0, y1 - tile // 2))
        cx = random.randint(max(0, x0 - tile // 2), max(0, x1 - tile // 2))
    else:
        cy = random.randint(0, max(0, img_h - tile))
        cx = random.randint(0, max(0, img_w - tile))
    if jitter > 0:
        cy = max(0, min(img_h - tile, cy + random.randint(-jitter, jitter)))
        cx = max(0, min(img_w - tile, cx + random.randint(-jitter, jitter)))
    return cy, cx
