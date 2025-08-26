from __future__ import annotations


class PosTileProbScheduler:
    """Anneal pos_tile_prob from start→end across N epochs."""

    def __init__(self, start=0.8, end=0.5, epochs=20):
        self.start, self.end, self.epochs = start, end, epochs
        self.current = start

    def value(self, epoch: int) -> float:
        t = max(0.0, min(1.0, epoch / max(1, self.epochs)))
        self.current = (1 - t) * self.start + t * self.end
        return self.current

    def state_dict(self):
        return {
            "start": self.start,
            "end": self.end,
            "epochs": self.epochs,
            "current": self.current,
        }

    def load_state_dict(self, d):
        self.start = d.get("start", self.start)
        self.end = d.get("end", self.end)
        self.epochs = d.get("epochs", self.epochs)
        self.current = d.get("current", self.current)
