"""Build, save and load the reference of one object.

From a few images with painted masks:
  1. every image -> DINO patch grid
  2. the mask is shrunk to the same grid; a patch is foreground when the
     mask covers at least `fg_coverage` of it, background when it covers
     (almost) none of it; patches on the edge are not used
  3. the dense foreground and background features are kept, and each set is
     summarised by k-means prototypes, which the live matcher uses
  4. areas marked as "not the object" (hard negatives, e.g. a false match
     clicked in the GUI's test mode) get their own background prototypes
  5. the decision threshold is chosen with each image left out in turn, so
     it is tuned on patches the prototypes have not seen
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MAX_STORED_FEATURES = 4096


def spherical_kmeans(x, k, iters=25, seed=0):
    """k-means on unit vectors with cosine similarity. x: (N, C), unit rows."""
    n = len(x)
    if n <= k:
        return x.copy()
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        assign = (x @ centers.T).argmax(axis=1)
        for j in range(k):
            members = x[assign == j]
            if len(members):
                c = members.sum(axis=0)
                centers[j] = c / (np.linalg.norm(c) + 1e-8)
            else:  # empty cluster: restart it on a random point
                centers[j] = x[rng.integers(n)]
    return centers.astype(np.float32)


def mask_to_grid(mask, grid_h, grid_w):
    """Painted mask (any size, >0 = object) -> fraction of each patch covered."""
    m = (mask > 0).astype(np.float32)
    return cv2.resize(m, (grid_w, grid_h), interpolation=cv2.INTER_AREA)


def best_threshold(fg_scores, bg_scores):
    """Threshold on score that gives the best F1 for fg vs bg patches."""
    candidates = np.unique(np.concatenate([fg_scores, bg_scores]))
    if len(candidates) > 400:
        candidates = np.quantile(candidates, np.linspace(0, 1, 400))
    f1s = []
    for t in candidates:
        tp = (fg_scores > t).sum()
        fp = (bg_scores > t).sum()
        fn = len(fg_scores) - tp
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    f1s = np.array(f1s)
    best_f1 = float(f1s.max())
    # Several thresholds often tie; take the middle of the best range, so
    # the margin is the same on both sides (not hugging the background)
    best = candidates[f1s >= best_f1 - 1e-9]
    lo, hi = float(best.min()), float(best.max())
    above = candidates[candidates > hi]
    if len(above):  # any t in [hi, next candidate) gives the same F1
        hi = (hi + float(above.min())) / 2.0
    return (lo + hi) / 2.0, best_f1


@dataclass
class DinoReference:
    name: str
    model_name: str
    patch_size: int
    input_long_side: int
    fg_prototypes: np.ndarray
    bg_prototypes: np.ndarray
    threshold: float
    fg_features: np.ndarray = field(default=None, repr=False)
    bg_features: np.ndarray = field(default=None, repr=False)
    info: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        name,
        extractor,
        images,
        masks,
        neg_masks=None,
        fg_coverage=0.5,
        bg_coverage=0.05,
        fg_k=32,
        bg_k=64,
        neg_k=16,
    ):
        """images: BGR uint8 list; masks: same-size uint8 (>0 = object);
        neg_masks: optional, same-size uint8 (>0 = 'not the object', e.g. a
        false match marked in test mode). An image may have only a negative
        mask; then only the marked area is used, as background.
        """
        if not images or len(images) != len(masks):
            raise ValueError("need the same number of images and masks (>= 1)")
        if neg_masks is None:
            neg_masks = [None] * len(images)
        if len(neg_masks) != len(images):
            raise ValueError("neg_masks must have one entry per image")

        # Per image: object, background and hard-negative patches
        parts = []
        for image, mask, neg in zip(images, masks, neg_masks):
            painted = mask is not None and mask.any()
            has_neg = neg is not None and neg.any()
            if not painted and not has_neg:
                continue
            feats = extractor.extract(image)
            gh, gw = feats.shape[:2]
            neg_cover = mask_to_grid(neg, gh, gw) if has_neg else np.zeros((gh, gw))
            hard = neg_cover >= 0.5
            if painted:
                cover = mask_to_grid(mask, gh, gw)
                fg_sel = (cover >= fg_coverage) & ~hard
                bg_sel = (cover <= bg_coverage) & ~hard
            else:  # unpainted image: the object may be there, use only the marks
                fg_sel = bg_sel = np.zeros((gh, gw), bool)
            parts.append(
                {
                    "fg": feats[fg_sel].astype(np.float32),
                    "bg": feats[bg_sel].astype(np.float32),
                    "neg": feats[hard].astype(np.float32),
                }
            )
        if not parts:
            raise ValueError("nothing painted: paint the object on at least one image")

        def stack(key, items):
            arrays = [p[key] for p in items if len(p[key])]
            if not arrays:
                return np.zeros((0, 0), np.float32)
            return np.concatenate(arrays)

        fg, bg, neg = stack("fg", parts), stack("bg", parts), stack("neg", parts)
        if len(fg) == 0:
            raise ValueError(
                "no foreground patches: the painted area is smaller than one patch "
                f"({extractor.patch_size}px at model input size), paint more"
            )
        if len(bg) + len(neg) == 0:
            raise ValueError("no background patches: leave some of the image unpainted")

        def prototypes(fg_x, bg_x, neg_x):
            fg_p = spherical_kmeans(fg_x, fg_k)
            bg_sets = []
            if len(bg_x):
                bg_sets.append(spherical_kmeans(bg_x, bg_k))
            if len(neg_x):  # own prototypes so a few marks are not averaged away
                bg_sets.append(spherical_kmeans(neg_x, neg_k))
            return fg_p, np.concatenate(bg_sets)

        def scores(x, fg_p, bg_p):
            if len(x) == 0:
                return np.zeros(0, np.float32)
            return (x @ fg_p.T).max(1) - (x @ bg_p.T).max(1)

        fg_protos, bg_protos = prototypes(fg, bg, neg)
        bg_all = np.concatenate([a for a in (bg, neg) if len(a)])
        threshold, f1 = best_threshold(
            scores(fg, fg_protos, bg_protos), scores(bg_all, fg_protos, bg_protos)
        )

        # Held-out threshold: score each painted image's object/background
        # patches with prototypes built from the other images, so the
        # threshold is chosen on patches it has not seen. Marked negatives
        # are corrections, not test data: they always stay in the prototypes
        # and are scored with the full set (the final matcher has them too).
        held_fg, held_bg = [], []
        for i, part in enumerate(parts):
            if len(part["fg"]) + len(part["bg"]) == 0:
                continue
            others = parts[:i] + parts[i + 1 :]
            o_fg, o_bg = stack("fg", others), stack("bg", others)
            if len(o_fg) == 0 or len(o_bg) + len(neg) == 0:
                continue
            fg_p, bg_p = prototypes(o_fg, o_bg, neg)
            held_fg.append(scores(part["fg"], fg_p, bg_p))
            held_bg.append(scores(part["bg"], fg_p, bg_p))
        heldout_f1 = None
        if held_fg and len(np.concatenate(held_fg)):
            held_fg = np.concatenate(held_fg)
            held_bg = np.concatenate(held_bg + [scores(neg, fg_protos, bg_protos)])
            if len(held_bg):
                threshold, heldout_f1 = best_threshold(held_fg, held_bg)

        rng = np.random.default_rng(0)

        def cap(x):
            if len(x) <= MAX_STORED_FEATURES:
                return x
            return x[rng.choice(len(x), MAX_STORED_FEATURES, replace=False)]

        return cls(
            name=name,
            model_name=extractor.model_name,
            patch_size=extractor.patch_size,
            input_long_side=extractor.input_long_side,
            fg_prototypes=fg_protos,
            bg_prototypes=bg_protos,
            threshold=threshold,
            fg_features=cap(fg),
            bg_features=cap(bg_all),
            info={
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "num_images": len(parts),
                "num_fg_patches": int(len(fg)),
                "num_bg_patches": int(len(bg)),
                "num_negative_patches": int(len(neg)),
                # F1 of object vs background patches: on the painted images
                # themselves, and on each image left out (None: needs 2+ images)
                "reference_f1": round(f1, 4),
                "heldout_f1": None if heldout_f1 is None else round(heldout_f1, 4),
            },
        )

    # ---------------------------------------------------------------- io
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": self.name,
            "model_name": self.model_name,
            "patch_size": self.patch_size,
            "input_long_side": self.input_long_side,
            "threshold": self.threshold,
            "info": self.info,
        }
        arrays = {
            "fg_prototypes": self.fg_prototypes,
            "bg_prototypes": self.bg_prototypes,
        }
        if self.fg_features is not None:
            arrays["fg_features"] = self.fg_features.astype(np.float16)
        if self.bg_features is not None:
            arrays["bg_features"] = self.bg_features.astype(np.float16)
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)
        return path

    @classmethod
    def load(cls, path):
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        return cls(
            name=meta["name"],
            model_name=meta["model_name"],
            patch_size=int(meta["patch_size"]),
            input_long_side=int(meta["input_long_side"]),
            fg_prototypes=data["fg_prototypes"].astype(np.float32),
            bg_prototypes=data["bg_prototypes"].astype(np.float32),
            threshold=float(meta["threshold"]),
            fg_features=(
                data["fg_features"].astype(np.float32)
                if "fg_features" in data
                else None
            ),
            bg_features=(
                data["bg_features"].astype(np.float32)
                if "bg_features" in data
                else None
            ),
            info=meta.get("info", {}),
        )
