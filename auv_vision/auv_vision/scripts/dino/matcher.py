"""Compare live DINO patch features with saved references.

For every patch of the live image and every reference object:
    fg_sim = best cosine similarity to the object's foreground prototypes
    bg_sim = best cosine similarity to the object's background prototypes
    score  = fg_sim - bg_sim
A patch belongs to the object when score > the object's threshold. The score
grid is upsampled to image size, thresholded, cleaned and split into
connected regions; each region becomes one detection with its own mask.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .reference import DinoReference


@dataclass
class Segment:
    class_id: int
    name: str
    mask: np.ndarray  # uint8, 0/255, image size
    bbox: tuple  # (cx, cy, w, h) in pixels
    score: float  # mean foreground similarity inside the region, 0..1


def patch_scores(features, reference):
    """(gh, gw, C) features -> (gh, gw) score and fg similarity for one reference."""
    flat = features.reshape(-1, features.shape[-1])
    fg_sim = (flat @ reference.fg_prototypes.T).max(axis=1)
    bg_sim = (flat @ reference.bg_prototypes.T).max(axis=1)
    shape = features.shape[:2]
    return (fg_sim - bg_sim).reshape(shape), fg_sim.reshape(shape)


class ReferenceMatcher:
    def __init__(
        self,
        references,
        class_ids=None,
        threshold_offset=0.0,
        min_area_ratio=0.004,
        morph_kernel=5,
    ):
        """references: list of DinoReference (or .npz paths), one per object."""
        self.references = [
            r if isinstance(r, DinoReference) else DinoReference.load(r)
            for r in references
        ]
        if not self.references:
            raise ValueError("at least one reference is needed")
        models = {r.model_name for r in self.references}
        if len(models) > 1:
            raise ValueError(f"references were made with different models: {models}")
        self.model_name = models.pop()
        self.class_ids = (
            list(class_ids)
            if class_ids is not None
            else list(range(len(self.references)))
        )
        if len(self.class_ids) != len(self.references):
            raise ValueError("class_ids must have one id per reference")
        self.threshold_offset = float(threshold_offset)
        self.min_area_ratio = float(min_area_ratio)
        self.kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
            if morph_kernel > 1
            else None
        )

    def score_maps(self, features):
        """Per reference: score minus its threshold, so > 0 means 'object'."""
        margins, fg_sims = [], []
        for ref in self.references:
            score, fg_sim = patch_scores(features, ref)
            margins.append(score - (ref.threshold + self.threshold_offset))
            fg_sims.append(fg_sim)
        return np.stack(margins), np.stack(fg_sims)

    def segment(self, features, image_shape):
        """Features of one image -> list of Segment, masks at image size."""
        height, width = image_shape[:2]
        margins, fg_sims = self.score_maps(features)

        # Upsample the patch grid to pixels; bilinear gives smoother edges
        up = np.stack(
            [
                cv2.resize(m, (width, height), interpolation=cv2.INTER_LINEAR)
                for m in margins
            ]
        )
        best = up.argmax(axis=0)
        positive = up.max(axis=0) > 0.0
        min_area = self.min_area_ratio * height * width

        segments = []
        for idx, ref in enumerate(self.references):
            mask = ((best == idx) & positive).astype(np.uint8) * 255
            if self.kernel is not None:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            fg_up = cv2.resize(
                fg_sims[idx], (width, height), interpolation=cv2.INTER_LINEAR
            )
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for label in range(1, count):
                x, y, w, h, area = stats[label]
                if area < min_area:
                    continue
                region = labels == label
                segments.append(
                    Segment(
                        class_id=self.class_ids[idx],
                        name=ref.name,
                        mask=region.astype(np.uint8) * 255,
                        bbox=(x + w / 2.0, y + h / 2.0, float(w), float(h)),
                        score=float(np.clip(fg_up[region].mean(), 0.0, 1.0)),
                    )
                )
        return segments


def draw_overlay(bgr, segments, alpha=0.45):
    """Debug image: colored masks, boxes and labels."""
    out = bgr.copy()
    colors = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255)]
    for seg in segments:
        color = colors[seg.class_id % len(colors)]
        region = seg.mask > 0
        out[region] = (out[region] * (1 - alpha) + np.array(color) * alpha).astype(
            np.uint8
        )
        cx, cy, w, h = seg.bbox
        p1 = (int(cx - w / 2), int(cy - h / 2))
        p2 = (int(cx + w / 2), int(cy + h / 2))
        cv2.rectangle(out, p1, p2, color, 2)
        cv2.putText(
            out,
            f"{seg.name} {seg.score:.2f}",
            (p1[0], max(15, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return out
