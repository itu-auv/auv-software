"""Tests for the DINO reference segmentation (no model, torch or GPU needed).

A fake extractor turns each 16x16 patch into a known unit vector by its
colour, so the reference building, threshold, hard negatives, saving and
matching can be checked exactly.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from dino.matcher import ReferenceMatcher  # noqa: E402
from dino.reference import (  # noqa: E402
    DinoReference,
    best_threshold,
    mask_to_grid,
    spherical_kmeans,
)

PATCH = 16
DIM = 8
RNG = np.random.default_rng(0)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


OBJECT = unit([1, 0, 0, 0, 0, 0, 0, 0])
BACKGROUND = unit([0, 1, 0, 0, 0, 0, 0, 0])
# looks a lot like the object (cosine 0.9), e.g. another prop
DISTRACTOR = unit(0.9 * OBJECT + 0.436 * unit([0, 0, 1, 0, 0, 0, 0, 0]))

# patch colour (BGR) -> feature
COLORS = {
    (0, 0, 255): OBJECT,
    (255, 0, 0): BACKGROUND,
    (0, 255, 0): DISTRACTOR,
}


class FakeExtractor:
    model_name = "fake/model"
    patch_size = PATCH
    input_long_side = 160

    def extract(self, bgr):
        gh, gw = bgr.shape[0] // PATCH, bgr.shape[1] // PATCH
        small = cv2.resize(bgr, (gw, gh), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((gh, gw, DIM), np.float32)
        for y in range(gh):
            for x in range(gw):
                base = COLORS[tuple(int(c) for c in small[y, x])]
                out[y, x] = unit(base + RNG.normal(0, 0.02, DIM))
        return out


def scene(obj_box=None, distractor_box=None, size=(160, 160)):
    """Blue background, red object box, green distractor box; returns image, mask."""
    img = np.zeros((*size, 3), np.uint8)
    img[:] = (255, 0, 0)
    mask = np.zeros(size, np.uint8)
    if distractor_box:
        x0, y0, x1, y1 = distractor_box
        img[y0:y1, x0:x1] = (0, 255, 0)
    if obj_box:
        x0, y0, x1, y1 = obj_box
        img[y0:y1, x0:x1] = (0, 0, 255)
        mask[y0:y1, x0:x1] = 255
    return img, mask


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


# ---------------------------------------------------------------- helpers


def test_spherical_kmeans_returns_unit_centers():
    x = np.stack([unit(RNG.normal(size=DIM)) for _ in range(200)])
    c = spherical_kmeans(x, 5)
    assert c.shape == (5, DIM)
    assert np.allclose(np.linalg.norm(c, axis=1), 1.0, atol=1e-5)


def test_spherical_kmeans_small_input_is_returned():
    x = np.stack([OBJECT, BACKGROUND])
    assert np.array_equal(spherical_kmeans(x, 5), x)


def test_mask_to_grid_coverage():
    mask = np.zeros((32, 32), np.uint8)
    mask[:16, :16] = 255  # top-left patch full
    mask[16:24, 16:] = 255  # bottom-right patch half
    cover = mask_to_grid(mask, 2, 2)
    assert cover[0, 0] == pytest.approx(1.0)
    assert cover[1, 1] == pytest.approx(0.5)
    assert cover[0, 1] == pytest.approx(0.0)


def test_best_threshold_separates():
    t, f1 = best_threshold(np.array([0.5, 0.6, 0.7]), np.array([-0.5, -0.2, 0.1]))
    assert 0.1 <= t < 0.5
    assert f1 == pytest.approx(1.0)


# ---------------------------------------------------------------- reference


def build(images_masks, negs=None):
    images = [i for i, _ in images_masks]
    masks = [m for _, m in images_masks]
    return DinoReference.build("obj", FakeExtractor(), images, masks, negs)


def test_build_and_heldout_threshold():
    ref = build([scene((32, 32, 96, 96)), scene((48, 16, 128, 80))])
    assert ref.info["num_images"] == 2
    assert ref.info["num_fg_patches"] > 0
    assert ref.info["heldout_f1"] == pytest.approx(1.0)
    # object patches score ~1, background ~-1: threshold in between
    assert -0.9 < ref.threshold < 0.9


def test_single_image_has_no_heldout_score():
    ref = build([scene((32, 32, 96, 96))])
    assert ref.info["heldout_f1"] is None


def test_build_needs_paint():
    with pytest.raises(ValueError):
        build([scene()])


def test_build_needs_area_bigger_than_a_patch():
    with pytest.raises(ValueError, match="foreground"):
        build([scene((40, 40, 50, 50))])


def test_save_load_roundtrip(tmp_path):
    ref = build([scene((32, 32, 96, 96)), scene((48, 16, 128, 80))])
    loaded = DinoReference.load(ref.save(tmp_path / "obj.npz"))
    assert loaded.name == "obj"
    assert loaded.model_name == "fake/model"
    assert loaded.patch_size == PATCH
    assert loaded.threshold == pytest.approx(ref.threshold)
    assert np.allclose(loaded.fg_prototypes, ref.fg_prototypes)
    assert np.allclose(loaded.bg_prototypes, ref.bg_prototypes)
    assert loaded.info == ref.info


# ---------------------------------------------------------------- matching


def test_matcher_finds_object():
    ref = build([scene((32, 32, 96, 96)), scene((48, 16, 128, 80))])
    img, mask = scene((64, 48, 144, 128))
    matcher = ReferenceMatcher([ref], class_ids=[4], min_area_ratio=0.001)
    segs = matcher.segment(FakeExtractor().extract(img), img.shape)
    assert len(segs) == 1
    seg = segs[0]
    assert seg.class_id == 4 and seg.name == "obj"
    assert iou(seg.mask > 0, mask > 0) > 0.8
    cx, cy, w, h = seg.bbox
    assert abs(cx - 104) < 12 and abs(cy - 88) < 12


def test_hard_negative_removes_false_match():
    refs = [scene((32, 32, 96, 96)), scene((48, 16, 128, 80))]
    test_img, test_mask = scene((16, 16, 64, 64), distractor_box=(96, 96, 160, 160))
    feats = FakeExtractor().extract(test_img)

    # without negatives the look-alike distractor is matched too
    before = ReferenceMatcher([build(refs)], min_area_ratio=0.001)
    assert len(before.segment(feats, test_img.shape)) == 2

    # mark the distractor (on an unpainted image) as "not the object"
    neg_img, _ = scene(distractor_box=(0, 0, 80, 80))
    neg = np.zeros(neg_img.shape[:2], np.uint8)
    neg[:80, :80] = 255
    ref = build(refs + [(neg_img, np.zeros_like(neg))], negs=[None, None, neg])
    assert ref.info["num_negative_patches"] > 0
    after = ReferenceMatcher([ref], min_area_ratio=0.001)
    segs = after.segment(feats, test_img.shape)
    # only the real object is left (its margin is small now, since the
    # distractor is 90% similar, so its edges shrink a little)
    assert len(segs) == 1
    cx, cy, _, _ = segs[0].bbox
    assert abs(cx - 40) < 8 and abs(cy - 40) < 8
    assert iou(segs[0].mask > 0, test_mask > 0) > 0.5


def test_matcher_rejects_mixed_models():
    a = build([scene((32, 32, 96, 96))])
    b = build([scene((32, 32, 96, 96))])
    b.model_name = "other/model"
    with pytest.raises(ValueError, match="different models"):
        ReferenceMatcher([a, b])


def test_two_objects_get_their_own_class():
    red = build([scene((32, 32, 96, 96))])
    # second object: the distractor colour painted as an object
    img, _ = scene(distractor_box=(32, 32, 96, 96))
    m = np.zeros(img.shape[:2], np.uint8)
    m[32:96, 32:96] = 255
    green = DinoReference.build("green", FakeExtractor(), [img], [m])
    test_img, _ = scene((0, 0, 64, 64), distractor_box=(96, 96, 160, 160))
    matcher = ReferenceMatcher([red, green], class_ids=[1, 2], min_area_ratio=0.001)
    segs = matcher.segment(FakeExtractor().extract(test_img), test_img.shape)
    by_class = {s.class_id: s for s in segs}
    assert set(by_class) == {1, 2}
    assert by_class[1].bbox[0] < 80 < by_class[2].bbox[0]


# ---------------------------------------------------------------- GUI session


def test_paint_session_saves_and_rebuilds(tmp_path):
    import dino_reference_gui as gui

    for i, box in enumerate([(32, 32, 96, 96), (48, 16, 128, 80)]):
        cv2.imwrite(str(tmp_path / f"img{i}.png"), scene(box)[0])
    cv2.imwrite(str(tmp_path / "img2.png"), scene(distractor_box=(0, 0, 80, 80))[0])

    s = gui.PaintSession(tmp_path, brush=6)
    assert len(s.paths) == 3
    for i, (x0, y0, x1, y1) in enumerate([(32, 32, 96, 96), (48, 16, 128, 80)]):
        s.index = i
        for y in range(y0 + 4, y1 - 4, 6):
            s.stroke_begin(x0 + 4, y, 255)
            s.stroke_to(x1 - 5, y, 255)
            s.stroke_end()
    s.index = 2
    region = np.zeros(s.image.shape[:2], bool)
    region[:80, :80] = True
    s.mark_negative(region)
    s.save_masks()
    assert (tmp_path / "img0_mask.png").exists()
    assert (tmp_path / "img2_neg.png").exists()
    assert not (tmp_path / "img2_mask.png").exists()

    # undo of the negative mark, then redo it
    s.undo()
    assert not s.negs[2].any()
    s.mark_negative(region)

    # a new session reads the masks back, like --rebuild does
    s2 = gui.PaintSession(tmp_path)
    images, masks, negs = s2.painted()
    assert len(images) == 3
    ref = gui.build_reference("obj", FakeExtractor(), s2)
    assert ref.info["num_negative_patches"] > 0
    assert ref.info["heldout_f1"] is not None
