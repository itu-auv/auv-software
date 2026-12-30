#!/usr/bin/env python3
"""Paint an object on a few photos and save its DINO reference.

    ros2 run auv_vision dino_reference_gui.py --name torpedo_map --images ~/ref_photos
    ros2 run auv_vision dino_reference_gui.py --name torpedo_map \
        --topic /taluy/cameras/cam_front/image_corrected      # grab frames live
    ros2 run auv_vision dino_reference_gui.py --name torpedo_map \
        --images ~/ref_photos --rebuild                       # no window

Paint mode:  left drag = paint the object, right drag = erase.
Test mode (t): the match on this image is shown; left click a wrong region
to mark it as "not the object" (blue), the test runs again.
Keys:
    ] / [   bigger / smaller brush       n / p   next / previous image
    c       clear this image             u       undo
    t       test mode on / off           s       save reference
    g       grab a frame (--topic mode)  h       show / hide help
    q / Esc save masks and quit
Masks are kept next to the images (<image>_mask.png, <image>_neg.png), so a
session can be continued later, and --rebuild remakes the reference from
them (e.g. with another --model) without opening a window. The reference is
written to --out (default config/dino_references/<name>.npz of this package,
in the source tree).
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dino.features import DEFAULT_MODEL  # noqa: E402
from dino.matcher import ReferenceMatcher, draw_overlay  # noqa: E402
from dino.reference import DinoReference  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
WINDOW = "DINO reference"
HELP = [
    "paint: left drag   erase: right drag   test mode: click a wrong match",
    "] [: brush size   n p: next/prev   c: clear   u: undo",
    "t: test mode   s: save reference   g: grab frame   h: help   q: quit",
]
PAINT_COLOR = np.array([0, 0, 255])  # red: object
NEG_COLOR = np.array([255, 128, 0])  # blue: not the object


def mask_path(image_path):
    return image_path.with_name(image_path.stem + "_mask.png")


def neg_path(image_path):
    return image_path.with_name(image_path.stem + "_neg.png")


def list_images(folder):
    return sorted(
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower() in IMAGE_EXTS and not p.stem.endswith(("_mask", "_neg"))
    )


def tint(view, region, color, alpha=0.5):
    view[region] = (view[region] * (1 - alpha) + color * alpha).astype(np.uint8)


class PaintSession:
    """Images, their masks and the painting state. No window code here."""

    def __init__(self, image_dir, brush=15):
        self.image_dir = Path(image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.paths = list_images(self.image_dir)
        self.images = [cv2.imread(str(p)) for p in self.paths]
        self.masks = [
            self._load(mask_path(p), im) for p, im in zip(self.paths, self.images)
        ]
        self.negs = [
            self._load(neg_path(p), im) for p, im in zip(self.paths, self.images)
        ]
        self.index = 0
        self.brush = brush
        self.undo_stack = []
        self.last_point = None

    @staticmethod
    def _load(path, image):
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != image.shape[:2]:
            return np.zeros(image.shape[:2], np.uint8)
        return m

    def add_image(self, bgr):
        name = time.strftime("frame_%Y%m%d_%H%M%S") + f"_{len(self.paths):03d}.png"
        path = self.image_dir / name
        cv2.imwrite(str(path), bgr)
        self.paths.append(path)
        self.images.append(bgr)
        self.masks.append(np.zeros(bgr.shape[:2], np.uint8))
        self.negs.append(np.zeros(bgr.shape[:2], np.uint8))
        self.index = len(self.paths) - 1

    @property
    def image(self):
        return self.images[self.index]

    @property
    def mask(self):
        return self.masks[self.index]

    @property
    def neg(self):
        return self.negs[self.index]

    def _push_undo(self):
        self.undo_stack.append((self.index, self.mask.copy(), self.neg.copy()))
        self.undo_stack = self.undo_stack[-30:]

    def stroke_begin(self, x, y, value):
        self._push_undo()
        self.last_point = (x, y)
        self.stroke_to(x, y, value)

    def stroke_to(self, x, y, value):
        p0 = self.last_point or (x, y)
        cv2.line(self.mask, p0, (x, y), int(value), thickness=2 * self.brush + 1)
        cv2.circle(self.mask, (x, y), self.brush, int(value), -1)
        if value:  # painting the object removes a negative mark there
            cv2.line(self.neg, p0, (x, y), 0, thickness=2 * self.brush + 1)
            cv2.circle(self.neg, (x, y), self.brush, 0, -1)
        self.last_point = (x, y)

    def stroke_end(self):
        self.last_point = None

    def mark_negative(self, region):
        """region: bool array of the current image, marked as 'not the object'."""
        self._push_undo()
        self.neg[region] = 255
        self.mask[region] = 0

    def undo(self):
        if self.undo_stack:
            idx, m, n = self.undo_stack.pop()
            self.masks[idx] = m
            self.negs[idx] = n
            self.index = idx

    def clear(self):
        self._push_undo()
        self.mask[:] = 0
        self.neg[:] = 0

    def step(self, delta):
        if self.paths:
            self.index = (self.index + delta) % len(self.paths)

    def save_masks(self):
        for p, m, n in zip(self.paths, self.masks, self.negs):
            for path, arr in ((mask_path(p), m), (neg_path(p), n)):
                if arr.any():
                    cv2.imwrite(str(path), arr)
                elif path.exists():
                    path.unlink()

    def painted(self):
        """(images, masks, negs) of images with an object or negative mark."""
        rows = [
            (i, m, n)
            for i, m, n in zip(self.images, self.masks, self.negs)
            if m.any() or n.any()
        ]
        return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def build_reference(name, extractor, session):
    images, masks, negs = session.painted()
    if not any(m.any() for m in masks):
        raise ValueError("paint the object on at least one image first")
    return DinoReference.build(name, extractor, images, masks, negs)


def describe(ref):
    info = ref.info
    held = info.get("heldout_f1")
    held_txt = f"held-out F1 {held:.2f}" if held is not None else "held-out F1 n/a"
    return (
        f"{info['num_images']} images, {info['num_fg_patches']} object / "
        f"{info['num_negative_patches']} marked patches, {held_txt}, "
        f"threshold {ref.threshold:.3f}"
    )


def make_extractor(args):
    from dino.features import DinoFeatureExtractor

    return DinoFeatureExtractor(
        args.model, device=args.device, input_long_side=args.long_side
    )


class TopicGrabber:
    """Keeps the latest frame of a ROS image topic (only with --topic)."""

    def __init__(self, topic, use_sim_time=False):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from sensor_msgs.msg import Image

        rclpy.init()
        self.node = Node("dino_reference_gui")
        if use_sim_time:
            self.node.set_parameters([Parameter("use_sim_time", value=True)])
        self.bridge = CvBridge()
        self.latest = None
        self.node.create_subscription(Image, topic, self._cb, 1)
        self.thread = threading.Thread(
            target=rclpy.spin, args=(self.node,), daemon=True
        )
        self.thread.start()

    def _cb(self, msg):
        self.latest = msg

    def grab(self):
        if self.latest is None:
            return None
        return self.bridge.imgmsg_to_cv2(self.latest, desired_encoding="bgr8")


class ReferenceGui:
    def __init__(self, args):
        self.args = args
        self.session = PaintSession(args.images, brush=args.brush)
        self.grabber = (
            TopicGrabber(args.topic, args.use_sim_time) if args.topic else None
        )
        self.extractor = None
        self.test_segments = None  # set while in test mode
        self.show_help = True
        self.message = ""
        self.scale = 1.0
        self.button = None

    # ------------------------------------------------------------ helpers
    def get_extractor(self):
        if self.extractor is None:
            self.set_message(f"loading {self.args.model} ...", draw=True)
            self.extractor = make_extractor(self.args)
        return self.extractor

    def set_message(self, text, draw=False):
        self.message = text
        print(text)
        if draw:
            self.draw()
            cv2.waitKey(1)

    def build_reference(self):
        try:
            return build_reference(self.args.name, self.get_extractor(), self.session)
        except ValueError as e:
            self.set_message(str(e))
            return None

    # ------------------------------------------------------------ actions
    def test(self):
        ref = self.build_reference()
        if ref is None:
            self.test_segments = None
            return
        matcher = ReferenceMatcher([ref])
        feats = self.extractor.extract(self.session.image)
        self.test_segments = matcher.segment(feats, self.session.image.shape)
        self.set_message(
            f"test: {len(self.test_segments)} region(s) | {describe(ref)} | "
            "click a wrong region to mark it"
        )

    def leave_test(self):
        self.test_segments = None

    def mark_at(self, x, y):
        """Test mode click: mark the matched region under (x, y) as negative."""
        for seg in self.test_segments or []:
            if seg.mask[y, x]:
                self.session.mark_negative(seg.mask > 0)
                self.set_message("marked as not the object, testing again ...", True)
                self.test()
                return
        self.set_message("no matched region there")

    def save(self):
        self.session.save_masks()
        ref = self.build_reference()
        if ref is None:
            return
        path = ref.save(self.args.out)
        self.set_message(f"saved {path} ({describe(ref)})")

    def grab(self):
        if self.grabber is None:
            self.set_message("start with --topic to grab frames from a camera")
            return
        frame = self.grabber.grab()
        if frame is None:
            self.set_message("no image received on the topic yet")
            return
        self.session.add_image(frame)
        self.leave_test()
        self.set_message(f"grabbed frame {len(self.session.paths)}")

    # ------------------------------------------------------------ window
    def on_mouse(self, event, x, y, flags, _):
        if not self.session.paths:
            return
        h, w = self.session.image.shape[:2]
        ix = int(np.clip(x / self.scale, 0, w - 1))
        iy = int(np.clip(y / self.scale, 0, h - 1))
        if self.test_segments is not None:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.mark_at(ix, iy)
            return
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.button = 255 if event == cv2.EVENT_LBUTTONDOWN else 0
            self.session.stroke_begin(ix, iy, self.button)
        elif event == cv2.EVENT_MOUSEMOVE and self.button is not None:
            self.session.stroke_to(ix, iy, self.button)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.button = None
            self.session.stroke_end()

    def render(self):
        s = self.session
        if not s.paths:
            canvas = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(
                canvas,
                "no images: press g to grab from --topic",
                (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            self.scale = 1.0
            return canvas
        if self.test_segments is not None:
            view = draw_overlay(s.image, self.test_segments)
        else:
            view = s.image.copy()
            tint(view, s.mask > 0, PAINT_COLOR)
            contours, _ = cv2.findContours(
                s.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(view, contours, -1, (0, 0, 255), 1)
        tint(view, s.neg > 0, NEG_COLOR, 0.4)
        h, w = view.shape[:2]
        self.scale = min(1.0, self.args.max_width / w, self.args.max_height / h)
        if self.scale != 1.0:
            view = cv2.resize(view, (int(w * self.scale), int(h * self.scale)))
        bar = np.full(
            (24 + (18 * len(HELP) if self.show_help else 0), view.shape[1], 3),
            30,
            np.uint8,
        )
        mode = "TEST" if self.test_segments is not None else "PAINT"
        status = (
            f"{mode} | {self.args.name} | image {s.index + 1}/{len(s.paths)} "
            f"{s.paths[s.index].name} | brush {s.brush}px | "
            f"painted {sum(m.any() for m in s.masks)}"
        )
        cv2.putText(
            bar,
            status,
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if self.show_help:
            for i, line in enumerate(HELP):
                cv2.putText(
                    bar,
                    line,
                    (6, 34 + 18 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 220, 255),
                    1,
                    cv2.LINE_AA,
                )
        msg = np.full((22, view.shape[1], 3), 30, np.uint8)
        cv2.putText(
            msg,
            self.message[:130],
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (120, 255, 120),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([bar, view, msg])

    def draw(self):
        cv2.imshow(WINDOW, self.render())

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        if not self.session.paths and not self.grabber:
            self.set_message(f"no images in {self.args.images}")
        while True:
            self.draw()
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                self.session.save_masks()
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.session.save_masks()
                break
            s = self.session
            if key == ord("]"):
                s.brush = min(200, s.brush + 3)
            elif key == ord("["):
                s.brush = max(1, s.brush - 3)
            elif key in (ord("n"), ord("p")):
                s.step(1 if key == ord("n") else -1)
                self.leave_test()
            elif key == ord("c") and s.paths:
                s.clear()
                self.leave_test()
            elif key == ord("u"):
                s.undo()
                if self.test_segments is not None:
                    self.test()
            elif key == ord("g"):
                self.grab()
            elif key == ord("t") and s.paths:
                if self.test_segments is not None:
                    self.leave_test()
                else:
                    self.test()
            elif key == ord("s"):
                self.save()
            elif key == ord("h"):
                self.show_help = not self.show_help
        cv2.destroyAllWindows()


def rebuild(args):
    """Remake the reference from saved masks, without a window."""
    session = PaintSession(args.images)
    if not any(m.any() for m in session.masks):
        raise ValueError(f"no painted masks (*_mask.png) in {args.images}")
    print(f"{len(session.paths)} images in {args.images}, loading {args.model} ...")
    ref = build_reference(args.name, make_extractor(args), session)
    path = ref.save(args.out)
    print(f"saved {path} ({describe(ref)})")
    return ref


def default_out(name):
    """Source-tree config/dino_references when run from the repo, else cwd."""
    here = Path(__file__).resolve().parent
    src_cfg = here.parent / "config" / "dino_references"
    base = src_cfg if (here.parent / "package.xml").exists() else Path.cwd()
    return base / f"{name}.npz"


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True, help="object name, e.g. torpedo_map")
    p.add_argument(
        "--images",
        default=None,
        help="folder with reference photos (default ./dino_ref_<name>)",
    )
    p.add_argument("--topic", default=None, help="camera topic to grab frames from")
    p.add_argument("--out", default=None, help="reference file (.npz)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--device", default=None, help="cuda, mps or cpu (default: best available)"
    )
    p.add_argument(
        "--long-side", type=int, default=448, help="model input long side in pixels"
    )
    p.add_argument("--brush", type=int, default=15)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--max-height", type=int, default=800)
    p.add_argument("--use-sim-time", action="store_true")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="build the reference from the saved masks and exit (no window)",
    )
    args, _ = p.parse_known_args()  # ignore ros2 run's --ros-args
    args.images = Path(args.images or f"dino_ref_{args.name}").expanduser()
    args.out = Path(args.out).expanduser() if args.out else default_out(args.name)
    if args.rebuild:
        try:
            rebuild(args)
        except ValueError as e:
            sys.exit(f"error: {e}")
        return
    ReferenceGui(args).run()


if __name__ == "__main__":
    main()
