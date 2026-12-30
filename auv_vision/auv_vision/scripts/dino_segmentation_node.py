#!/usr/bin/env python3
"""Live segmentation by comparing DINOv3 features with saved references.

Every frame is passed through DINOv3; its patch features are compared with
the reference of each object (made with dino_reference_gui.py) and the
matching regions are published as a ultralytics_ros/YoloResult, the same
message the YOLO trackers publish. So camera_detection_node and its
handlers can use it without changes: point a camera's yolo_topic at it.

Interface (inside the node's namespace):
    sub  image_raw                     sensor_msgs/Image (remap to the camera)
    pub  result                        ultralytics_ros/YoloResult (bbox + mask per region)
    pub  result_image/compressed       sensor_msgs/CompressedImage (debug overlay)
    srv  ~/enable                      std_srvs/SetBool (like the YOLO trackers)
    pub  ~/enabled                     std_msgs/Bool, latched
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from auv_common_lib import ros
from auv_common_lib.ros import Rate, get_param, latched_qos
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from ultralytics_ros.msg import YoloResult
from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dino.features import DinoFeatureExtractor  # noqa: E402
from dino.matcher import ReferenceMatcher, draw_overlay  # noqa: E402
from dino.reference import DinoReference  # noqa: E402


class DinoSegmentationNode(Node):
    def __init__(self):
        super().__init__("dino_segmentation_node")
        self.bridge = CvBridge()

        default_dir = (
            Path(get_package_share_directory("auv_vision"))
            / "config"
            / "dino_references"
        )
        reference_dir = Path(
            get_param(self, "~reference_dir", str(default_dir))
        ).expanduser()
        objects = list(get_param(self, "~objects", ["torpedo_map"]))
        class_ids = list(get_param(self, "~class_ids", list(range(len(objects)))))
        self.rate_hz = float(get_param(self, "~rate", 10.0))
        self.enabled = bool(get_param(self, "~enabled", False))
        self.publish_debug_image = bool(get_param(self, "~publish_debug_image", True))
        model_override = str(get_param(self, "~model", ""))
        device = str(get_param(self, "~device", "")) or None

        references = []
        for name in objects:
            path = (
                Path(name) if name.endswith(".npz") else reference_dir / f"{name}.npz"
            )
            if not path.exists():
                raise FileNotFoundError(
                    f"[DINO] reference not found: {path} "
                    f"(make it with: ros2 run auv_vision dino_reference_gui.py --name {name})"
                )
            references.append(DinoReference.load(path))
            self.get_logger().info(
                f"[DINO] loaded reference {path} ({references[-1].info})"
            )

        self.matcher = ReferenceMatcher(
            references,
            class_ids=[int(c) for c in class_ids],
            threshold_offset=float(get_param(self, "~threshold_offset", 0.0)),
            min_area_ratio=float(get_param(self, "~min_area_ratio", 0.004)),
        )
        model = model_override or self.matcher.model_name
        if model_override and model_override != self.matcher.model_name:
            # e.g. a local copy of the same weights on the vehicle
            self.get_logger().warning(
                f"[DINO] model {model_override} overrides {self.matcher.model_name} "
                "from the references; they must be the same weights"
            )
        self.get_logger().info(f"[DINO] loading {model} ...")
        self.extractor = DinoFeatureExtractor(
            model, device=device, input_long_side=references[0].input_long_side
        )
        self.get_logger().info(
            f"[DINO] ready on {self.extractor.device}: objects {objects}, "
            f"class ids {class_ids}, rate {self.rate_hz} Hz"
        )

        self.latest_image = None
        self.create_subscription(Image, "image_raw", self._image_cb, 1)
        self.result_pub = self.create_publisher(YoloResult, "result", 1)
        self.debug_pub = self.create_publisher(
            CompressedImage, "result_image/compressed", 1
        )
        self.enabled_pub = self.create_publisher(Bool, "~/enabled", latched_qos())
        self.create_service(SetBool, "~/enable", self._enable_cb)
        self._publish_enabled()

    # ------------------------------------------------------------ ros
    def _publish_enabled(self):
        self.enabled_pub.publish(Bool(data=self.enabled))

    def _enable_cb(self, req, response):
        self.enabled = bool(req.data)
        self._publish_enabled()
        response.success = True
        response.message = "DINO segmentation " + (
            "enabled" if self.enabled else "disabled"
        )
        self.get_logger().info(response.message)
        return response

    def _image_cb(self, msg):
        self.latest_image = msg

    # ------------------------------------------------------------ work
    def build_result(self, header, segments):
        result = YoloResult()
        result.header = header
        result.detections.header = header
        for seg in segments:
            det = Detection2D()
            det.header = header
            cx, cy, w, h = seg.bbox
            det.bbox.center.position.x = float(cx)
            det.bbox.center.position.y = float(cy)
            det.bbox.size_x = float(w)
            det.bbox.size_y = float(h)
            hyp = ObjectHypothesisWithPose()
            # same convention as the YOLO trackers: integer id as a string
            hyp.hypothesis.class_id = str(seg.class_id)
            hyp.hypothesis.score = float(seg.score)
            det.results.append(hyp)
            result.detections.detections.append(det)

            mask_msg = self.bridge.cv2_to_imgmsg(seg.mask, encoding="mono8")
            mask_msg.header.stamp = header.stamp
            mask_msg.header.frame_id = str(seg.class_id)  # read by segment handler
            result.masks.append(mask_msg)
        return result

    def process(self, msg):
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        features = self.extractor.extract(image)
        segments = self.matcher.segment(features, image.shape)
        self.result_pub.publish(self.build_result(msg.header, segments))
        if self.publish_debug_image and self.debug_pub.get_subscription_count() > 0:
            debug = self.bridge.cv2_to_compressed_imgmsg(
                draw_overlay(image, segments), dst_format="jpg"
            )
            debug.header = msg.header
            self.debug_pub.publish(debug)
        return segments

    def run(self):
        rate = Rate(self, self.rate_hz)
        last_stamp = None
        while rclpy.ok():
            msg = self.latest_image
            if self.enabled and msg is not None and msg.header.stamp != last_stamp:
                last_stamp = msg.header.stamp
                t0 = time.perf_counter()
                try:
                    segments = self.process(msg)
                    self.get_logger().debug(
                        f"[DINO] {len(segments)} region(s) in {(time.perf_counter() - t0) * 1000:.0f} ms"
                    )
                except Exception as e:
                    self.get_logger().error(
                        f"[DINO] frame failed: {e}", throttle_duration_sec=5.0
                    )
            rate.sleep()


def main():
    ros.init()
    node = DinoSegmentationNode()
    ros.spin(node, node.run)


if __name__ == "__main__":
    main()
