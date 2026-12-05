#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import threading

import cv2
import numpy as np
import rclpy
from auv_common_lib.ros import get_param
from auv_common_lib import ros
from rclpy.node import Node
import tf2_ros
import message_filters

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from geometry_msgs.msg import TransformStamped
from cv_bridge import CvBridge, CvBridgeError
from tf_transformations import euler_from_quaternion, quaternion_from_euler


class CameraRollStabilizer(Node):
    def __init__(self):
        super().__init__("camera_roll_stabilizer")
        self.get_logger().info("Camera roll stabilizer node starting...")

        self.sync_queue = int(get_param(self, "~sync_queue_size", 10))
        self.sync_slop = float(get_param(self, "~sync_slop", 0.05))  # seconds

        self.recalc_threshold_deg = float(get_param(self, "~recalc_threshold_deg", 0.1))

        self.border_mode = cv2.BORDER_CONSTANT

        self.img_pub = self.create_publisher(Image, "camera/image_corrected", 2)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.bridge = CvBridge()
        self.lock = threading.Lock()  # protect small shared state if needed later

        self.last_dimensions = None  # (w, h)
        self.last_angle_deg = None
        self.M = None  # cached 2x3 rotation matrix

        img_sub = message_filters.Subscriber(
            self, Image, "camera/image_rect_color", qos_profile=1
        )
        odom_sub = message_filters.Subscriber(self, Odometry, "odometry", qos_profile=1)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [img_sub, odom_sub], queue_size=self.sync_queue, slop=self.sync_slop
        )
        self.sync.registerCallback(self.synced_callback)

    def synced_callback(self, img_msg: Image, odom_msg: Odometry):
        q = [
            odom_msg.pose.pose.orientation.x,
            odom_msg.pose.pose.orientation.y,
            odom_msg.pose.pose.orientation.z,
            odom_msg.pose.pose.orientation.w,
        ]

        if not self._valid_quat(q):
            self.get_logger().warning(
                "[camera_roll_stabilizer] Received invalid quaternion; skipping frame.",
                throttle_duration_sec=5.0,
            )
            return

        try:
            roll, pitch, yaw = euler_from_quaternion(q)
        except Exception as e:
            self.get_logger().warning(
                "[camera_roll_stabilizer] Euler conversion failed: %s" % (str(e),),
                throttle_duration_sec=5.0,
            )
            return

        correction_rad = -roll
        correction_deg = math.degrees(correction_rad)

        self._broadcast_stabilized_tf(img_msg.header.stamp, correction_rad)

        try:
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            self.get_logger().warning(
                "[camera_roll_stabilizer] CvBridge decode failed: %s" % (str(e),),
                throttle_duration_sec=5.0,
            )
            return

        (h, w) = cv_image.shape[:2]
        center = (w // 2, h // 2)

        if (
            self.M is None
            or self.last_dimensions != (w, h)
            or self.last_angle_deg is None
            or abs(self.last_angle_deg - correction_deg) > self.recalc_threshold_deg
        ):
            self.M = cv2.getRotationMatrix2D(center, correction_deg, 1.0)
            self.last_angle_deg = correction_deg
            self.last_dimensions = (w, h)

        rotated = cv2.warpAffine(
            cv_image,
            self.M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=self.border_mode,
        )

        try:
            out_msg = self.bridge.cv2_to_imgmsg(rotated, encoding="bgr8")
            out_msg.header = img_msg.header
            self.img_pub.publish(out_msg)
        except CvBridgeError as e:
            self.get_logger().warning(
                "[camera_roll_stabilizer] CvBridge encode failed: %s" % (str(e),),
                throttle_duration_sec=5.0,
            )

    def _broadcast_stabilized_tf(self, stamp, correction_rad: float):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = get_param(
            self, "~camera_optical_frame", "taluy/base_link/front_camera_optical_link"
        )
        t.child_frame_id = get_param(
            self,
            "~camera_optical_frame_stabilized",
            "taluy/base_link/front_camera_optical_link_stabilized",
        )

        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0

        q_rot = quaternion_from_euler(0.0, 0.0, correction_rad)
        t.transform.rotation.x = q_rot[0]
        t.transform.rotation.y = q_rot[1]
        t.transform.rotation.z = q_rot[2]
        t.transform.rotation.w = q_rot[3]

        self.tf_broadcaster.sendTransform(t)

    @staticmethod
    def _valid_quat(q):
        if any((x != x) for x in q):  # NaN check
            return False
        norm = math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
        return 0.5 < norm < 2.0  # loose sanity bounds


def main():
    ros.init()
    node = CameraRollStabilizer()
    node.get_logger().info("Camera roll stabilizer node is up.")
    ros.spin(node)


if __name__ == "__main__":
    main()
