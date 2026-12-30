#!/usr/bin/env python3

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
import tf2_ros
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from nav_msgs.msg import Odometry
import numpy as np
import message_filters
from types import SimpleNamespace
import tf_transformations


class DvlToOdom(Node):
    def __init__(self):
        super().__init__("dvl_to_odom_node")

        self.enabled = self.declare_parameter("enabled", True).value
        self.enable_service = self.create_service(
            SetBool, "dvl_to_odom_node/enable", self.enable_cb
        )

        self.namespace = self.declare_parameter("namespace", "taluy").value
        self.base_frame = self.declare_parameter(
            "base_frame", f"{self.namespace}/base_link"
        ).value
        self.dvl_frame = self.declare_parameter(
            "dvl_frame", f"{self.namespace}/base_link/dvl_link"
        ).value

        self.tf_node = Node("dvl_tf_listener", use_global_arguments=False)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer, self.tf_node, spin_thread=True
        )
        self.dvl_yaw = self.get_dvl_yaw()

        self.linear_x_covariance = self.declare_parameter(
            "sensors.dvl.covariance.linear_x", 0.000015
        ).value
        self.linear_y_covariance = self.declare_parameter(
            "sensors.dvl.covariance.linear_y", 0.000015
        ).value
        self.linear_z_covariance = self.declare_parameter(
            "sensors.dvl.covariance.linear_z", 0.00005
        ).value

        # Subscribers and Publishers
        self.dvl_velocity_subscriber = message_filters.Subscriber(
            self, Twist, "dvl/velocity_raw"
        )
        self.is_valid_subscriber = message_filters.Subscriber(
            self, Bool, "dvl/is_valid"
        )

        self.velocity_arrival_filter = message_filters.SimpleFilter()
        self.valid_arrival_filter = message_filters.SimpleFilter()
        self.dvl_velocity_subscriber.registerCallback(
            lambda msg: self.velocity_arrival_filter.signalMessage(
                SimpleNamespace(
                    header=SimpleNamespace(stamp=self.get_clock().now().to_msg()),
                    message=msg,
                )
            )
        )
        self.is_valid_subscriber.registerCallback(
            lambda msg: self.valid_arrival_filter.signalMessage(
                SimpleNamespace(
                    header=SimpleNamespace(stamp=self.get_clock().now().to_msg()),
                    message=msg,
                )
            )
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.velocity_arrival_filter, self.valid_arrival_filter],
            queue_size=10,
            slop=0.1,
            allow_headerless=True,
        )
        self.sync.registerCallback(
            lambda velocity, valid: self.dvl_callback(velocity.message, valid.message)
        )

        self.odom_publisher = self.create_publisher(Odometry, "odom_dvl", 10)

        # Initialize the odometry message
        self.odom_msg = Odometry()
        self.odom_msg.header.frame_id = "odom"
        self.odom_msg.child_frame_id = self.namespace + "/base_link"

        self.odom_msg.pose.covariance = [0.0] * 36
        self.odom_msg.twist.covariance = [0.0] * 36
        self.odom_msg.twist.covariance[0] = self.linear_x_covariance
        self.odom_msg.twist.covariance[7] = self.linear_y_covariance
        self.odom_msg.twist.covariance[14] = self.linear_z_covariance

        # Logging
        self.get_logger().info(
            "\033[38;5;110mDVL Odometry Calibration data loaded\033[0m:"
        )

        self.get_logger().info(f"\tlinear x covariance: {self.linear_x_covariance}")
        self.get_logger().info(f"\tlinear y covariance: {self.linear_y_covariance}")
        self.get_logger().info(f"\tlinear z covariance: {self.linear_z_covariance}")

        self.is_dvl_enabled = False

    def enable_cb(self, req, response):
        """Service callback to enable/disable DVL->Odom processing"""
        self.enabled = req.data
        state = "enabled" if self.enabled else "disabled"
        self.get_logger().info(f"DVL->Odom node {state} via service call.")
        response.success = True
        response.message = f"DVL->Odom {state}"
        return response

    def get_dvl_yaw(self):
        self.get_logger().info(f"Waiting for TF: {self.base_frame} <- {self.dvl_frame}")
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.dvl_frame, Time(), timeout=Duration(seconds=10.0)
            )
            q = transform.transform.rotation
            rot = (q.x, q.y, q.z, q.w)
            euler = tf_transformations.euler_from_quaternion(rot)
            yaw = euler[2]
            self.get_logger().info(
                f"Loaded {self.dvl_frame} yaw from TF: {yaw} radians"
            )
            return yaw
        except Exception as e:
            self.get_logger().warning(
                f"Could not get TF for {self.dvl_frame} relative to {self.base_frame}: {e}. Falling back to default -45 degrees."
            )
            return np.radians(-45)

    def transform_vector(self, vector):
        theta = self.dvl_yaw
        rotation_matrix = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ]
        )
        return np.dot(rotation_matrix, np.array(vector))

    def dvl_callback(self, velocity_msg, is_valid_msg):
        if not self.enabled:
            return

        self.is_dvl_enabled = True
        current_time = self.get_clock().now()

        if is_valid_msg.data:
            rotated_vector = self.transform_vector(
                [velocity_msg.linear.x, velocity_msg.linear.y, velocity_msg.linear.z]
            )
            velocity_msg.linear.x = rotated_vector[0]
            velocity_msg.linear.y = rotated_vector[1]
            velocity_msg.linear.z = rotated_vector[2]

            self.odom_msg.header.stamp = current_time.to_msg()
            self.odom_msg.twist.twist = velocity_msg

            # Publish the odometry message
            self.odom_publisher.publish(self.odom_msg)

    def run(self):
        def publish_initial():
            if not self.is_dvl_enabled:
                self.odom_msg.header.stamp = self.get_clock().now().to_msg()
                self.odom_msg.twist.twist = Twist()
                self.odom_publisher.publish(self.odom_msg)

        self.timer = self.create_timer(0.05, publish_initial)
        rclpy.spin(self)


def main():
    rclpy.init()
    dvl_to_odom = DvlToOdom()
    try:
        dvl_to_odom.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        dvl_to_odom.tf_listener.unregister()
        dvl_to_odom.tf_node.destroy_node()
        dvl_to_odom.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
