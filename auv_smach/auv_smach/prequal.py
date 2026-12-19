import math

import smach
from geometry_msgs.msg import TransformStamped
from tf_transformations import quaternion_from_euler

from auv_common_lib.ros import get_node, service_client
from auv_msgs.srv import SetObjectTransform
from auv_smach.common import (
    AlignFrame,
    CancelAlignControllerState,
    CheckForTransformState,
    SetDepthState,
)
from auv_smach.tf_utils import get_base_link


class SetFrameState(smach.State):
    def __init__(self, frame_name, x=0.0, y=0.0, z=0.0, yaw=0.0):
        super().__init__(outcomes=["succeeded", "preempted", "aborted"])
        self.frame_name = frame_name
        self.x = x
        self.y = y
        self.z = z
        self.yaw = yaw
        self.source_frame = get_base_link()
        self.service = service_client(
            get_node(), SetObjectTransform, "set_object_transform"
        )

    def execute(self, userdata):
        if self.preempt_requested():
            self.service_preempt()
            return "preempted"

        quaternion = quaternion_from_euler(0.0, 0.0, self.yaw)
        transform = TransformStamped()
        transform.header.stamp = get_node().get_clock().now().to_msg()
        transform.header.frame_id = self.source_frame
        transform.child_frame_id = self.frame_name
        transform.transform.translation.x = self.x
        transform.transform.translation.y = self.y
        transform.transform.translation.z = self.z
        transform.transform.rotation.x = quaternion[0]
        transform.transform.rotation.y = quaternion[1]
        transform.transform.rotation.z = quaternion[2]
        transform.transform.rotation.w = quaternion[3]

        request = SetObjectTransform.Request()
        request.transform = transform

        try:
            self.service.wait_for_service(timeout=5.0)
            response = self.service(request)
        except Exception as e:
            get_node().get_logger().error(f"SetFrameState {self.frame_name}: {e}")
            return "aborted"

        if not response.success:
            get_node().get_logger().error(
                f"SetFrameState {self.frame_name}: {response.message}"
            )
            return "aborted"

        get_node().get_logger().info(
            f"SetFrameState: {self.frame_name} at x={self.x:.2f}m, yaw={math.degrees(self.yaw):.1f}deg"
        )
        return "succeeded"


class SauvcPrequalState(smach.StateMachine):
    def __init__(
        self,
        depth=-0.9,
        distance=5.0,
        linear_velocity=0.25,
        angular_velocity=0.3,
        turn_bias=0.03,
    ):
        super().__init__(outcomes=["succeeded", "preempted", "aborted"])

        base_link = get_base_link()
        out_frame = "prequal_out_link"
        turn_frame = "prequal_turn_link"
        home_frame = "prequal_home_link"

        def align(target_frame, timeout):
            return AlignFrame(
                source_frame=base_link,
                target_frame=target_frame,
                dist_threshold=0.2,
                yaw_threshold=0.15,
                timeout=timeout,
                confirm_duration=1.0,
                max_linear_velocity=linear_velocity,
                max_angular_velocity=angular_velocity,
            )

        with self:
            smach.StateMachine.add(
                "DIVE",
                SetDepthState(depth=depth, timeout=30.0),
                transitions={
                    "succeeded": "SET_OUT_FRAME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "SET_OUT_FRAME",
                SetFrameState(out_frame, x=distance),
                transitions={
                    "succeeded": "SET_HOME_FRAME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "SET_HOME_FRAME",
                SetFrameState(home_frame, yaw=-math.pi),
                transitions={
                    "succeeded": "WAIT_OUT_FRAME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "WAIT_OUT_FRAME",
                CheckForTransformState(
                    source_frame=base_link, target_frame=out_frame, timeout=10.0
                ),
                transitions={
                    "succeeded": "ALIGN_OUT",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "ALIGN_OUT",
                align(out_frame, timeout=120.0),
                transitions={
                    "succeeded": "SET_TURN_FRAME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "SET_TURN_FRAME",
                SetFrameState(turn_frame, yaw=-(math.pi - turn_bias)),
                transitions={
                    "succeeded": "WAIT_TURN_FRAME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "WAIT_TURN_FRAME",
                CheckForTransformState(
                    source_frame=base_link, target_frame=turn_frame, timeout=10.0
                ),
                transitions={
                    "succeeded": "ALIGN_TURN",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "ALIGN_TURN",
                align(turn_frame, timeout=60.0),
                transitions={
                    "succeeded": "ALIGN_HOME",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "ALIGN_HOME",
                align(home_frame, timeout=120.0),
                transitions={
                    "succeeded": "CANCEL_ALIGN_CONTROLLER",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
            smach.StateMachine.add(
                "CANCEL_ALIGN_CONTROLLER",
                CancelAlignControllerState(),
                transitions={
                    "succeeded": "succeeded",
                    "preempted": "preempted",
                    "aborted": "aborted",
                },
            )
