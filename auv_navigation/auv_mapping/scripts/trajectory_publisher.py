#!/usr/bin/env python3

import json
import math
import numpy as np
import threading

import tf2_ros
import tf_transformations

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import TransformStamped
from std_srvs.srv import SetBool
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from auv_msgs.srv import SetTrajectoryConfig
from auv_msgs.srv import SetObjectTransform
from auv_common_lib.ros import service_client, Rate
from auv_common_lib import ros
from auv_common_lib.reconfigure import Client as DynamicReconfigureClient
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from rclpy.time import Time
from rclpy.duration import Duration

import numpy as np 

import time 
import os
from ament_index_python.packages import get_package_share_directory

    
#check json file for syntax and types
def validate_config(config):

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")

    required_keys = [
        "schema_version",
        "world_frame",
        "robot_frame",
        "groups"
    ]

    #checking first layer
    for key in required_keys:

        if key not in config:
            raise ValueError(f"Missing required key: {key}")

    validate_frame_fields(
        config,
        ["world_frame", "robot_frame"]
    )
    if config["schema_version"] != 1:
        raise ValueError("Unsupported schema version")

    if not isinstance(config["groups"], dict):
        raise ValueError("Groups must be a dictionary")

    #checking each task's items
    for group_name, group in config["groups"].items():

        if not isinstance(group, dict):
            raise ValueError(f"{group_name} must be a dictionary")

        if "rate_hz" not in group:
            raise ValueError(f"Missing rate_hz in {group_name}")

        if "generators" not in group:
            raise ValueError(f"Missing generators in {group_name}")

        rate = group["rate_hz"]

        if  type(rate) not in (int, float):
            raise ValueError(f"Invalid rate type in {group_name}")

        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid rate in {group_name}")

        if not isinstance(group["generators"], dict):
            raise ValueError(f"Invalid generators in {group_name}")
        
        for generator_name, generator in group["generators"].items():

            validate_generator(generator, generator_name)


#checking generator syntax and type in json
def validate_generator(generator, generator_name):

    if not isinstance(generator, dict):
        raise ValueError(f"{generator_name} must be a dictionary")

    required_keys = [
        "type",
        "inputs",
        "outputs",
        "params"
    ]

    for key in required_keys:

        if key not in generator:
            raise ValueError(f"Missing {key} in {generator_name}")

    supported_types = [
        "fixed_offset",
        "robot_relative",
        "gate_trajectory",
        "midpoint",
        "cross_pattern",
        "pose_components"
    ]    

    if generator["type"] not in supported_types:
        raise ValueError(f"Unsupported type in {generator_name}")

    for key in ["inputs", "outputs", "params"]:

        if not isinstance(generator[key], dict):
            raise ValueError(f"Invalid {key} in {generator_name}")


    generator_type = generator["type"]
    params = generator["params"]

    if generator_type in ("fixed_offset", "robot_relative"):

        if "offset_m" not in params:
            raise ValueError("Missing offset_m")

        if "rotation_rad" not in params:
            raise ValueError("Missing rotation_rad")

        validate_numeric_fields(
            params["offset_m"],
            ["x", "y", "z"]
        )

        validate_numeric_fields(
            params["rotation_rad"],
            ["roll", "pitch", "yaw"]
        )

        if generator_type == "fixed_offset":

            orientation_mode = params.get("orientation_mode", "full")

            if orientation_mode not in (
                "full",
                "yaw_only",
                "wall_reference"
            ):
                raise ValueError("Invalid orientation mode")

            if "orientation_reference" in generator["inputs"]:

                validate_frame_fields(
                    generator["inputs"],
                    ["orientation_reference"]
                )

                if orientation_mode == "wall_reference":
                    raise ValueError(
                        "orientation_reference cannot be used with wall_reference"
                    )

        if generator_type == "robot_relative":

            if params.get("z_source") not in ("robot", "reference"):
                raise ValueError("Invalid z_source")


            
        validate_frame_fields(
            generator["inputs"],
            ["reference"]
        )

        validate_frame_fields(
            generator["outputs"],
            ["frame"]
        )

    elif generator_type == "gate_trajectory":

        validate_frame_fields(
            generator["inputs"],
            ["survey_repair", "search_rescue"]
        )

        validate_frame_fields(
            generator["outputs"],
            ["entrance", "exit", "middle"]
        )

        validate_numeric_fields(
            params,
            [
                "entrance_offset_m",
                "exit_offset_m",
                "z_down_offset_m",
                "parallel_shift_offset_m",
                "fallback_entrance_offset_m",
                "fallback_exit_offset_m",
                "min_gate_separation_m",
                "max_gate_separation_m",
                "min_vector_length_m"
            ]
        )

        if params.get("default_role") not in (
            "survey_repair", "search_rescue"
        ):
            raise ValueError("Invalid default_role")

        if params["min_gate_separation_m"] < 0:
            raise ValueError("Invalid minimum separation")

        if params["max_gate_separation_m"] <= params["min_gate_separation_m"]:
            raise ValueError("Invalid maximum separation")

        if params["min_vector_length_m"] <= 0:
            raise ValueError("Invalid minimum vector length")
    
    elif generator_type == "midpoint":

        validate_frame_fields(
            generator["inputs"],
            ["first", "second"]
        )

        if "fallback" in generator["inputs"]:
            validate_frame_fields(
                generator["inputs"],
                ["fallback"]
            )

        validate_frame_fields(
            generator["outputs"],
            ["frame"]
        )

        validate_numeric_fields(
            params,
            [
                "yaw_offset_rad",
                "min_xy_distance_m"
            ]
        )

        if params["min_xy_distance_m"] <= 0:
            raise ValueError("Invalid minimum XY distance")
    
    elif generator_type == "cross_pattern":

        validate_frame_fields(
            generator["inputs"],
            ["center", "orientation_reference"]
        )

        if "fallback_center" in generator["inputs"]:

            validate_frame_fields(
                generator["inputs"],
                ["fallback_center"]
            )

        validate_frame_fields(
            generator["outputs"],
            ["front", "back", "left", "right"]
        )

        validate_numeric_fields(
            params,
            ["distance_m", "fallback_yaw_rad"]
        )

        if params["distance_m"] <= 0:
            raise ValueError("Invalid search distance")

    
    elif generator_type == "pose_components":

        validate_frame_fields(
            generator["inputs"],
            [
                "position",
                "z_reference",
                "orientation_reference"
            ]
        )

        for key in [
            "fallback_z_reference",
            "fallback_orientation_reference"
        ]:

            if key in generator["inputs"]:

                validate_frame_fields(
                    generator["inputs"],
                    [key]
                )

        validate_frame_fields(
            generator["outputs"],
            ["frame"]
        )

        if params.get("orientation_mode") not in (
            "full", "yaw_only"
        ):
            raise ValueError("Invalid orientation mode")
def validate_numeric_fields(data, required_keys):

    if not isinstance(data, dict):
        raise ValueError("Expected a dictionary")

    for key in required_keys:

        if key not in data:
            raise ValueError(f"Missing numeric field: {key}")

        value = data[key]

        if type(value) not in (int, float):
            raise ValueError(f"Invalid numeric type: {key}")

        if not math.isfinite(value):
            raise ValueError(f"Invalid numeric value: {key}")

        
def validate_frame_fields(data,required_keys):

    for key in required_keys:

        if key not in data:
            raise ValueError(f"Missing frame: {key}")

        frame_name = data[key]

        if not isinstance(frame_name, str):
            raise ValueError(f"Invalid frame type: {key}")

        if not frame_name.strip():
            raise ValueError(f"Empty frame name: {key}")


def transform_to_arrays(transform):

    translation = transform.transform.translation
    rotation = transform.transform.rotation

    position = np.array([
        translation.x,
        translation.y,
        translation.z
    ])

    quaternion = np.array([
        rotation.x,
        rotation.y,
        rotation.z,
        rotation.w
    ])

    return position, quaternion

#calculating static position of referenced transform
def calculate_fixed_offset(
    reference_transform,
    params,
    orientation_quaternion=None
):

    position, quaternion = transform_to_arrays(
        reference_transform
    )

    if orientation_quaternion is not None:

        quaternion = orientation_quaternion

    if params.get("orientation_mode", "full") == "yaw_only":

        _, _, yaw = tf_transformations.euler_from_quaternion(
            quaternion
        )

        quaternion = tf_transformations.quaternion_from_euler(
            0.0, 0.0, yaw
        )

    offset = np.array([
        params["offset_m"]["x"],
        params["offset_m"]["y"],
        params["offset_m"]["z"]
    ])

    rotation_matrix = tf_transformations.quaternion_matrix(
        quaternion
    )[:3, :3]

    new_position = position + rotation_matrix @ offset

    offset_quaternion = tf_transformations.quaternion_from_euler(
        params["rotation_rad"]["roll"],
        params["rotation_rad"]["pitch"],
        params["rotation_rad"]["yaw"]
    )

    new_quaternion = tf_transformations.quaternion_multiply(
        quaternion,
        offset_quaternion
    )

    return new_position, new_quaternion
#calculating relative position of robot to object
def calculate_robot_relative(
    reference_transform,
    robot_transform,
    params
):

    reference_position, _ = transform_to_arrays(
        reference_transform
    )

    robot_position, _ = transform_to_arrays(
        robot_transform
    )

    direction = reference_position[:2] - robot_position[:2]

    distance = np.linalg.norm(direction)

    if distance < 1e-6:
        return None

    unit_direction = direction / distance

    perpendicular = np.array([
        -unit_direction[1],
        unit_direction[0]
    ])

    offset = params["offset_m"]

    new_xy = (
        reference_position[:2]
        + unit_direction * offset["x"]
        + perpendicular * offset["y"]
    )

    if params["z_source"] == "robot":
        z = robot_position[2]
    else:
        z = reference_position[2]

    new_position = np.array([
        new_xy[0],
        new_xy[1],
        z + offset["z"]
    ])

    yaw = math.atan2(
        unit_direction[1],
        unit_direction[0]
    )

    base_quaternion = tf_transformations.quaternion_from_euler(
        0.0, 0.0, yaw
    )

    offset_quaternion = tf_transformations.quaternion_from_euler(
        params["rotation_rad"]["roll"],
        params["rotation_rad"]["pitch"],
        params["rotation_rad"]["yaw"]
    )

    new_quaternion = tf_transformations.quaternion_multiply(
        base_quaternion,
        offset_quaternion
    )

    return new_position, new_quaternion


#calculating middle point of two frame
def calculate_midpoint(
    first_transform,
    second_transform,
    params,
    fallback_transform=None
):
    if first_transform is not None and second_transform is not None:

        first_position, _ = transform_to_arrays(first_transform)
        second_position, _ = transform_to_arrays(second_transform)

        direction = second_position[:2] - first_position[:2]

        distance = np.linalg.norm(direction)

        if distance > params["min_xy_distance_m"]:

            midpoint = (first_position + second_position) / 2.0

            yaw = math.atan2(
                direction[1],
                direction[0]
            )

            yaw += params["yaw_offset_rad"]

            quaternion = tf_transformations.quaternion_from_euler(
                0.0, 0.0, yaw
            )

            return midpoint, quaternion

    if fallback_transform is not None:
        return transform_to_arrays(fallback_transform)

    return None



#calculating 4 different objects positioned to center frame
def calculate_cross_pattern(
    center_transform,
    orientation_transform,
    params,
    fallback_center_transform=None
):

    if center_transform is None:
        center_transform = fallback_center_transform

    if center_transform is None:
        return None

    center_position, _ = transform_to_arrays(
        center_transform
    )

    if orientation_transform is not None:

        _, orientation = transform_to_arrays(
            orientation_transform
        )

        _, _, yaw = tf_transformations.euler_from_quaternion(
            orientation
        )

    else:
        yaw = params["fallback_yaw_rad"]

    distance = params["distance_m"]

    forward = np.array([
        math.cos(yaw),
        math.sin(yaw),
        0.0
    ])

    left = np.array([
        -math.sin(yaw),
        math.cos(yaw),
        0.0
    ])

    offsets = {
        "front": forward * distance,
        "back": -forward * distance,
        "left": left * distance,
        "right": -left * distance
    }

    quaternion = tf_transformations.quaternion_from_euler(
        0.0, 0.0, yaw
    )

    results = {}

    for name, offset in offsets.items():

        position = center_position + offset

        results[name] = (position, quaternion)

    return results


#calculate exit and entrance of gate as fallback if just saw one gate
def calculate_gate_fallback(gate_transform, robot_transform, params):

    if gate_transform is None or robot_transform is None:
        return {}

    gate_position, _ = transform_to_arrays(gate_transform)
    robot_position, _ = transform_to_arrays(robot_transform)

    direction = gate_position[:2] - robot_position[:2]

    length = np.linalg.norm(direction)

    if length < params["min_vector_length_m"]:
        return {}

    direction = direction / length

    entrance_position = gate_position.copy()
    exit_position = gate_position.copy()

    entrance_position[:2] -= (
        direction * params["fallback_entrance_offset_m"]
    )

    exit_position[:2] += (
        direction * params["fallback_exit_offset_m"]
    )

    entrance_position[2] -= params["z_down_offset_m"]
    exit_position[2] -= params["z_down_offset_m"]

    yaw = math.atan2(direction[1], direction[0])

    quaternion = tf_transformations.quaternion_from_euler(
        0, 0, yaw
    )

    return {
        "entrance": (entrance_position, quaternion),
        "exit": (exit_position, quaternion)
    }


#calculate exit and entrance of gate if two gate has seen
def calculate_gate_dual(
    selected_transform,
    other_transform,
    robot_transform,
    params
):

    if robot_transform is None:
        return {}

    selected_position, selected_quaternion = transform_to_arrays(
        selected_transform
    )

    other_position, _ = transform_to_arrays(other_transform)
    robot_position, _ = transform_to_arrays(robot_transform)

    direction = other_position[:2] - selected_position[:2]

    length = np.linalg.norm(direction)

    if length < params["min_vector_length_m"]:
        return {}

    direction = direction / length

    perpendicular = np.array([
        -direction[1],
        direction[0]
    ])

    robot_direction = (
        robot_position[:2] - selected_position[:2]
    )

    dot_product = np.dot(robot_direction, perpendicular)

    entrance_direction = 1.0 if dot_product > 0 else -1.0

    entrance_position = selected_position.copy()
    exit_position = selected_position.copy()

    entrance_position[:2] += (
        entrance_direction
        * perpendicular
        * params["entrance_offset_m"]
    )

    exit_position[:2] -= (
        entrance_direction
        * perpendicular
        * params["exit_offset_m"]
    )

    entrance_position[2] -= params["z_down_offset_m"]
    exit_position[2] -= params["z_down_offset_m"]

    yaw = math.atan2(
        exit_position[1] - entrance_position[1],
        exit_position[0] - entrance_position[0]
    )

    quaternion = tf_transformations.quaternion_from_euler(
        0, 0, yaw
    )

    parallel_offset = params["parallel_shift_offset_m"]

    if abs(parallel_offset) > 1e-6:

        rotation_matrix = tf_transformations.quaternion_matrix(
            selected_quaternion
        )[:3, :3]

        local_direction = rotation_matrix.T @ (
            other_position - selected_position
        )

        if np.linalg.norm(local_direction[:2]) >= params["min_vector_length_m"]:

            shift = direction * parallel_offset

            entrance_position[:2] += shift
            exit_position[:2] += shift

    return {
        "entrance": (entrance_position, quaternion),
        "exit": (exit_position, quaternion)
    }


#outputs entrance exit and middle with dual or fallback
def calculate_gate_trajectory(
    survey_transform,
    rescue_transform,
    robot_transform,
    params,
    selected_role=None
):

    results = {}

    if selected_role is None:
        selected_role = params["default_role"]

    if survey_transform is not None and rescue_transform is not None:

        survey_position, _ = transform_to_arrays(survey_transform)
        rescue_position, _ = transform_to_arrays(rescue_transform)

        middle_position = (
            survey_position + rescue_position
        ) / 2.0

        middle_quaternion = tf_transformations.quaternion_from_euler(
            0, 0, 0
        )

        results["middle"] = (
            middle_position,
            middle_quaternion
        )

        distance = np.linalg.norm(
            rescue_position - survey_position
        )

        if selected_role == "survey_repair":
            selected_transform = survey_transform
            other_transform = rescue_transform

        else:
            selected_transform = rescue_transform
            other_transform = survey_transform

        if (
            params["min_gate_separation_m"]
            < distance
            < params["max_gate_separation_m"]
        ):

            results.update(
                calculate_gate_dual(
                    selected_transform,
                    other_transform,
                    robot_transform,
                    params
                )
            )

        else:

            results.update(
                calculate_gate_fallback(
                    selected_transform,
                    robot_transform,
                    params
                )
            )

    elif survey_transform is not None or rescue_transform is not None:

        visible_transform = (
            survey_transform
            if survey_transform is not None
            else rescue_transform
        )

        results["middle"] = transform_to_arrays(
            visible_transform
        )

        results.update(
            calculate_gate_fallback(
                visible_transform,
                robot_transform,
                params
            )
        )

    return results


def calculate_pose_components(
    position_transform,
    z_transform,
    orientation_transform,
    params,
    fallback_z_transform=None,
    fallback_orientation_transform=None
):

    if z_transform is None:
        z_transform = fallback_z_transform

    if orientation_transform is None:
        orientation_transform = fallback_orientation_transform

    if (
        position_transform is None
        or z_transform is None
        or orientation_transform is None
    ):
        return None

    position, _ = transform_to_arrays(position_transform)

    z_position, _ = transform_to_arrays(z_transform)

    _, quaternion = transform_to_arrays(orientation_transform)

    new_position = np.array([
        position[0],
        position[1],
        z_position[2]
    ])

    if params["orientation_mode"] == "yaw_only":

        _, _, yaw = tf_transformations.euler_from_quaternion(
            quaternion
        )

        quaternion = tf_transformations.quaternion_from_euler(
            0, 0, yaw
        )

    return new_position, quaternion



class TrajectoryPublisherNode(Node):

    def __init__(self):

        super().__init__('trajectory_publisher_node')

        self.config = None
        self.active_groups = set()

        default_config_file = os.path.join(
            get_package_share_directory("auv_mapping"),
            "config",
            "trajectory_config.json"
        )

        self.config_file = self.declare_parameter(
            "config_file",
            default_config_file
        ).value

        if self.config_file:

            self.config = self.load_config_file(self.config_file)

        else:

            self.get_logger().warning(
            "No config file provided. Waiting for configuration service."
            )

        self.config_service = self.create_service(
            SetTrajectoryConfig,
            "~/set_config",
            self.config_callback,
        )

        self.tf_buffer = tf2_ros.Buffer()

        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        
        )

        self.transform_client = self.create_client(
            SetObjectTransform,
            "set_object_transform"
        )




        #created to prevent service queue 
        self.pending_transforms = {}
        self.transform_timeout = 2.0
        
        #service and mission variables
        self.selected_role = None
        self.wall_reference_yaw = 0.0
        self.state_lock = threading.Lock()

        self.smach_params_client = DynamicReconfigureClient(
            self,
            "smach_parameters_server",
            timeout=1.0,
            config_callback=self.smach_params_callback
        )
             
        self.group_services = {}

        group_service_names = {
            "bin": "toggle_bin_trajectory",
            "bin_bottom_search": "toggle_bottom_search",
            "gate": "toggle_gate_trajectory",
            "octagon": "set_transform_octagon_frame",
            "torpedo_target": "set_transform_torpedo_target_frame",
            "torpedo_realsense": "set_transform_torpedo_realsense_target_frame",
            "torpedo_hole": "set_transform_torpedo_hole_target_frame",
            "coin_flip": "toggle_coin_flip_rescuer"
        }

        for group_name, service_name in group_service_names.items():

            self.group_services[group_name] = self.create_service(
                SetBool,
                service_name,
                self.make_group_toggle_callback(group_name)
            )


    def load_config_file(self, file_path):

        try:

            with open(file_path, "r", encoding="utf-8") as file:
                config = json.load(file)

            validate_config(config)

            self.get_logger().info(
                f"Configuration loaded from: {file_path}"
            )

            return config

        except (OSError, ValueError, TypeError) as e:
            self.get_logger().error(
                f"Failed to load configuration: {e}"
            )
            raise RuntimeError(
                f"Failed to load configuration: {e}"
            ) from e

    #new config update
    def config_callback(self, request, response):

        try:
            new_config = json.loads(request.config_json)

            validate_config(new_config)
            
            with self.state_lock:

                self.config = new_config

                self.active_groups.intersection_update(
                    new_config["groups"].keys()
                )


            response.success = True
            response.message = "Configuration updated successfully"


        except (ValueError,TypeError) as e:
            response.success = False
            response.message = f"{e}"

        return response

    #general tf lookup function
    def lookup_transform(self, target_frame, source_frame):

        try:
            return self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                Time(),
                Duration(seconds=0.0)
            )

        except tf2_ros.TransformException as e:

            self.get_logger().debug(
                f"TF lookup failed: {e}"
            )

            return None

    #assigning transform with calculated values
    def build_transform(
        self,
        parent_frame,
        child_frame,
        position,
        quaternion
    ):

        transform = TransformStamped()

        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = parent_frame
        transform.child_frame_id = child_frame

        transform.transform.translation.x = float(position[0])
        transform.transform.translation.y = float(position[1])
        transform.transform.translation.z = float(position[2])

        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])

        return transform


    #sending transform to map server
    def send_transform(self, transform):

        frame_name = transform.child_frame_id

        if frame_name in self.pending_transforms:
            return

        if not self.transform_client.service_is_ready():

            self.get_logger().warning(
                "SetObjectTransform service is not ready",
                throttle_duration_sec=5.0
            )

            return

        request = SetObjectTransform.Request()
        request.transform = transform

        try:

            future = self.transform_client.call_async(request)

            self.pending_transforms[frame_name] = (
                future,
                time.monotonic()
            )

        except Exception as e:

            self.get_logger().error(
                f"Service request failed for {frame_name}: {e}"
            )

    def check_pending_transforms(self):

        now = time.monotonic()

        for frame_name, (future, sent_at) in list(self.pending_transforms.items()):

            if future.done():

                try:

                    response = future.result()

                    if not response.success:
                        self.get_logger().warning(response.message)

                except Exception as e:

                    self.get_logger().error(str(e))

                del self.pending_transforms[frame_name]

            elif now - sent_at >= self.transform_timeout:

                self.transform_client.remove_pending_request(future)

                del self.pending_transforms[frame_name]

                self.get_logger().warning(
                    f"Transform service timeout: {frame_name}"
                )
        

    def calculate_generator(self, generator, world_frame, robot_frame):

        generator_type = generator["type"]
        inputs = generator["inputs"]
        params = generator["params"]

        def get_input(role):

            frame_name = inputs.get(role)

            if frame_name is None:
                return None


            if frame_name == "{robot_frame}":
                frame_name = robot_frame

            return self.lookup_transform(world_frame, frame_name)

        if generator_type == "fixed_offset":

            reference = get_input("reference")

            if reference is None:
                return {}

            orientation_mode = params.get("orientation_mode", "full")

            orientation_quaternion = None

            if orientation_mode == "wall_reference":

                with self.state_lock:
                    wall_yaw = self.wall_reference_yaw

                orientation_quaternion = (
                    tf_transformations.quaternion_from_euler(
                    0.0, 0.0, wall_yaw
                    )
                )

            elif "orientation_reference" in inputs:

                orientation_transform = get_input(
                    "orientation_reference"
                )

                if orientation_transform is None:
                    return {}

                _, orientation_quaternion = transform_to_arrays(
                    orientation_transform
                )

            result = calculate_fixed_offset(
                reference,
                params,
                orientation_quaternion
            )

        elif generator_type == "robot_relative":

            reference = get_input("reference")

            robot = self.lookup_transform(world_frame, robot_frame)

            if reference is None or robot is None:
                return {}

            result = calculate_robot_relative(
                reference,
                robot,
                params
            )

        elif generator_type == "midpoint":

            result = calculate_midpoint(
                get_input("first"),
                get_input("second"),
                params,
                get_input("fallback")
            )

        elif generator_type == "cross_pattern":

            return calculate_cross_pattern(
                get_input("center"),
                get_input("orientation_reference"),
                params,
                get_input("fallback_center")
            ) or {}

        elif generator_type == "pose_components":

            result = calculate_pose_components(
                get_input("position"),
                get_input("z_reference"),
                get_input("orientation_reference"),
                params,
                get_input("fallback_z_reference"),
                get_input("fallback_orientation_reference")
            )

        elif generator_type == "gate_trajectory":

            robot = self.lookup_transform(world_frame, robot_frame)

            return calculate_gate_trajectory(
                get_input("survey_repair"),
                get_input("search_rescue"),
                robot,
                params,
                self.selected_role
            ) or {}

        else:
            raise ValueError(f"Unsupported generator type: {generator_type}")

        if result is None:
            return {}

        
        return {"frame": result}

    def publish_group(self, group, world_frame, robot_frame):

        for generator in group["generators"].values():

            self.publish_generator(
                generator,
                world_frame,
                robot_frame
            )


    def publish_generator(self, generator, world_frame, robot_frame):

        results = self.calculate_generator(
            generator,
            world_frame,
            robot_frame
        )

        outputs = generator["outputs"]

        for role, (position, quaternion) in results.items():

            transform = self.build_transform(
                world_frame,
                outputs[role],
                position,
                quaternion
            )

            self.send_transform(transform)


    def handle_group_toggle(self, request, response, group_name):

        with self.state_lock:

            if self.config is None:
                response.success = False
                response.message = "Configuration is not loaded"
                return response

            if group_name not in self.config["groups"]:
                response.success = False
                response.message = f"Unknown group: {group_name}"
                return response

            if request.data:
                self.active_groups.add(group_name)

            else:
                self.active_groups.discard(group_name)

        response.success = True
        response.message = f"{group_name} enabled: {request.data}"
        self.get_logger().info(response.message)

        return response


    def make_group_toggle_callback(self, group_name):

        def callback(request, response):

            return self.handle_group_toggle(
                request,
                response,
                group_name
            )

        return callback


    def smach_params_callback(self, smach_config):

        selected_role = smach_config.get("selected_role")

        wall_yaw = smach_config.get("wall_reference_yaw")

        with self.state_lock:

            if selected_role in ("survey_repair", "search_rescue"):

                self.selected_role = selected_role

            if type(wall_yaw) in (int, float) and math.isfinite(wall_yaw):

                self.wall_reference_yaw = wall_yaw

    def run(self):

        rate = Rate(self, 100.0)

        last_run = {}
        previous_config = None

        while rclpy.ok():

            self.check_pending_transforms()

            with self.state_lock:

                config = self.config
                active_groups = self.active_groups.copy()

            if config is None:
                rate.sleep()
                continue

            if config is not previous_config:

                last_run.clear()
                previous_config = config

            world_frame = config["world_frame"]
            namespace = self.get_namespace().strip("/") or "taluy"

            robot_frame = config["robot_frame"].replace(
                "{namespace}", namespace
            )

            for group_name in list(last_run):

                if group_name not in active_groups:
                    del last_run[group_name]

            for group_name, group in config["groups"].items():

                if group_name not in active_groups:
                    continue

                now = self.get_clock().now().nanoseconds / 1e9

                period = 1.0 / group["rate_hz"]

                previous_time = last_run.get(group_name)

                if (
                    previous_time is None
                    or now < previous_time
                    or now - previous_time >= period
                ):

                    last_run[group_name] = now

                    self.publish_group(
                        group,
                        world_frame,
                        robot_frame
                    )

            rate.sleep()


def main():
    ros.init()

    node = TrajectoryPublisherNode()

    ros.spin(node, node.run)


if __name__ == "__main__":
    main()