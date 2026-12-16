#!/usr/bin/env python3

import json
import math

import rclpy
from rclpy.node import Node
from auv_msgs.srv import SetTrajectoryConfig
from auv_common_lib import ros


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


class TrajectoryPublisherNode(Node):

    def __init__(self):

        super().__init__('trajectory_publisher_node')

        self.config = None
        self.active_groups = set()

        self.config_service = self.create_service(
            SetTrajectoryConfig,
            "~/set_config",
            self.config_callback,
        )


    def config_callback(self, request, response):

        try:
            new_config = json.loads(request.config_json)

            validate_config(new_config)

            self.config = new_config

            response.success = True
            response.message = "Configuration updated successfully"


        except (ValueError,TypeError) as e:
            response.success = False
            response.message = f"{e}"

        return response



def main():
    ros.init()

    node = TrajectoryPublisherNode()

    ros.spin(node)


if __name__ == "__main__":
    main()