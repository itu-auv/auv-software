#!/usr/bin/env python3
"""Editor for trajectory_config.json, the rules trajectory_publisher.py turns into frames.

Opens the file, edits the rules of each task group, saves it, and sends it to the
running publisher. Without ROS it still edits and saves; only sending is off:

    ros2 launch auv_mapping start_trajectory_gui.launch
    python3 trajectory_gui.py [path/to/trajectory_config.json]
"""

import copy
import json
import math
import os
import signal
import sys
import threading
import time

import yaml
from PyQt5.QtCore import QLocale, QPointF, Qt, QTimer
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from auv_common_lib import ros
    from auv_common_lib.ros import get_param
    from auv_msgs.srv import SetTrajectoryConfig

    ROS_IMPORT_ERROR = None
except ImportError as exc:
    ROS_IMPORT_ERROR = str(exc)

CONFIG_NAME = "trajectory_config.json"
SEND_TIMEOUT_S = 5.0


def num(path, label, unit="m", default=0.0, decimals=3, rule=None):
    """A number in params. `path` is its key, or keys when nested; rule: None, ">0", ">=0"."""
    path = (path,) if isinstance(path, str) else path
    return dict(
        path=path, label=label, unit=unit, default=default, decimals=decimals, rule=rule
    )


OFFSET_NUMBERS = [
    num(("offset_m", "x"), "x (forward)"),
    num(("offset_m", "y"), "y (left)"),
    num(("offset_m", "z"), "z (up)"),
    num(("rotation_rad", "roll"), "roll", "deg"),
    num(("rotation_rad", "pitch"), "pitch", "deg"),
    num(("rotation_rad", "yaw"), "yaw", "deg"),
]

# What each generator type needs; mirrors validate_generator() in trajectory_publisher.py.
# inputs: (key, label, required); choices: (key, options, value when missing or None).
TYPES = {
    "fixed_offset": dict(
        help="Offset along the reference frame's own axes, or the axes of the "
        "optional second frame. wall_reference uses the wall yaw from SMACH.",
        inputs=[
            ("reference", "Reference frame", True),
            ("orientation_reference", "Take axes from (optional)", False),
        ],
        outputs=["frame"],
        choices=[("orientation_mode", ["full", "yaw_only", "wall_reference"], "full")],
        numbers=OFFSET_NUMBERS,
    ),
    "robot_relative": dict(
        help="Offset along the line from the robot to the reference: "
        "negative x is before the object, positive x is behind it.",
        inputs=[("reference", "Reference frame", True)],
        outputs=["frame"],
        choices=[("z_source", ["robot", "reference"], None)],
        numbers=OFFSET_NUMBERS,
    ),
    "midpoint": dict(
        help="Midpoint of two frames, +x from the first to the second.",
        inputs=[
            ("first", "First frame", True),
            ("second", "Second frame", True),
            ("fallback", "Fallback (optional)", False),
        ],
        outputs=["frame"],
        choices=[],
        numbers=[
            num("yaw_offset_rad", "Yaw offset", "deg"),
            num("min_xy_distance_m", "Min. distance", "m", 1e-6, 6, ">0"),
        ],
    ),
    "cross_pattern": dict(
        help="Four frames around a center: front, back, left, right.",
        inputs=[
            ("center", "Center frame", True),
            ("orientation_reference", "Take yaw from", True),
            ("fallback_center", "Fallback center (optional)", False),
        ],
        outputs=["front", "back", "left", "right"],
        choices=[],
        numbers=[
            num("distance_m", "Distance", "m", 0.5, 3, ">0"),
            num("fallback_yaw_rad", "Fallback yaw", "deg"),
        ],
    ),
    "pose_components": dict(
        help="x, y from one frame, z and orientation from others.",
        inputs=[
            ("position", "x, y from", True),
            ("z_reference", "z from", True),
            ("orientation_reference", "Orientation from", True),
            ("fallback_z_reference", "Fallback z (optional)", False),
            (
                "fallback_orientation_reference",
                "Fallback orientation (optional)",
                False,
            ),
        ],
        outputs=["frame"],
        choices=[("orientation_mode", ["full", "yaw_only"], None)],
        numbers=[],
    ),
    "gate_trajectory": dict(
        help="Entrance, exit and middle of the gate from its two role signs.",
        inputs=[
            ("survey_repair", "Survey & repair sign", True),
            ("search_rescue", "Search & rescue sign", True),
        ],
        outputs=["entrance", "exit", "middle"],
        choices=[("default_role", ["survey_repair", "search_rescue"], None)],
        numbers=[
            num("entrance_offset_m", "Entrance offset", default=1.5),
            num("exit_offset_m", "Exit offset", default=0.5),
            num("z_down_offset_m", "Offset down", default=0.5),
            num("parallel_shift_offset_m", "Parallel shift"),
            num("fallback_entrance_offset_m", "One sign: entrance", default=1.0),
            num("fallback_exit_offset_m", "One sign: exit", default=1.0),
            num(
                "min_gate_separation_m", "Min. sign separation", default=0.2, rule=">=0"
            ),
            num("max_gate_separation_m", "Max. sign separation", default=2.5),
            num("min_vector_length_m", "Min. vector length", default=0.3, rule=">0"),
        ],
    ),
}


def get_number(params, path):
    for key in path:
        params = params[key]
    return params


def set_number(params, path, value):
    for key in path[:-1]:
        if not isinstance(params.get(key), dict):
            params[key] = {}
        params = params[key]
    params[path[-1]] = value


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def is_frame(value):
    return isinstance(value, str) and bool(value.strip())


def new_generator(kind, output_prefix):
    spec = TYPES[kind]
    params = {}
    for number in spec["numbers"]:
        set_number(params, number["path"], number["default"])
    for key, options, _missing in spec["choices"]:
        params[key] = options[0]
    outputs = spec["outputs"]
    return {
        "type": kind,
        "inputs": {key: "" for key, _label, required in spec["inputs"] if required},
        "outputs": {
            role: output_prefix if len(outputs) == 1 else f"{output_prefix}_{role}"
            for role in outputs
        },
        "params": params,
    }


def all_generators(config):
    for group_name, group in config["groups"].items():
        for name, generator in group["generators"].items():
            yield group_name, name, generator


def output_frames(config):
    return {
        frame
        for _group, _name, generator in all_generators(config)
        for frame in generator["outputs"].values()
    }


def check_structure(config):
    """Raise ValueError when the file cannot be shown in the editor."""

    def need(condition, message):
        if not condition:
            raise ValueError(message)

    need(isinstance(config, dict), "The file must hold a JSON object")
    need(config.get("schema_version") == 1, "Unsupported schema_version")
    need(isinstance(config.get("groups"), dict), "'groups' is missing")
    for group_name, group in config["groups"].items():
        need(
            isinstance(group, dict) and isinstance(group.get("generators"), dict),
            f"'generators' is missing in {group_name}",
        )
        for name, generator in group["generators"].items():
            where = f"{group_name}/{name}"
            need(isinstance(generator, dict), f"{where} must be an object")
            kind = generator.get("type")
            need(
                isinstance(kind, str) and kind in TYPES, f"{where}: unknown type {kind}"
            )
            for key in ("inputs", "outputs", "params"):
                need(
                    isinstance(generator.get(key), dict), f"{where}: '{key}' is missing"
                )
            for key in ("inputs", "outputs"):
                for role, frame in generator[key].items():
                    need(isinstance(frame, str), f"{where}: '{role}' must be a name")


def generator_errors(generator):
    """What the publisher would refuse in this rule."""
    spec = TYPES[generator["type"]]
    inputs, outputs, params = (generator[k] for k in ("inputs", "outputs", "params"))
    errors = []

    for key, label, required in spec["inputs"]:
        if (required or key in inputs) and not is_frame(inputs.get(key)):
            errors.append(f"choose a frame for '{label}'")
    for role in spec["outputs"]:
        if not is_frame(outputs.get(role)):
            errors.append(f"name the output frame '{role}'")
    for key, options, missing in spec["choices"]:
        if params.get(key, missing) not in options:
            errors.append(f"'{key}' must be one of: {', '.join(options)}")
    for number in spec["numbers"]:
        try:
            value = get_number(params, number["path"])
        except (KeyError, TypeError):
            value = None
        if not is_number(value):
            errors.append(f"'{number['label']}' must be a number")
        elif number["rule"] == ">0" and value <= 0:
            errors.append(f"'{number['label']}' must be greater than 0")
        elif number["rule"] == ">=0" and value < 0:
            errors.append(f"'{number['label']}' cannot be negative")

    if (
        params.get("orientation_mode") == "wall_reference"
        and "orientation_reference" in inputs
    ):
        errors.append("wall_reference cannot be combined with 'Take axes from'")
    if generator["type"] == "gate_trajectory" and not errors:
        if params["max_gate_separation_m"] <= params["min_gate_separation_m"]:
            errors.append("max. sign separation must be larger than the minimum")
    return errors


def find_problems(config, opened_outputs=()):
    """[(is_error, group, rule, text)]: errors block saving and sending, warnings do not."""
    problems = []
    for key in ("world_frame", "robot_frame"):
        if not is_frame(config.get(key)):
            problems.append((True, None, None, f"{key} is empty"))
    for group_name, group in config["groups"].items():
        rate = group.get("rate_hz")
        if not is_number(rate) or rate <= 0:
            problems.append((True, group_name, None, "rate must be greater than 0"))

    used_by = {}
    for group_name, name, generator in all_generators(config):
        for text in generator_errors(generator):
            problems.append((True, group_name, name, text))
        for frame in generator["outputs"].values():
            if not is_frame(frame):
                continue
            if frame in used_by:
                text = f"'{frame}' is also written by {used_by[frame]}"
                problems.append((False, group_name, name, text))
            used_by.setdefault(frame, f"{group_name}/{name}")
            if frame in generator["inputs"].values():
                text = f"'{frame}' is both input and output, it will drift"
                problems.append((False, group_name, name, text))

    for frame in sorted(set(opened_outputs) - output_frames(config)):
        text = f"'{frame}' is no longer published; missions that use it will fail"
        problems.append((False, None, None, text))
    return problems


def default_config_path():
    # With --symlink-install this script resolves into the source tree, so saving
    # there changes the file git tracks (the installed one is a link to it).
    here = os.path.dirname(os.path.realpath(__file__))
    source = os.path.normpath(os.path.join(here, "..", "config", CONFIG_NAME))
    if os.path.exists(source) or ROS_IMPORT_ERROR:
        return source
    return os.path.join(
        get_package_share_directory("auv_mapping"), "config", CONFIG_NAME
    )


def detection_frames():
    """Frames the cameras place, from auv_vision's detection_objects_*.yaml."""
    here = os.path.dirname(os.path.realpath(__file__))
    folder = os.path.join(here, "..", "..", "..", "auv_vision", "auv_vision", "config")
    if not os.path.isdir(folder) and not ROS_IMPORT_ERROR:
        try:
            folder = os.path.join(get_package_share_directory("auv_vision"), "config")
        except LookupError:
            return set()
    frames = set()
    try:
        for name in os.listdir(folder):
            if name.startswith("detection_objects_") and name.endswith(".yaml"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    cameras = (yaml.safe_load(f) or {}).get("cameras", {})
                for camera_name, camera in cameras.items():
                    placed = (camera.get("id_tf_map") or {}).values()
                    frames.update(placed)
                    if camera_name.endswith("_kde"):  # kde_object_mapper's output
                        frames.update(f"{frame}_kde" for frame in placed)
    except (OSError, AttributeError, yaml.YAMLError) as exc:
        print(f"[TrajectoryGUI] Could not read detection frames: {exc}")
    return {frame for frame in frames if isinstance(frame, str)}


class RosLink:
    """The connection to the publisher's set_config service."""

    def __init__(self):
        ros.init()
        self.node = rclpy.create_node("trajectory_gui")
        self.config_file = get_param(self.node, "~config_file", "")
        self.client = self.node.create_client(
            SetTrajectoryConfig,
            get_param(
                self.node,
                "~set_config_service",
                "trajectory_publisher_node/set_config",
            ),
        )
        threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        try:
            rclpy.spin(self.node)
        except Exception:
            if rclpy.ok():
                raise

    def ready(self):
        return self.client.service_is_ready()

    def send(self, text):
        return self.client.call_async(SetTrajectoryConfig.Request(config_json=text))

    def forget(self, future):
        self.client.remove_pending_request(future)

    def close(self):
        rclpy.try_shutdown()


class NumberBox(QDoubleSpinBox):
    """Ignores the wheel, so scrolling the form never changes an offset."""

    def __init__(self, value, unit, decimals):
        super().__init__()
        self.setLocale(QLocale.c())
        self.setDecimals(decimals)
        self.setRange(-100000.0, 100000.0)
        self.setSingleStep({"m": 0.05, "deg": 5.0}.get(unit, 1.0))
        self.setSuffix(f" {unit}")
        self.setValue(value)

    def wheelEvent(self, event):
        event.ignore()


class ChoiceBox(QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class Preview(QWidget):
    """Top view of an offset rule: reference at the center, +x up, +y left."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 300)
        self.generator = None

    def show_generator(self, generator):
        self.generator = generator
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f4f8fb"))
        generator = self.generator
        if generator is None or generator["type"] not in (
            "fixed_offset",
            "robot_relative",
        ):
            painter.setPen(QColor("#667788"))
            text = "Select a rule" if generator is None else "No preview for this type"
            painter.drawText(self.rect(), Qt.AlignCenter, text)
            return
        try:
            x, y, z, yaw = (
                float(get_number(generator["params"], path))
                for path in (
                    ("offset_m", "x"),
                    ("offset_m", "y"),
                    ("offset_m", "z"),
                    ("rotation_rad", "yaw"),
                )
            )
        except (KeyError, TypeError, ValueError):
            return
        relative = generator["type"] == "robot_relative"

        reach = max(abs(x), abs(y), 0.25) * 1.5
        step = next((s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10) if reach / s <= 6), 50)
        half = min(self.width(), self.height()) / 2 - 30
        scale = half / reach
        center = QPointF(self.width() / 2, self.height() / 2)

        def to_screen(forward, left):
            return center + QPointF(-left * scale, -forward * scale)

        painter.setPen(QPen(QColor("#dbe5ec"), 1))
        for i in range(-int(reach / step), int(reach / step) + 1):
            painter.drawLine(to_screen(i * step, reach), to_screen(i * step, -reach))
            painter.drawLine(to_screen(reach, i * step), to_screen(-reach, i * step))

        self._arrow(painter, center, 0.0, half * 0.95, QColor("#d9534f"))
        self._arrow(painter, center, math.pi / 2, half * 0.95, QColor("#4c9f70"))
        painter.setPen(QColor("#33475b"))
        painter.drawText(to_screen(reach, 0) + QPointF(8, 12), "+x")
        painter.drawText(to_screen(0, reach) + QPointF(-4, -8), "+y")
        if relative:
            painter.drawText(
                to_screen(-reach, 0) + QPointF(8, 10), "robot comes from here"
            )

        target = to_screen(x, y)
        painter.setPen(QPen(QColor("#2463a6"), 1.5, Qt.DashLine))
        painter.drawLine(center, target)
        self._arrow(painter, target, yaw, 34, QColor("#2463a6"))
        for point, color in ((center, "#33475b"), (target, "#2463a6")):
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(point, 6, 6)

        inputs, outputs = generator["inputs"], generator["outputs"]
        painter.setPen(QColor("#33475b"))
        painter.drawText(center + QPointF(10, 18), str(inputs.get("reference") or "?"))
        painter.setPen(QColor("#2463a6"))
        side = QPointF(10, -10) if x >= 0 else QPointF(10, 30)
        painter.drawText(target + side, str(outputs.get("frame") or "?"))
        painter.setPen(QColor("#667788"))
        painter.drawText(
            8,
            self.height() - 8,
            f"grid {step:g} m    distance {math.hypot(x, y):.2f} m    z {z:+.2f} m",
        )

    @staticmethod
    def _arrow(painter, start, yaw, length, color):
        direction = QPointF(-math.sin(yaw), -math.cos(yaw))
        normal = QPointF(-direction.y(), direction.x())
        tip = start + direction * length
        painter.setPen(QPen(color, 2))
        painter.drawLine(start, tip)
        painter.setBrush(color)
        painter.drawPolygon(
            QPolygonF(
                [
                    tip,
                    tip - direction * 9 + normal * 4,
                    tip - direction * 9 - normal * 4,
                ]
            )
        )


class TrajectoryGUI(QMainWindow):
    def __init__(self, path, link=None, offline_reason=""):
        super().__init__()
        self.link = link
        self.offline_reason = offline_reason
        self.path = None
        self.config = None
        self.saved_text = ""
        self.file_mtime = None
        self.opened_outputs = set()
        self.known_frames = detection_frames()
        self.pending = None  # (future, deadline) of a send in progress

        self._build_ui()
        self.open_file(path)

        self.ros_timer = QTimer(self)
        self.ros_timer.timeout.connect(self._poll_ros)
        self.ros_timer.start(200)
        self._poll_ros()

    # ---------------------------------------------------------------- layout

    def _build_ui(self):
        self.resize(1150, 720)

        self.open_button = QPushButton("Open...")
        self.open_button.clicked.connect(self._choose_file)
        self.save_button = QPushButton("Save")
        self.save_button.setShortcut("Ctrl+S")
        self.save_button.clicked.connect(self.save)
        self.send_button = QPushButton("Send to Vehicle")
        self.send_button.clicked.connect(self.send)
        self.ros_label = QLabel()
        top = QHBoxLayout()
        for widget in (self.open_button, self.save_button, self.send_button):
            top.addWidget(widget)
        top.addStretch(1)
        top.addWidget(self.ros_label)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Task / rule", "Type"])
        self.tree.setColumnWidth(0, 185)
        self.tree.currentItemChanged.connect(lambda *_args: self._show_selection())
        self.add_button = QPushButton("Add rule")
        add_menu = QMenu(self.add_button)
        for kind in TYPES:
            add_menu.addAction(kind, lambda kind=kind: self.add_rule(kind))
        self.add_button.setMenu(add_menu)
        self.copy_button = QPushButton("Duplicate")
        self.copy_button.clicked.connect(self.duplicate_rule)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_rule)
        tree_buttons = QHBoxLayout()
        for button in (self.add_button, self.copy_button, self.delete_button):
            tree_buttons.addWidget(button)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.tree)
        left_layout.addLayout(tree_buttons)

        self.preview = Preview()
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)

        splitter = QSplitter()
        for widget, stretch in ((left, 0), (self.preview, 1), (self.form_area, 0)):
            splitter.addWidget(widget)
            splitter.setStretchFactor(splitter.count() - 1, stretch)
        splitter.setSizes([345, 385, 420])

        self.problem_list = QListWidget()
        self.problem_list.itemClicked.connect(self._go_to_problem)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.problem_list)
        self.setCentralWidget(central)

    # ------------------------------------------------------------------ file

    def _choose_file(self):
        folder = os.path.dirname(self.path) if self.path else ""
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open trajectory config", folder, "JSON (*.json)"
        )
        if path and self._may_discard():
            self.open_file(path)

    def open_file(self, path):
        path = os.path.realpath(os.path.expanduser(path))
        try:
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
            check_structure(config)
            mtime = os.path.getmtime(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot open file", f"{path}\n\n{exc}")
            self._refresh()
            return
        self.path = path
        self.config = config
        self.file_mtime = mtime
        self.saved_text = self._text()
        self.opened_outputs = output_frames(config)
        self._fill_tree()
        self._refresh()
        self.statusBar().showMessage(f"Opened {path}")

    def _text(self):
        return json.dumps(self.config, indent=2, ensure_ascii=False) + "\n"

    def _is_dirty(self):
        return self.config is not None and self._text() != self.saved_text

    def _may_discard(self):
        if not self._is_dirty():
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Save the changes first?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if answer == QMessageBox.Save:
            return self.save()
        return answer == QMessageBox.Discard

    def save(self):
        if self._has_errors():
            QMessageBox.warning(self, "Not saved", "Fix the errors listed below first.")
            return False
        try:
            changed_outside = os.path.getmtime(self.path) != self.file_mtime
        except OSError:
            changed_outside = False  # deleted meanwhile: saving just brings it back
        if changed_outside:
            answer = QMessageBox.question(
                self,
                "File changed",
                "The file was changed outside this window. Overwrite it?",
            )
            if answer != QMessageBox.Yes:
                return False
        text = self._text()
        try:
            with open(self.path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            self.file_mtime = os.path.getmtime(self.path)
        except OSError as exc:
            QMessageBox.critical(self, "Not saved", str(exc))
            return False
        self.saved_text = text
        self._refresh()
        self.statusBar().showMessage(f"Saved {self.path}")
        return True

    def closeEvent(self, event):
        if self._may_discard():
            event.accept()
        else:
            event.ignore()

    # ------------------------------------------------------------------- ROS

    def _poll_ros(self):
        ready = self.link is not None and self.link.ready()
        if self.link is None:
            text, color = "ROS: off (editing only)", "#888888"
            self.ros_label.setToolTip(self.offline_reason)
        elif ready:
            text, color = "ROS: connected", "#2e8b57"
        else:
            text, color = "ROS: publisher not found", "#c0392b"
        self.ros_label.setText(text)
        self.ros_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.send_button.setEnabled(
            ready
            and self.pending is None
            and self.config is not None
            and not self._has_errors()
        )
        if self.pending is None:
            return

        future, deadline = self.pending
        if future.done():
            self.pending = None
            try:
                response = future.result()
            except Exception as exc:
                QMessageBox.critical(self, "Send failed", str(exc))
                return
            if not response.success:
                QMessageBox.critical(self, "Publisher refused it", response.message)
                return
            note = " (not saved to the file yet)" if self._is_dirty() else ""
            self.statusBar().showMessage(f"Sent to vehicle{note}")
        elif time.monotonic() > deadline:
            self.pending = None
            self.link.forget(future)
            QMessageBox.critical(self, "Send failed", "The publisher did not answer.")

    def send(self):
        future = self.link.send(self._text())
        self.pending = (future, time.monotonic() + SEND_TIMEOUT_S)
        self.send_button.setEnabled(False)
        self.statusBar().showMessage("Sending...")

    # ------------------------------------------------------------------ tree

    def _fill_tree(self, select=(None, None)):
        self.tree.blockSignals(True)
        self.tree.clear()
        general = QTreeWidgetItem(self.tree, ["General", ""])
        general.setData(0, Qt.UserRole, (None, None))
        current = general
        for group_name, group in self.config["groups"].items():
            group_item = QTreeWidgetItem(self.tree, [group_name, ""])
            group_item.setData(0, Qt.UserRole, (group_name, None))
            if select == (group_name, None):
                current = group_item
            for name, generator in group["generators"].items():
                item = QTreeWidgetItem(group_item, [name, generator["type"]])
                item.setData(0, Qt.UserRole, (group_name, name))
                if select == (group_name, name):
                    current = item
        self.tree.expandAll()
        self.tree.setCurrentItem(current)
        self.tree.blockSignals(False)
        self._show_selection()

    def _selection(self):
        item = self.tree.currentItem()
        return tuple(item.data(0, Qt.UserRole)) if item else (None, None)

    def _unique_name(self, group_name, base):
        taken = self.config["groups"][group_name]["generators"]
        name, i = base, 2
        while name in taken:
            name, i = f"{base}_{i}", i + 1
        return name

    def add_rule(self, kind):
        group_name, _name = self._selection()
        name = self._unique_name(group_name, "new_rule")
        generators = self.config["groups"][group_name]["generators"]
        generators[name] = new_generator(kind, f"{group_name}_{name}")
        self._fill_tree((group_name, name))
        self._refresh()

    def duplicate_rule(self):
        group_name, name = self._selection()
        generators = self.config["groups"][group_name]["generators"]
        new_name = self._unique_name(group_name, f"{name}_copy")
        generator = copy.deepcopy(generators[name])
        taken = output_frames(self.config)
        for role, frame in generator["outputs"].items():
            new_frame, i = f"{frame}_copy", 2
            while new_frame in taken:
                new_frame, i = f"{frame}_copy_{i}", i + 1
            taken.add(new_frame)
            generator["outputs"][role] = new_frame
        generators[new_name] = generator
        self._fill_tree((group_name, new_name))
        self._refresh()

    def delete_rule(self):
        group_name, name = self._selection()
        answer = QMessageBox.question(
            self, "Delete rule", f"Delete {group_name}/{name}?"
        )
        if answer != QMessageBox.Yes:
            return
        del self.config["groups"][group_name]["generators"][name]
        self._fill_tree((group_name, None))
        self._refresh()

    def _rename_rule(self, group_name, name, edit):
        new_name = edit.text().strip()
        group = self.config["groups"][group_name]
        if new_name == name or name not in group["generators"]:
            return  # unchanged, or a second signal after the rename
        if not new_name or new_name in group["generators"]:
            edit.setText(name)
            self.statusBar().showMessage("Rule names must be unique and not empty")
            return
        group["generators"] = {
            (new_name if key == name else key): value
            for key, value in group["generators"].items()
        }
        # The form holding `edit` is rebuilt, so let its signal finish first.
        QTimer.singleShot(0, lambda: self._after_rename(group_name, new_name))

    def _after_rename(self, group_name, new_name):
        selected = self._selection()
        groups = self.config["groups"]
        exists = selected[1] is None or selected[1] in groups.get(
            selected[0], {"generators": {}}
        ).get("generators", {})
        self._fill_tree(selected if exists else (group_name, new_name))
        self._refresh()

    # ------------------------------------------------------------------ form

    def _show_selection(self):
        group_name, name = self._selection()
        self.add_button.setEnabled(group_name is not None)
        self.copy_button.setEnabled(name is not None)
        self.delete_button.setEnabled(name is not None)

        page = QWidget()
        layout = QVBoxLayout(page)
        generator = None
        if group_name is None:
            form = self._section(layout, "General")
            for key in ("world_frame", "robot_frame"):
                self._frame_row(
                    form, key.replace("_", " ").capitalize(), self.config, key
                )
        elif name is None:
            group = self.config["groups"][group_name]
            form = self._section(layout, group_name)
            self._number_row(
                form, group, num("rate_hz", "Publish rate", "Hz", 10.0, 2, ">0")
            )
        else:
            generator = self.config["groups"][group_name]["generators"][name]
            self._rule_form(layout, group_name, name, generator)
        layout.addStretch(1)
        self.form_area.setWidget(page)
        self.preview.show_generator(generator)

    def _rule_form(self, layout, group_name, name, generator):
        spec = TYPES[generator["type"]]
        form = self._section(layout, generator["type"])
        help_label = QLabel(spec["help"])
        help_label.setWordWrap(True)
        form.addRow(help_label)
        name_edit = QLineEdit(name)
        name_edit.editingFinished.connect(
            lambda: self._rename_rule(group_name, name, name_edit)
        )
        form.addRow("Rule name", name_edit)

        form = self._section(layout, "Input frames")
        for key, label, required in spec["inputs"]:
            self._frame_row(form, label, generator["inputs"], key, required)

        form = self._section(layout, "Output frames")
        for role in spec["outputs"]:
            edit = QLineEdit(str(generator["outputs"].get(role, "")))
            edit.textChanged.connect(
                lambda text, role=role: self._set(
                    generator["outputs"], role, text.strip()
                )
            )
            form.addRow(role, edit)

        if spec["numbers"] or spec["choices"]:
            form = self._section(layout, "Values")
        for number in spec["numbers"]:
            self._number_row(form, generator["params"], number)
        for key, options, missing in spec["choices"]:
            box = ChoiceBox()
            box.addItems(options)
            box.setCurrentIndex(
                box.findText(str(generator["params"].get(key, missing)))
            )
            box.currentTextChanged.connect(
                lambda text, key=key: self._set(generator["params"], key, text)
            )
            form.addRow(key, box)

    @staticmethod
    def _section(layout, title):
        box = QGroupBox(title)
        layout.addWidget(box)
        return QFormLayout(box)

    def _frame_row(self, form, label, data, key, required=True):
        frames = self.known_frames | output_frames(self.config)
        for _group, _name, generator in all_generators(self.config):
            frames.update(generator["inputs"].values())
        frames.update((self.config.get("world_frame"), self.config.get("robot_frame")))
        box = ChoiceBox()
        box.setEditable(True)
        box.setInsertPolicy(QComboBox.NoInsert)
        box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(16)
        box.addItems(sorted(frame for frame in frames if is_frame(frame)))
        box.completer().setCompletionMode(QCompleter.PopupCompletion)
        box.completer().setFilterMode(Qt.MatchContains)
        box.setEditText(str(data.get(key) or ""))

        def changed(text):
            text = text.strip()
            if text or required:
                self._set(data, key, text)
            else:
                data.pop(key, None)
                self._refresh()

        box.currentTextChanged.connect(changed)
        form.addRow(label, box)

    def _number_row(self, form, data, number):
        degrees = number["unit"] == "deg"
        try:
            value = float(get_number(data, number["path"]))
        except (KeyError, TypeError, ValueError):
            value = 0.0
        box = NumberBox(
            math.degrees(value) if degrees else value,
            number["unit"],
            number["decimals"],
        )

        # Written back only on an edit, so untouched values keep their full precision.
        def changed(shown):
            set_number(data, number["path"], math.radians(shown) if degrees else shown)
            self._refresh()

        box.valueChanged.connect(changed)
        form.addRow(number["label"], box)

    def _set(self, data, key, value):
        data[key] = value
        self._refresh()

    # -------------------------------------------------------------- problems

    def _problems(self):
        if self.config is None:
            return []
        return find_problems(self.config, self.opened_outputs)

    def _has_errors(self):
        return any(problem[0] for problem in self._problems())

    def _refresh(self):
        """Bring title, buttons, preview and problem list in line with the config."""
        loaded = self.config is not None
        dirty = "*" if self._is_dirty() else ""
        name = self.path or "no file"
        self.setWindowTitle(f"{dirty}Trajectory GUI - {name}")
        self.save_button.setEnabled(loaded and bool(dirty))
        if not loaded:
            for button in (self.add_button, self.copy_button, self.delete_button):
                button.setEnabled(False)
        self.preview.update()

        self.problem_list.clear()
        for is_error, group_name, rule, text in self._problems():
            where = "/".join(part for part in (group_name, rule) if part)
            kind = "Error" if is_error else "Warning"
            item = QListWidgetItem(f"{kind}: {where + ': ' if where else ''}{text}")
            item.setForeground(QColor("#c0392b" if is_error else "#a66a00"))
            item.setData(Qt.UserRole, (group_name, rule))
            self.problem_list.addItem(item)
        has_problems = self.problem_list.count() > 0
        if loaded and not has_problems:
            self.problem_list.addItem("No problems found")
        self.problem_list.setFixedHeight(110 if has_problems else 55)

    def _go_to_problem(self, item):
        target = item.data(Qt.UserRole)
        if target is not None:
            self._fill_tree(tuple(target))


def main():
    link, reason = None, ROS_IMPORT_ERROR
    if ROS_IMPORT_ERROR is None:
        link = RosLink()
    else:
        print(f"[TrajectoryGUI] Editing only, ROS is not available: {reason}")

    arguments = sys.argv[1:]
    if "--ros-args" in arguments:
        arguments = arguments[: arguments.index("--ros-args")]
    path = (
        (arguments and arguments[0])
        or (link and link.config_file)
        or default_config_path()
    )

    app = QApplication(sys.argv[:1])
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_args: app.quit())
    window = TrajectoryGUI(path, link, reason or "")
    window.show()
    code = app.exec_()
    if link is not None:
        link.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
