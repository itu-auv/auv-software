#!/usr/bin/env python3

from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QGroupBox,
    QPushButton,
    QCheckBox,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QSlider,
)
from PyQt5.QtCore import Qt, QTimer
import subprocess
import threading
import time
from auv_common_lib.ros import get_node, sim_time_arg


class SimulatorGroup(QGroupBox):
    """Speed and camera rate of the running Gazebo."""

    def __init__(self):
        super().__init__("Simulator")
        self.stats_topic = None
        self.step_size = None
        self.latest = self.previous = None  # (wall time, simulated time)

        self.speed_slider, self.speed_label = QSlider(Qt.Horizontal), QLabel()
        self.speed_slider.setRange(1, 20)
        self.speed_slider.setValue(10)
        self.camera_slider, self.camera_label = QSlider(Qt.Horizontal), QLabel()
        self.camera_slider.setRange(1, 10)
        self.camera_slider.setValue(10)

        layout = QGridLayout()
        layout.addWidget(QLabel("Speed:"), 0, 0)
        layout.addWidget(self.speed_slider, 0, 1)
        layout.addWidget(self.speed_label, 0, 2)
        layout.addWidget(QLabel("Camera:"), 1, 0)
        layout.addWidget(self.camera_slider, 1, 1)
        layout.addWidget(self.camera_label, 1, 2)
        self.setLayout(layout)

        self.connect_slider(self.speed_slider, self.set_speed)
        self.connect_slider(self.camera_slider, self.set_cameras)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh)
        self.refresh_timer.start(2000)

        try:
            from gz.transport13 import Node

            self.gz = Node()
        except ImportError:
            self.gz = None
        self.speed_label.setMinimumWidth(self.fontMetrics().width("200 %"))
        self.show_values()
        self.refresh()

    def connect_slider(self, slider, apply):
        # apply once the slider rests, not at every step of a drag
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(300)
        timer.timeout.connect(
            lambda: threading.Thread(target=apply, args=(slider.value(),)).start()
        )
        slider.valueChanged.connect(self.show_values)
        slider.valueChanged.connect(lambda _: timer.start())

    def show_values(self):
        self.speed_label.setText(f"{self.speed_slider.value() * 10} %")
        self.camera_label.setText(f"{self.camera_slider.value()} Hz")

    def services(self, ending):
        return [name for name in self.gz.service_list() if name.endswith(ending)]

    def refresh(self):
        previous, self.previous = self.previous, self.latest
        running = previous is not None and self.latest[0] > previous[0]
        self.setEnabled(running)
        if running:
            speed = (self.latest[1] - previous[1]) / (self.latest[0] - previous[0])
            self.setTitle(f"Simulator (now {max(100 * speed, 0):.0f} %)")
        else:
            self.setTitle("Simulator (not running)")
        if self.gz is not None and self.stats_topic is None:
            self.subscribe_stats()

    def subscribe_stats(self):
        from gz.msgs10.world_stats_pb2 import WorldStatistics

        for name in self.services("/set_physics"):
            self.stats_topic = name.replace("/set_physics", "/stats")
            self.gz.subscribe(WorldStatistics, self.stats_topic, self.on_stats)
            break

    def on_stats(self, message):
        self.step_size = message.step_size.nsec * 1e-9
        simulated = message.sim_time.sec + message.sim_time.nsec * 1e-9
        self.latest = (time.monotonic(), simulated)

    def set_speed(self, value):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.physics_pb2 import Physics

        # the request also sets the physics step, so send the current one back
        request = Physics(max_step_size=self.step_size, real_time_factor=value / 10)
        for name in self.services("/set_physics"):
            if not self.gz.request(name, request, Physics, Boolean, 2000)[0]:
                print(f"{name} failed")

    def set_cameras(self, value):
        from gz.msgs10.double_pb2 import Double
        from gz.msgs10.empty_pb2 import Empty

        for name in self.services("/set_rate"):
            if "camera" in name or "realsense" in name:
                # one-way service: it never answers, so do not wait for long
                self.gz.request(name, Double(data=value), Double, Empty, 100)


class SimulationTab(QWidget):
    def __init__(self):
        super().__init__()
        self.detect_process = None
        self.smach_process = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        rqt_layout = QHBoxLayout()
        self.rqt_btn = QPushButton("Open rqt_image_view")
        self.rqt_btn.setStyleSheet("background-color: lightblue; color: black;")
        rqt_layout.addWidget(self.rqt_btn)

        detect_group = QGroupBox("Object Detection")
        detect_layout = QHBoxLayout()
        self.detect_start = QPushButton("Start Detection")
        self.detect_stop = QPushButton("Stop Detection")
        detect_layout.addWidget(self.detect_start)
        detect_layout.addWidget(self.detect_stop)
        detect_group.setLayout(detect_layout)

        smach_group = QGroupBox("State Machine")
        smach_layout = QVBoxLayout()

        control_row = QHBoxLayout()
        self.smach_start = QPushButton("Launch SMACH")
        self.test_check = QCheckBox("Test Mode")
        self.smach_stop = QPushButton("Stop SMACH")
        control_row.addWidget(self.smach_start)
        control_row.addWidget(self.test_check)
        control_row.addWidget(self.smach_stop)

        state_row = QHBoxLayout()
        self.states = ["init", "gate", "buoy", "pinger", "torpedo", "bin", "octagon"]
        self.state_checks = {state: QCheckBox(state) for state in self.states}
        for cb in self.state_checks.values():
            state_row.addWidget(cb)

        smach_layout.addLayout(control_row)
        smach_layout.addLayout(state_row)
        smach_group.setLayout(smach_layout)

        left_column = QVBoxLayout()
        left_column.addLayout(rqt_layout)
        left_column.addWidget(detect_group)
        top_row = QHBoxLayout()
        top_row.addLayout(left_column, 1)
        top_row.addWidget(SimulatorGroup(), 1)
        layout.addLayout(top_row)
        layout.addWidget(smach_group)
        self.setLayout(layout)

        self.rqt_btn.clicked.connect(self.open_rqt)
        self.detect_start.clicked.connect(self.start_detection)
        self.detect_stop.clicked.connect(self.stop_detection)
        self.smach_start.clicked.connect(self.start_smach)
        self.smach_stop.clicked.connect(self.stop_smach)
        self.test_check.stateChanged.connect(self.toggle_state_checks)

        self.toggle_state_checks(Qt.Unchecked)

    def toggle_state_checks(self, state):
        enabled = state == Qt.Checked
        for cb in self.state_checks.values():
            cb.setEnabled(enabled)
            if not enabled:
                cb.setChecked(False)

    def start_detection(self):
        simulated = get_node().get_parameter("use_sim_time").value
        package = "auv_sim_vision" if simulated else "auv_detection"
        cmd = ["ros2", "launch", package, "tracker_robosub.launch"]
        print(f"Executing: {' '.join(cmd)}")
        self.detect_process = subprocess.Popen(cmd)

    def stop_detection(self):
        if self.detect_process is not None:
            print("Terminating detection process...")
            self.detect_process.terminate()
            try:
                self.detect_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print("Detection process did not terminate, killing it...")
                self.detect_process.kill()
            self.detect_process = None
        else:
            print("No detection process to stop.")

    def start_smach(self):
        cmd = ["ros2", "launch", "auv_smach", "start.launch", sim_time_arg(get_node())]
        if self.test_check.isChecked():
            states = ",".join(
                [s for s, cb in self.state_checks.items() if cb.isChecked()]
            )
            cmd.append(f"test_mode:=true")
            cmd.append(f"test_states:={states}")
            cmd.append(f"roll:=false")
        print(f"Executing: {' '.join(cmd)}")
        self.smach_process = subprocess.Popen(cmd)

    def stop_smach(self):
        if self.smach_process is not None:
            print("Terminating SMACH process...")
            self.smach_process.terminate()
            try:
                self.smach_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print("SMACH process did not terminate, killing it...")
                self.smach_process.kill()
            self.smach_process = None
        else:
            print("No SMACH process to stop.")

    def open_rqt(self):
        subprocess.Popen(["rqt", "-s", "rqt_image_view"])
