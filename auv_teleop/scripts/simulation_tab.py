#!/usr/bin/env python3

from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QGroupBox,
    QPushButton,
    QCheckBox,
    QHBoxLayout,
)
from PyQt5.QtCore import Qt
import subprocess
from auv_common_lib.ros import get_node, get_param, sim_time_arg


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
        layout.addLayout(rqt_layout)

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

        layout.addWidget(detect_group)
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
        sauvc = simulated and get_param(get_node(), "~world", "pool") == "sauvc"
        launch_file = "tracker_sauvc.launch" if sauvc else "tracker_robosub.launch"
        cmd = ["ros2", "launch", package, launch_file]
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
