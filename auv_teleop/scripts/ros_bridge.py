#!/usr/bin/env python3
"""Direct ROS 2 topic subscriptions, lazy camera decoding, and async service engine."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import math
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QImage

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from auv_common_lib import ros as auv_ros
    from auv_common_lib.ros import Rate, get_param, sim_time_arg
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import BatteryState, CompressedImage, Image
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool, Float32, UInt16MultiArray
    from std_srvs.srv import Empty, SetBool, Trigger
    from auv_msgs.srv import CalibrateIMU, SetDepth

    HAS_ROS = True
except ImportError:
    HAS_ROS = False


def normalize_topic(topic: str) -> str:
    topic = (topic or "").strip()
    if not topic:
        return ""
    return topic if topic.startswith("/") else "/" + topic


def quaternion_to_rpy_deg(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    """Convert quaternion to (roll, pitch, yaw) in degrees."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    yaw_deg = math.degrees(yaw) % 360.0
    return math.degrees(roll), math.degrees(pitch), yaw_deg


@dataclass
class TopicMonitor:
    """Thread-safe rolling rate and staleness tracker for one ROS topic."""

    topic: str
    window_sec: float = 3.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    timestamps: deque = field(default_factory=deque)
    last_time: Optional[float] = None
    count: int = 0
    payload: Dict[str, Any] = field(default_factory=dict)

    def record(self, payload: Optional[Dict[str, Any]] = None):
        now = time.monotonic()
        with self.lock:
            self.timestamps.append(now)
            cutoff = now - self.window_sec
            while self.timestamps and self.timestamps[0] < cutoff:
                self.timestamps.popleft()
            self.last_time = now
            self.count += 1
            if payload is not None:
                self.payload = payload

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            cutoff = now - self.window_sec
            while self.timestamps and self.timestamps[0] < cutoff:
                self.timestamps.popleft()
            age = (now - self.last_time) if self.last_time is not None else None
            n = len(self.timestamps)
            if n >= 2:
                span = max(self.timestamps[-1] - self.timestamps[0], 1e-3)
                hz = (n - 1) / span
            elif n == 1 and age is not None and age < self.window_sec:
                hz = 1.0 / self.window_sec
            else:
                hz = 0.0
            return {
                "topic": self.topic,
                "hz": hz,
                "age": age,
                "count": self.count,
                "alive": age is not None and age <= self.window_sec,
                "payload": dict(self.payload),
            }


@dataclass
class RawFrameBuffer:
    """Lazy-decoded camera frame stored as raw bytes inside ROS callbacks."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    seq: int = 0
    compressed: bool = False
    encoding: str = ""
    width: int = 0
    height: int = 0
    step: int = 0
    data: bytes = b""
    latency_ms: Optional[float] = None
    cached_seq: int = -1
    cached_qimage: Optional[QImage] = None

    def update_raw(self, msg, latency_ms: Optional[float]):
        raw_bytes = bytes(msg.data)
        with self.lock:
            self.seq += 1
            self.compressed = False
            self.encoding = str(msg.encoding)
            self.width = int(msg.width)
            self.height = int(msg.height)
            self.step = int(msg.step)
            self.data = raw_bytes
            self.latency_ms = latency_ms

    def update_compressed(self, msg, latency_ms: Optional[float]):
        raw_bytes = bytes(msg.data)
        with self.lock:
            self.seq += 1
            self.compressed = True
            self.encoding = str(msg.format)
            self.data = raw_bytes
            self.latency_ms = latency_ms

    def get_info(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "seq": self.seq,
                "width": self.width,
                "height": self.height,
                "encoding": self.encoding,
                "latency_ms": self.latency_ms,
                "has_frame": bool(self.data),
            }

    def decode_qimage(self) -> Optional[QImage]:
        """Convert buffered frame to QImage lazily on the UI thread."""
        with self.lock:
            if not self.data:
                return None
            if self.cached_seq == self.seq and self.cached_qimage is not None:
                return self.cached_qimage
            seq = self.seq
            compressed = self.compressed
            encoding = self.encoding.lower()
            width = self.width
            height = self.height
            step = self.step
            data = self.data

        qimg: Optional[QImage] = None
        try:
            if compressed:
                loaded = QImage.fromData(data)
                if not loaded.isNull():
                    qimg = loaded
                    width, height = loaded.width(), loaded.height()
                elif HAS_CV2:
                    arr = np.frombuffer(data, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        h, w, ch = rgb.shape
                        qimg = QImage(
                            rgb.data, w, h, ch * w, QImage.Format_RGB888
                        ).copy()
                        width, height = w, h
            else:
                if width <= 0 or height <= 0:
                    return None
                if encoding == "rgb8":
                    stride = step or width * 3
                    qimg = QImage(data, width, height, stride, QImage.Format_RGB888).copy()
                elif encoding == "bgr8":
                    stride = step or width * 3
                    arr = np.frombuffer(data, dtype=np.uint8).reshape((height, stride))
                    rgb = np.ascontiguousarray(arr[:, : width * 3].reshape((height, width, 3))[:, :, ::-1])
                    qimg = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
                elif encoding == "rgba8":
                    stride = step or width * 4
                    qimg = QImage(data, width, height, stride, QImage.Format_RGBA8888).copy()
                elif encoding == "bgra8":
                    stride = step or width * 4
                    arr = np.frombuffer(data, dtype=np.uint8).reshape((height, stride))
                    rgba = arr[:, : width * 4].reshape((height, width, 4))
                    rgb = np.ascontiguousarray(rgba[:, :, [2, 1, 0]])
                    qimg = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
                elif encoding in ("mono8", "8uc1"):
                    stride = step or width
                    qimg = QImage(data, width, height, stride, QImage.Format_Grayscale8).copy()
                elif encoding in ("16uc1", "mono16"):
                    arr = np.frombuffer(data, dtype=np.uint16).reshape((height, width))
                    finite_max = float(np.max(arr)) if arr.size else 1.0
                    scale = 255.0 / max(finite_max, 1.0)
                    gray = np.clip(arr.astype(np.float32) * scale, 0, 255).astype(np.uint8)
                    if HAS_CV2:
                        color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                        qimg = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
                    else:
                        gray_c = np.ascontiguousarray(gray)
                        qimg = QImage(gray_c.data, width, height, width, QImage.Format_Grayscale8).copy()
                elif encoding == "32fc1":
                    arr = np.frombuffer(data, dtype=np.float32).reshape((height, width))
                    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                    vmax = float(np.percentile(clean[clean > 0], 98)) if np.any(clean > 0) else 1.0
                    gray = np.clip(clean / max(vmax, 1e-3) * 255.0, 0, 255).astype(np.uint8)
                    if HAS_CV2:
                        color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                        qimg = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888).copy()
                    else:
                        gray_c = np.ascontiguousarray(gray)
                        qimg = QImage(gray_c.data, width, height, width, QImage.Format_Grayscale8).copy()
        except Exception:
            return None

        if qimg is not None:
            with self.lock:
                self.cached_seq = seq
                self.cached_qimage = qimg
                if compressed:
                    self.width = width
                    self.height = height
        return qimg


class RosBridge(QObject):
    """Thread-safe ROS 2 interface for Taluy GUI (no subprocess topic echoing)."""

    service_started = pyqtSignal(str, str)
    service_finished = pyqtSignal(str, bool, str)
    event_logged = pyqtSignal(str, str, str)  # level, message, HH:MM:SS

    WARNING_VOLTAGE = 15.2
    CRITICAL_VOLTAGE = 14.8

    def __init__(self, offline: bool = False, parent=None):
        super().__init__(parent)
        self.offline = offline or not HAS_ROS
        self.node = None
        self.executor = None
        self._spin_thread: Optional[threading.Thread] = None
        self._service_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="taluy_srv")
        self._clients: Dict[Tuple[Any, str], Any] = {}
        self._clients_lock = threading.Lock()
        self._srv_cb_group = None
        self._shutting_down = False

        # Control loop states
        self._enable_publishing = False
        self._enable_thread: Optional[threading.Thread] = None
        self._vel_publishing = False
        self._vel_thread: Optional[threading.Thread] = None
        self._current_twist_data = (0.0, 0.0, 0.0, 0.0)
        self._thruster_testing = False
        self._thruster_thread: Optional[threading.Thread] = None
        self._teleop_process: Optional[subprocess.Popen] = None
        self._control_lock = threading.Lock()

        # Publishers
        self._enable_pub = None
        self._thruster_pub = None
        self._cmd_vel_pub = None

        # Default topic configuration
        self.namespace = "taluy"
        self.topics: Dict[str, str] = {}
        self.monitors: Dict[str, TopicMonitor] = {}
        self.frames: Dict[str, RawFrameBuffer] = {}
        self.mode_label = "AUTO: POOL"
        self._last_clock_check = 0.0
        self.events: deque = deque(maxlen=60)

        if not self.offline:
            self._init_ros()
        else:
            self._init_defaults()
            self._init_monitors()
            self.log_event("warn", "Offline test modu aktif — ROS 2 bağlantısı simüle edilmiyor.")

    def _init_defaults(self):
        ns = self.namespace
        self.topics = {
            "imu": normalize_topic(f"{ns}/sensors/imu/data"),
            "depth": normalize_topic(f"{ns}/sensors/external_pressure_sensor/depth"),
            "dvl_connection": normalize_topic(f"{ns}/sensors/dvl/connection_status"),
            "dvl_validity": normalize_topic(f"{ns}/sensors/dvl/is_valid"),
            "power": normalize_topic(f"{ns}/mainboard/power_sensor/power"),
            "propulsion": normalize_topic(f"{ns}/propulsion_board/status"),
            "cam_front": normalize_topic(f"{ns}/cameras/cam_front/image_raw"),
            "cam_bottom": normalize_topic(f"{ns}/cameras/cam_bottom/image_raw"),
            "cam_torpedo": normalize_topic(f"{ns}/cameras/cam_torpedo/image_raw"),
            "cam_realsense": normalize_topic(f"{ns}/camera/depth/image_rect_raw"),
            "det_front": "/yolo_image_front/compressed",
            "det_bottom": "/yolo_image_bottom/compressed",
            "det_mask": "/yolo_image_seg/compressed",
            "det_torpedo": "/yolo_image_torpedo/compressed",
        }

    def _init_monitors(self):
        for key, topic in self.topics.items():
            window = 4.0 if key == "dvl_connection" else 3.0
            self.monitors[key] = TopicMonitor(topic=topic, window_sec=window)
        for cam_key in (
            "cam_front",
            "cam_bottom",
            "cam_torpedo",
            "cam_realsense",
            "det_front",
            "det_bottom",
            "det_mask",
            "det_torpedo",
        ):
            self.frames[cam_key] = RawFrameBuffer()

    def _init_ros(self):
        auv_ros.init()
        self.node = rclpy.create_node("taluy_gui_node")
        auv_ros.set_node(self.node)
        self._srv_cb_group = ReentrantCallbackGroup()

        self.namespace = str(get_param(self.node, "~vehicle_namespace", "taluy")).strip("/") or "taluy"
        use_sim = bool(self.node.get_parameter("use_sim_time").value)
        self.mode_label = "AUTO: SIM" if use_sim else "AUTO: POOL"

        realsense_default = (
            f"{self.namespace}/camera/depth/image_raw"
            if use_sim
            else f"{self.namespace}/camera/depth/image_rect_raw"
        )
        self.topics = {
            "imu": normalize_topic(get_param(self.node, "~topic_imu", f"{self.namespace}/sensors/imu/data")),
            "depth": normalize_topic(
                get_param(self.node, "~topic_pressure", f"{self.namespace}/sensors/external_pressure_sensor/depth")
            ),
            "dvl_connection": normalize_topic(
                get_param(
                    self.node, "~topic_dvl_connection", f"{self.namespace}/sensors/dvl/connection_status"
                )
            ),
            "dvl_validity": normalize_topic(
                get_param(self.node, "~topic_dvl_validity", f"{self.namespace}/sensors/dvl/is_valid")
            ),
            "power": normalize_topic(f"{self.namespace}/mainboard/power_sensor/power"),
            "propulsion": normalize_topic(f"{self.namespace}/propulsion_board/status"),
            "cam_front": normalize_topic(
                get_param(self.node, "~topic_camera_front", f"{self.namespace}/cameras/cam_front/image_raw")
            ),
            "cam_bottom": normalize_topic(
                get_param(self.node, "~topic_camera_bottom", f"{self.namespace}/cameras/cam_bottom/image_raw")
            ),
            "cam_torpedo": normalize_topic(
                get_param(
                    self.node, "~topic_camera_torpedo", f"{self.namespace}/cameras/cam_torpedo/image_raw"
                )
            ),
            "cam_realsense": normalize_topic(
                get_param(self.node, "~topic_camera_realsense", realsense_default)
            ),
            "det_front": normalize_topic(
                get_param(self.node, "~topic_detection_front", "/yolo_image_front/compressed")
            ),
            "det_bottom": normalize_topic(
                get_param(self.node, "~topic_detection_bottom", "/yolo_image_bottom/compressed")
            ),
            "det_mask": normalize_topic(
                get_param(self.node, "~topic_detection_mask", "/yolo_image_seg/compressed")
            ),
            "det_torpedo": normalize_topic(
                get_param(self.node, "~topic_detection_torpedo", "/yolo_image_torpedo/compressed")
            ),
        }
        self._init_monitors()

        # BEST_EFFORT receives from both RELIABLE and BEST_EFFORT publishers in DDS.
        sensor_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        cam_qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        # Publishers (relative names honor launch <remap>)
        self._enable_pub = self.node.create_publisher(Bool, "enable", 10)
        self._thruster_pub = self.node.create_publisher(UInt16MultiArray, "drive_pulse", 10)
        self._cmd_vel_pub = self.node.create_publisher(Twist, "cmd_vel", 10)

        # Direct topic subscriptions (no subprocesses)
        self.node.create_subscription(Imu, self.topics["imu"], self._on_imu, sensor_qos)
        self.node.create_subscription(Float32, self.topics["depth"], self._on_depth, sensor_qos)
        self.node.create_subscription(Bool, self.topics["dvl_connection"], self._on_dvl_connection, sensor_qos)
        self.node.create_subscription(Bool, self.topics["dvl_validity"], self._on_dvl_validity, sensor_qos)
        self.node.create_subscription(BatteryState, "power", self._on_power, sensor_qos)
        self.node.create_subscription(Bool, "propulsion_board/status", self._on_propulsion, sensor_qos)

        for key in ("cam_front", "cam_bottom", "cam_torpedo", "cam_realsense"):
            if key == "cam_torpedo" or key == "cam_realsense":
                if self.namespace == "taluy_mini":
                    continue
            self.node.create_subscription(
                Image,
                self.topics[key],
                lambda msg, k=key: self._on_image(k, msg),
                cam_qos,
            )

        for key in ("det_front", "det_bottom", "det_mask", "det_torpedo"):
            self.node.create_subscription(
                CompressedImage,
                self.topics[key],
                lambda msg, k=key: self._on_compressed_image(k, msg),
                cam_qos,
            )

        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True, name="taluy_ros_spin")
        self._spin_thread.start()

        self._prewarm_service_clients()

        sub_count = 6 + (4 if self.namespace != "taluy_mini" else 2) + 4
        self.log_event("ok", f"ROS 2 node başlatıldı — {sub_count} topic doğrudan aboneliğe alındı.")

    def _prewarm_service_clients(self):
        """Pre-create all ROS 2 service clients at startup so DDS discovery completes before first click."""
        if self.offline or self.node is None:
            return
        specs = (
            (CalibrateIMU, "calibrate_imu"),
            (SetDepth, "set_depth"),
            (Empty, "localization_enable"),
            (SetBool, "dvl/enable"),
            (Trigger, "clear_object_transforms"),
            (Trigger, "kde_map/clear"),
            (Trigger, "align_frame/cancel"),
            (Trigger, "reset_odometry"),
            (SetBool, "vision/enable_all_camera_detections"),
            (Trigger, "ball_dropper/drop"),
            (Trigger, "torpedo_1/launch"),
            (Trigger, "torpedo_2/launch"),
            (SetBool, "sim/set_enabled"),
        )
        for srv_type, srv_name in specs:
            try:
                self._get_client(srv_type, srv_name)
            except Exception:
                pass

    def _spin_loop(self):
        try:
            if self.executor is not None:
                self.executor.spin()
        except Exception:
            pass

    def log_event(self, level: str, message: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.events.appendleft((level, message, ts))
        self.event_logged.emit(level, message, ts)

    def is_ros_connected(self) -> bool:
        return not self.offline and self.node is not None and rclpy.ok()

    def get_mode_label(self) -> str:
        if not self.is_ros_connected():
            return "AUTO: OFFLINE" if self.offline else self.mode_label
        now = time.monotonic()
        if now - self._last_clock_check >= 2.0:
            self._last_clock_check = now
            try:
                use_sim = bool(self.node.get_parameter("use_sim_time").value)
                has_clock = self.node.count_publishers("/clock") > 0
                self.mode_label = "AUTO: SIM" if (use_sim or has_clock) else "AUTO: POOL"
            except Exception:
                pass
        return self.mode_label

    def is_sim_mode(self) -> bool:
        return "SIM" in self.get_mode_label()

    # --- Sensor Callbacks ---------------------------------------------------

    def _on_imu(self, msg):
        q = msg.orientation
        w_vec = msg.angular_velocity
        a_vec = msg.linear_acceleration
        values = [q.x, q.y, q.z, q.w, w_vec.x, w_vec.y, w_vec.z, a_vec.x, a_vec.y, a_vec.z]
        has_bad = any(not math.isfinite(v) for v in values)
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) if not has_bad else 0.0
        roll, pitch, yaw = quaternion_to_rpy_deg(q.x, q.y, q.z, q.w) if not has_bad else (0.0, 0.0, 0.0)
        self.monitors["imu"].record(
            {
                "roll": roll,
                "pitch": pitch,
                "yaw": yaw,
                "has_nan": has_bad,
                "q_norm": q_norm,
            }
        )

    def _on_depth(self, msg):
        val = float(msg.data)
        finite = math.isfinite(val)
        in_range = finite and (-30.0 <= val <= 5.0)
        self.monitors["depth"].record({"depth": val, "finite": finite, "in_range": in_range})

    def _on_dvl_connection(self, msg):
        self.monitors["dvl_connection"].record({"connected": bool(msg.data)})

    def _on_dvl_validity(self, msg):
        self.monitors["dvl_validity"].record({"is_valid": bool(msg.data)})

    def _on_power(self, msg):
        voltage = float(msg.voltage) if math.isfinite(msg.voltage) else None
        current = float(msg.current) if math.isfinite(msg.current) else None
        pct = float(msg.percentage) if math.isfinite(msg.percentage) else None
        if pct is not None and 0.0 < pct <= 1.0:
            pct = pct * 100.0
        elif (pct is None or pct <= 0.0) and voltage is not None and voltage > 1.0:
            # 4S LiPo estimate (14.0V = 0%, 16.8V = 100%)
            pct = max(0.0, min(100.0, (voltage - 14.0) / (16.8 - 14.0) * 100.0))
        self.monitors["power"].record(
            {"voltage": voltage, "current": current, "percentage": pct}
        )

    def _on_propulsion(self, msg):
        self.monitors["propulsion"].record({"online": bool(msg.data)})

    def _compute_latency_ms(self, header) -> Optional[float]:
        if self.node is None or header is None:
            return None
        stamp_ns = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
        if stamp_ns <= 0:
            return None
        try:
            now_ns = self.node.get_clock().now().nanoseconds
            diff_ms = (now_ns - stamp_ns) / 1e6
            if 0.0 <= diff_ms <= 5000.0:
                return diff_ms
        except Exception:
            pass
        return None

    def _on_image(self, key: str, msg):
        latency_ms = self._compute_latency_ms(msg.header)
        self.frames[key].update_raw(msg, latency_ms)
        self.monitors[key].record(
            {
                "width": int(msg.width),
                "height": int(msg.height),
                "encoding": str(msg.encoding),
                "latency_ms": latency_ms,
            }
        )

    def _on_compressed_image(self, key: str, msg):
        latency_ms = self._compute_latency_ms(msg.header)
        self.frames[key].update_compressed(msg, latency_ms)
        info = self.frames[key].get_info()
        self.monitors[key].record(
            {
                "width": info["width"],
                "height": info["height"],
                "encoding": str(msg.format),
                "latency_ms": latency_ms,
            }
        )

    # --- Read API for UI ----------------------------------------------------

    def get_snapshot(self, key: str) -> Dict[str, Any]:
        return self.monitors[key].snapshot()

    def get_camera_qimage(self, key: str) -> Optional[QImage]:
        buf = self.frames.get(key)
        if buf is None:
            return None
        return buf.decode_qimage()

    def get_camera_info(self, key: str) -> Dict[str, Any]:
        buf = self.frames.get(key)
        if buf is None:
            return {"has_frame": False, "width": 0, "height": 0, "latency_ms": None}
        return buf.get_info()

    def get_expected_camera_keys(self) -> List[str]:
        if self.namespace == "taluy_mini":
            return ["cam_front", "cam_bottom"]
        return ["cam_front", "cam_bottom", "cam_torpedo", "cam_realsense"]

    # --- Async Service Runner ----------------------------------------------

    def _get_client(self, srv_type, srv_name: str):
        key = (srv_type, srv_name)
        with self._clients_lock:
            client = self._clients.get(key)
            if client is None:
                client = self.node.create_client(
                    srv_type, srv_name, callback_group=self._srv_cb_group
                )
                self._clients[key] = client
            return client

    def call_service_async(
        self,
        action_id: str,
        label: str,
        srv_type: Any,
        srv_name: str,
        request_builder: Optional[Callable[[], Any]] = None,
        timeout_sec: float = 6.0,
        response_formatter: Optional[Callable[[Any], Tuple[bool, str]]] = None,
    ):
        """Execute a ROS 2 service call off the Qt main thread and emit results via signals."""
        self.service_started.emit(action_id, label)

        def _worker():
            if self.offline or self.node is None or not rclpy.ok():
                time.sleep(0.15)
                msg = f"{label}: ROS 2 bağlı değil (offline mod)."
                self.log_event("warn", msg)
                self.service_finished.emit(action_id, False, msg)
                return

            try:
                client = self._get_client(srv_type, srv_name)
                wait_timeout = min(max(timeout_sec, 1.0), 5.0)
                if not client.service_is_ready() and not client.wait_for_service(timeout_sec=wait_timeout):
                    msg = f"{label}: Servis bulunamadı ({srv_name})."
                    self.log_event("fail", msg)
                    self.service_finished.emit(action_id, False, msg)
                    return

                req = request_builder() if request_builder else srv_type.Request()
                future = client.call_async(req)
                done_event = threading.Event()
                future.add_done_callback(lambda _: done_event.set())

                deadline = time.monotonic() + timeout_sec
                while not done_event.is_set() and not self._shutting_down:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        client.remove_pending_request(future)
                        msg = f"{label}: Zaman aşımı ({timeout_sec:.0f} sn)."
                        self.log_event("fail", msg)
                        self.service_finished.emit(action_id, False, msg)
                        return
                    done_event.wait(timeout=min(0.25, remaining))

                if self._shutting_down:
                    return

                result = future.result()
                if result is None:
                    msg = f"{label}: Boş yanıt alındı."
                    self.log_event("fail", msg)
                    self.service_finished.emit(action_id, False, msg)
                    return

                if response_formatter is not None:
                    ok, detail = response_formatter(result)
                elif hasattr(result, "success"):
                    ok = bool(result.success)
                    extra = getattr(result, "message", "")
                    detail = f"{label}: {extra}" if extra else (
                        f"{label} tamamlandı." if ok else f"{label} başarısız."
                    )
                else:
                    ok, detail = True, f"{label} tamamlandı."

                self.log_event("ok" if ok else "fail", detail)
                self.service_finished.emit(action_id, ok, detail)
            except Exception as exc:
                msg = f"{label} hatası: {exc}"
                self.log_event("fail", msg)
                self.service_finished.emit(action_id, False, msg)

        self._service_pool.submit(_worker)

    def calibrate_imu(self, duration: float = 150.0):
        duration = float(duration)
        if self.offline:
            self.call_service_async("calibrate_imu", f"IMU Kalibrasyonu ({duration:.0f}s)", None, "calibrate_imu")
            return

        def _build():
            req = CalibrateIMU.Request()
            req.duration = duration
            return req

        self.call_service_async(
            "calibrate_imu",
            f"IMU Kalibrasyonu ({duration:.0f}s)",
            CalibrateIMU,
            "calibrate_imu",
            request_builder=_build,
            timeout_sec=duration + 15.0,
        )

    def set_depth(self, target_depth: float = 0.0):
        target_depth = float(target_depth)
        label = "Derinlik Sıfırla" if abs(target_depth) < 1e-3 else f"Derinlik Ayarla ({target_depth:.1f}m)"
        if self.offline:
            self.call_service_async("set_depth", label, None, "set_depth")
            return

        def _build():
            req = SetDepth.Request()
            req.target_depth = target_depth
            return req

        self.call_service_async(
            "set_depth",
            label,
            SetDepth,
            "set_depth",
            request_builder=_build,
            timeout_sec=6.0,
        )

    def start_localization(self):
        self.call_service_async(
            "localization_enable",
            "Lokalizasyon Başlat",
            None if self.offline else Empty,
            "localization_enable",
            timeout_sec=6.0,
        )

    def set_dvl_enabled(self, enable: bool):
        label = "DVL Aç" if enable else "DVL Kapat"
        if self.offline:
            self.call_service_async("dvl_enable", label, None, "dvl/enable")
            return

        def _build():
            req = SetBool.Request()
            req.data = bool(enable)
            return req

        self.call_service_async("dvl_enable", label, SetBool, "dvl/enable", request_builder=_build)

    def clear_objects(self):
        """Call both clear_object_transforms and kde_map/clear asynchronously."""
        action_id = "clear_objects"
        label = "Nesneleri & KDE Haritasını Temizle"
        self.service_started.emit(action_id, label)

        def _worker():
            if self.offline or self.node is None or not rclpy.ok():
                msg = f"{label}: ROS 2 bağlı değil (offline mod)."
                self.log_event("warn", msg)
                self.service_finished.emit(action_id, False, msg)
                return

            results = []
            for srv_name in ("clear_object_transforms", "kde_map/clear"):
                try:
                    client = self._get_client(Trigger, srv_name)
                    if not client.wait_for_service(timeout_sec=2.5):
                        results.append((srv_name, False, "servis yok"))
                        continue
                    future = client.call_async(Trigger.Request())
                    ev = threading.Event()
                    future.add_done_callback(lambda _: ev.set())
                    if not ev.wait(timeout=5.0):
                        client.remove_pending_request(future)
                        results.append((srv_name, False, "zaman aşımı"))
                        continue
                    resp = future.result()
                    results.append((srv_name, bool(resp.success), getattr(resp, "message", "")))
                except Exception as exc:
                    results.append((srv_name, False, str(exc)))

            all_ok = all(ok for _, ok, _ in results)
            summary = " | ".join(
                f"{name}: {'OK' if ok else (msg or 'FAIL')}" for name, ok, msg in results
            )
            self.log_event("ok" if all_ok else "fail", summary)
            self.service_finished.emit(action_id, all_ok, summary)

        self._service_pool.submit(_worker)

    def cancel_alignment(self):
        self.call_service_async(
            "cancel_align",
            "Hizalamayı İptal Et",
            None if self.offline else Trigger,
            "align_frame/cancel",
        )

    def reset_pose(self):
        self.call_service_async(
            "reset_pose",
            "Odometri / Poz Sıfırla",
            None if self.offline else Trigger,
            "reset_odometry",
        )

    def set_all_vision_enabled(self, enable: bool):
        label = "Tüm Detection Aç" if enable else "Tüm Detection Kapat"
        if self.offline:
            self.call_service_async("vision_all", label, None, "vision/enable_all_camera_detections")
            return

        def _build():
            req = SetBool.Request()
            req.data = bool(enable)
            return req

        self.call_service_async(
            "vision_all",
            label,
            SetBool,
            "vision/enable_all_camera_detections",
            request_builder=_build,
        )

    def drop_ball(self):
        self.call_service_async(
            "drop_ball",
            "Top Bırak (Ball Dropper)",
            None if self.offline else Trigger,
            "ball_dropper/drop",
        )

    def launch_torpedo(self, torpedo_id: str):
        label = f"{torpedo_id.replace('_', ' ').title()} Ateşle"
        self.call_service_async(
            torpedo_id,
            label,
            None if self.offline else Trigger,
            f"{torpedo_id}/launch",
        )

    # --- Safe Publishers & Teleop -------------------------------------------

    def _call_sim_set_enabled_async(self, enable: bool):
        """Toggle simulation enable service if present (silent no-op on real robot)."""
        if not self.is_ros_connected():
            return

        def _worker():
            try:
                client = self._get_client(SetBool, "sim/set_enabled")
                wait_sec = 2.0 if self.is_sim_mode() else 0.5
                if not client.service_is_ready() and not client.wait_for_service(timeout_sec=wait_sec):
                    return
                req = SetBool.Request()
                req.data = bool(enable)
                future = client.call_async(req)
                ev = threading.Event()
                future.add_done_callback(lambda _: ev.set())
                if not ev.wait(timeout=2.0):
                    client.remove_pending_request(future)
            except Exception:
                pass

        self._service_pool.submit(_worker)

    def _publish_disarm_once(self):
        if self._enable_pub is not None:
            self._enable_pub.publish(Bool(data=False))
        if self._cmd_vel_pub is not None:
            self._cmd_vel_pub.publish(Twist())
        if self._thruster_pub is not None:
            # sim_pwm_to_force maps PWM 0 to full reverse force[0]; 1500 is neutral zero thrust in sim.
            neutral = 1500 if self.is_sim_mode() else 0
            self._thruster_pub.publish(UInt16MultiArray(data=[neutral] * 8))

    def kill_and_disarm(self):
        """Immediately stop all active motion loops, cancel sim enable, and disarm thrusters."""
        with self._control_lock:
            self._enable_publishing = False
            self._vel_publishing = False
            self._thruster_testing = False
            self._current_twist_data = (0.0, 0.0, 0.0, 0.0)

        # Terminate teleop launch process if running from this GUI
        if self._teleop_process is not None and self._teleop_process.poll() is None:
            self.stop_teleop()

        if self.is_ros_connected():
            try:
                self._publish_disarm_once()
            except Exception as exc:
                self.log_event("fail", f"Kill/Disarm yayın hatası: {exc}")
                self.service_finished.emit("kill", False, f"Disarm hatası: {exc}")
                return

        def _worker():
            sim_disabled = False
            if self.is_ros_connected():
                # 1. Disable sim_hardware_mocks publisher (otherwise it re-publishes enable=True at 10 Hz)
                try:
                    sim_client = self._get_client(SetBool, "sim/set_enabled")
                    sim_wait = 2.0 if self.is_sim_mode() else 0.5
                    if sim_client.service_is_ready() or sim_client.wait_for_service(timeout_sec=sim_wait):
                        req = SetBool.Request()
                        req.data = False
                        future = sim_client.call_async(req)
                        ev = threading.Event()
                        future.add_done_callback(lambda _: ev.set())
                        if ev.wait(timeout=2.0):
                            resp = future.result()
                            sim_disabled = bool(resp and resp.success)
                        else:
                            sim_client.remove_pending_request(future)
                except Exception:
                    pass

                # 2. Cancel active frame alignment if running
                try:
                    align_client = self._get_client(Trigger, "align_frame/cancel")
                    if align_client.service_is_ready() or align_client.wait_for_service(timeout_sec=1.0):
                        future = align_client.call_async(Trigger.Request())
                        ev = threading.Event()
                        future.add_done_callback(lambda _: ev.set())
                        if not ev.wait(timeout=2.0):
                            align_client.remove_pending_request(future)
                except Exception:
                    pass

                # 3. Send a 5-step disarm burst (every 50 ms) to override transient commands
                for _ in range(5):
                    if self._shutting_down or not self.is_ros_connected():
                        break
                    try:
                        self._publish_disarm_once()
                    except Exception:
                        break
                    time.sleep(0.05)

            neutral = 1500 if self.is_sim_mode() else 0
            suffix = ", sim/set_enabled=False" if sim_disabled else ""
            msg = f"Thruster Kill / Disarm uygulandı — enable=False, drive_pulse={neutral}{suffix}."
            self.log_event("warn", msg)
            self.service_finished.emit("kill", True, msg)

        self._service_pool.submit(_worker)

    def start_enable_publishing(self):
        if self._enable_publishing:
            return
        self._enable_publishing = True
        self._call_sim_set_enabled_async(True)
        self.log_event("ok", "Kontrol enable yayını başlatıldı (20 Hz).")

        def _loop():
            if not self.is_ros_connected():
                return
            rate = Rate(self.node, 20)
            while self._enable_publishing and not self._shutting_down and rclpy.ok():
                try:
                    self._enable_pub.publish(Bool(data=True))
                except Exception:
                    break
                rate.sleep()

        self._enable_thread = threading.Thread(target=_loop, daemon=True)
        self._enable_thread.start()

    def stop_enable_publishing(self):
        self._enable_publishing = False
        self._call_sim_set_enabled_async(False)
        if self.is_ros_connected() and self._enable_pub is not None:
            try:
                self._enable_pub.publish(Bool(data=False))
            except Exception:
                pass
        self.log_event("warn", "Kontrol enable yayını durduruldu.")

    def start_manual_velocity(self, lx: float, ly: float, lz: float, az: float):
        with self._control_lock:
            self._current_twist_data = (float(lx), float(ly), float(lz), float(az))
            if self._vel_publishing:
                return
            self._vel_publishing = True

        def _loop():
            if not self.is_ros_connected():
                return
            rate = Rate(self.node, 20)
            while self._vel_publishing and not self._shutting_down and rclpy.ok():
                with self._control_lock:
                    vx, vy, vz, wz = self._current_twist_data
                msg = Twist()
                msg.linear.x = vx
                msg.linear.y = vy
                msg.linear.z = vz
                msg.angular.z = wz
                try:
                    self._cmd_vel_pub.publish(msg)
                except Exception:
                    break
                rate.sleep()

        self._vel_thread = threading.Thread(target=_loop, daemon=True)
        self._vel_thread.start()

    def stop_manual_velocity(self):
        with self._control_lock:
            self._vel_publishing = False
            self._current_twist_data = (0.0, 0.0, 0.0, 0.0)
        if self.is_ros_connected() and self._cmd_vel_pub is not None:
            try:
                self._cmd_vel_pub.publish(Twist())
            except Exception:
                pass

    def run_thruster_test(self, duration_sec: float = 1.0, pulse: int = 1600):
        with self._control_lock:
            if self._thruster_testing:
                return
            self._thruster_testing = True

        self.service_started.emit("thruster_test", f"Thruster Testi ({duration_sec:.1f}s)")
        self.log_event("warn", f"Thruster testi başladı ({duration_sec:.1f}s, PWM={pulse}).")

        def _worker():
            try:
                if not self.is_ros_connected():
                    time.sleep(min(duration_sec, 0.3))
                    msg = "Thruster testi (offline mod) simüle edildi."
                    self.log_event("warn", msg)
                    self.service_finished.emit("thruster_test", False, msg)
                    return

                cmd = UInt16MultiArray(data=[int(pulse)] * 8)
                deadline = time.monotonic() + duration_sec
                rate = Rate(self.node, 20)
                while (
                    self._thruster_testing
                    and not self._shutting_down
                    and time.monotonic() < deadline
                    and rclpy.ok()
                ):
                    self._thruster_pub.publish(cmd)
                    rate.sleep()

                stop_cmd = UInt16MultiArray(data=[0] * 8)
                self._thruster_pub.publish(stop_cmd)
                msg = "Thruster testi tamamlandı — tüm motorlar durduruldu."
                self.log_event("ok", msg)
                self.service_finished.emit("thruster_test", True, msg)
            except Exception as exc:
                msg = f"Thruster testi hatası: {exc}"
                self.log_event("fail", msg)
                self.service_finished.emit("thruster_test", False, msg)
            finally:
                with self._control_lock:
                    self._thruster_testing = False

        self._thruster_thread = threading.Thread(target=_worker, daemon=True)
        self._thruster_thread.start()

    def start_teleop(self, controller: str = "ps5"):
        if self._teleop_process is not None and self._teleop_process.poll() is None:
            self.log_event("warn", "Teleop zaten çalışıyor.")
            return
        cmd = ["ros2", "launch", "auv_teleop", "start_teleop.launch"]
        if self.is_ros_connected():
            cmd.append(sim_time_arg(self.node))
        if controller == "xbox":
            cmd.append("controller:=xbox")
        try:
            self._teleop_process = subprocess.Popen(cmd)
            self.log_event("ok", f"Teleop başlatıldı ({controller.upper()}).")
        except Exception as exc:
            self.log_event("fail", f"Teleop başlatılamadı: {exc}")

    def stop_teleop(self):
        proc = self._teleop_process
        if proc is None or proc.poll() is not None:
            self._teleop_process = None
            self.log_event("warn", "Durdurulacak aktif teleop süreci yok.")
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            self._teleop_process = None
            self.log_event("ok", "Teleop durduruldu.")

    def open_rqt_image_view(self):
        try:
            subprocess.Popen(["rqt", "-s", "rqt_image_view"])
            self.log_event("ok", "rqt_image_view başlatıldı.")
        except Exception as exc:
            self.log_event("fail", f"rqt_image_view açılamadı: {exc}")

    def shutdown(self):
        self._shutting_down = True
        self._enable_publishing = False
        self._vel_publishing = False
        self._thruster_testing = False
        if self._teleop_process is not None and self._teleop_process.poll() is None:
            try:
                self._teleop_process.terminate()
                self._teleop_process.wait(timeout=1.5)
            except Exception:
                try:
                    self._teleop_process.kill()
                except Exception:
                    pass
            self._teleop_process = None
        try:
            self._service_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        if self.executor is not None:
            try:
                self.executor.shutdown(timeout_sec=0.5)
            except Exception:
                pass
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
        if not self.offline and HAS_ROS:
            try:
                if rclpy.ok():
                    rclpy.try_shutdown()
            except Exception:
                pass
