#!/usr/bin/env python3
"""Unified Taluy AUV Operator Panel — 4-page Obsidian dark GUI."""

from datetime import datetime
import os
from pathlib import Path
import signal
import sys

# Allow importing sibling scripts when launched via ROS 2 lib/auv_teleop
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from dry_test_tab import DryTestTab
from gui_theme import (
    APP_STYLESHEET,
    BG_ELEVATED,
    BORDER_SUBTLE,
    CardFrame,
    GREEN,
    PINK,
    RED,
    SidebarNavButton,
    StatusPill,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    make_font,
)
from mission_builder_tab import MissionBuilderTab
from overview_tab import OverviewTab
from ros_bridge import RosBridge


def _find_logo_path() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory

        candidate = Path(get_package_share_directory("auv_teleop")) / "images" / "auv_logo.png"
        if candidate.is_file():
            return str(candidate)
    except Exception:
        pass
    local = Path(__file__).resolve().parent.parent / "images" / "auv_logo.png"
    return str(local) if local.is_file() else ""


class TaluyMainWindow(QMainWindow):
    """Single unified operator window (no Pool/Sim startup selector)."""

    def __init__(self, bridge: RosBridge):
        super().__init__()
        self.bridge = bridge
        self.setWindowTitle("TALUY AUV — Operatör Paneli")
        self.resize(1380, 840)
        self.setMinimumSize(1120, 680)

        self._dry_summary = (0, 0, 0, 0, "")
        self._active_services = 0

        self._init_ui()
        self._connect_signals()

        # 10 Hz UI update timer (ROS callbacks only store data)
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._refresh_ui)
        self._ui_timer.start(100)
        self._refresh_ui()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- TOP STATUS BAR ---
        top_bar = QFrame()
        top_bar.setObjectName("TopBarFrame")
        top_bar.setFixedHeight(60)
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(16, 0, 18, 0)
        tb.setSpacing(10)

        logo = QLabel()
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignCenter)
        logo_path = _find_logo_path()
        pixmap = QPixmap(logo_path) if logo_path else QPixmap()
        if not pixmap.isNull():
            scaled_logo = pixmap.scaled(26, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            logo.setPixmap(scaled_logo)
            logo.setStyleSheet(
                "background-color: #141923; border: 1px solid #2D3648; border-radius: 9px;"
            )
            self.setWindowIcon(QIcon(pixmap))
        else:
            logo.setText("AUV")
            logo.setFont(make_font(9, bold=True))
            logo.setStyleSheet(
                f"background-color: {TEXT_PRIMARY}; color: #090B10; border-radius: 9px;"
            )
        tb.addWidget(logo)

        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)
        brand_title = QLabel("TALUY AUV")
        brand_title.setFont(make_font(12, bold=True))
        brand_sub = QLabel("Operatör Paneli")
        brand_sub.setFont(make_font(8))
        brand_sub.setStyleSheet(f"color: {TEXT_MUTED};")
        brand_box.addWidget(brand_title)
        brand_box.addWidget(brand_sub)
        tb.addLayout(brand_box)
        tb.addSpacing(8)

        self.pill_ros = StatusPill("ROS 2 Bağlı", "ok", dot=True)
        self.pill_mode = StatusPill(self.bridge.get_mode_label(), "neutral", dot=False)
        tb.addWidget(self.pill_ros)
        tb.addWidget(self.pill_mode)

        tb.addStretch(1)

        self.pill_bat = StatusPill("Batarya  -- V", "neutral", dot=True)
        self.pill_depth = StatusPill("Derinlik  -- m", "neutral", dot=False)
        self.pill_dvl = StatusPill("DVL Kopuk", "fail", dot=True)
        self.pill_dry = StatusPill("Kuru Test --", "neutral", dot=True)
        for p in (self.pill_bat, self.pill_depth, self.pill_dvl, self.pill_dry):
            tb.addWidget(p)

        root.addWidget(top_bar)

        # --- BODY: SIDEBAR + STACKED CONTENT ---
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Sidebar (260 px fixed)
        sidebar = QFrame()
        sidebar.setObjectName("SidebarFrame")
        sidebar.setFixedWidth(256)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(14, 18, 14, 16)
        sb.setSpacing(6)

        sec_tabs = QLabel("SEKMELER")
        sec_tabs.setFont(make_font(8, bold=True))
        sec_tabs.setStyleSheet(f"color: {TEXT_MUTED}; padding-left: 6px; padding-bottom: 4px;")
        sb.addWidget(sec_tabs)

        self.nav_overview = SidebarNavButton("Genel Bakış & Kontrol", "Hazır", "ok")
        self.nav_dry = SidebarNavButton("Kuru Test", "--", "neutral")
        self.nav_mission = SidebarNavButton("Mission Builder")
        self.nav_buttons = [
            self.nav_overview,
            self.nav_dry,
            self.nav_mission,
        ]
        for i, btn in enumerate(self.nav_buttons):
            btn.clicked.connect(lambda idx=i: self.switch_tab(idx))
            sb.addWidget(btn)

        sb.addSpacing(12)
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"background-color: {BORDER_SUBTLE}; max-height: 1px; border: none;")
        sb.addWidget(sep)
        sb.addSpacing(10)

        act_hdr = QHBoxLayout()
        act_lbl = QLabel("HIZLI AKSİYONLAR")
        act_lbl.setFont(make_font(8, bold=True))
        act_lbl.setStyleSheet(f"color: {TEXT_MUTED}; padding-left: 6px;")
        async_lbl = QLabel("Async")
        async_lbl.setFont(make_font(8))
        async_lbl.setStyleSheet(f"color: {TEXT_MUTED}; padding-right: 4px;")
        act_hdr.addWidget(act_lbl)
        act_hdr.addStretch(1)
        act_hdr.addWidget(async_lbl)
        sb.addLayout(act_hdr)

        self.btn_imu_calib = self._make_quick_btn("IMU Kalibrasyonu", "/imu")
        self.btn_depth_zero = self._make_quick_btn("Derinlik Sıfırla", "/depth")
        self.btn_kill = QPushButton("Thruster Kill / Disarm")
        self.btn_kill.setObjectName("DangerBtn")
        self.btn_kill.setMinimumHeight(40)

        sb.addWidget(self.btn_imu_calib)
        sb.addWidget(self.btn_depth_zero)
        sb.addSpacing(4)
        sb.addWidget(self.btn_kill)
        sb.addSpacing(8)

        # Service Status Card
        srv_card = CardFrame()
        srv_v = QVBoxLayout(srv_card)
        srv_v.setContentsMargins(12, 10, 12, 12)
        srv_v.setSpacing(6)
        srv_hdr = QHBoxLayout()
        srv_t = QLabel("Servis Durumu")
        srv_t.setFont(make_font(9, bold=True))
        self.srv_time_lbl = QLabel(datetime.now().strftime("%H:%M:%S"))
        self.srv_time_lbl.setFont(make_font(8, mono=True))
        self.srv_time_lbl.setStyleSheet(f"color: {TEXT_MUTED};")
        srv_hdr.addWidget(srv_t)
        srv_hdr.addStretch(1)
        srv_hdr.addWidget(self.srv_time_lbl)
        srv_v.addLayout(srv_hdr)

        self.srv_msg_lbl = QLabel(
            "Hazır. Servis çağrıları ayrı thread'de çalışır; arayüz donmaz."
        )
        self.srv_msg_lbl.setFont(make_font(8))
        self.srv_msg_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.srv_msg_lbl.setWordWrap(True)
        srv_v.addWidget(self.srv_msg_lbl)
        sb.addWidget(srv_card)

        sb.addStretch(1)

        body.addWidget(sidebar)

        # Right content container holding QStackedWidget
        self.content_container = QWidget()
        c_lay = QVBoxLayout(self.content_container)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)

        self.stack = QStackedWidget()
        self.overview_tab = OverviewTab(self.bridge)
        self.dry_test_tab = DryTestTab(self.bridge)
        self.mission_tab = MissionBuilderTab(self.bridge)

        self.stack.addWidget(self.overview_tab)
        self.stack.addWidget(self.dry_test_tab)
        self.stack.addWidget(self.mission_tab)
        c_lay.addWidget(self.stack)

        body.addWidget(self.content_container, 1)
        root.addLayout(body, 1)

        self.switch_tab(0)

    def _make_quick_btn(self, title: str, right_hint: str) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("QuickActionBtn")
        btn.setMinimumHeight(40)
        lay = QHBoxLayout(btn)
        lay.setContentsMargins(12, 0, 12, 0)
        l_lbl = QLabel(title)
        l_lbl.setFont(make_font(9, bold=True))
        l_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        r_lbl = QLabel(right_hint)
        r_lbl.setFont(make_font(9, mono=True))
        r_lbl.setStyleSheet(f"color: {TEXT_MUTED};")
        r_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        lay.addWidget(l_lbl)
        lay.addStretch(1)
        lay.addWidget(r_lbl)
        return btn

    def _connect_signals(self):
        self.btn_imu_calib.clicked.connect(lambda: self.bridge.calibrate_imu(150.0))
        self.btn_depth_zero.clicked.connect(lambda: self.bridge.set_depth(0.0))
        self.btn_kill.clicked.connect(self.bridge.kill_and_disarm)

        self.bridge.service_started.connect(self._on_service_started)
        self.bridge.service_finished.connect(self._on_service_finished)
        self.dry_test_tab.summary_updated.connect(self._on_dry_summary)
        self.mission_tab.command_copied.connect(
            lambda _: self._set_service_status("SMACH launch komutu panoya kopyalandı.", TEXT_PRIMARY)
        )
        # Sync initial passive dry test summary into top bar & sidebar badge
        self.dry_test_tab._evaluate_checks(passive=True)

    def switch_tab(self, idx: int):
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_buttons):
            btn.set_active(i == idx)
        self._refresh_ui()

    def _set_service_status(self, message: str, color: str = TEXT_SECONDARY):
        self.srv_time_lbl.setText(datetime.now().strftime("%H:%M:%S"))
        self.srv_msg_lbl.setText(message)
        self.srv_msg_lbl.setStyleSheet(f"color: {color};")

    def _on_service_started(self, action_id: str, label: str):
        self._active_services += 1
        self.nav_overview.set_badge("Çalışıyor", "warn")
        self._set_service_status(f"Çalışıyor: {label}...", PINK)

    def _on_service_finished(self, action_id: str, ok: bool, message: str):
        self._active_services = max(0, self._active_services - 1)
        if self._active_services == 0:
            self.nav_overview.set_badge("Hazır" if ok else "Hata", "ok" if ok else "fail")
        self._set_service_status(message, GREEN if ok else RED)

    def _on_dry_summary(self, total: int, passed: int, warned: int, failed: int, first_fail: str):
        self._dry_summary = (total, passed, warned, failed, first_fail)
        if total == 0:
            self.pill_dry.set_status("Kuru Test --", "neutral", dot=True)
            self.nav_dry.set_badge("--", "neutral")
        elif failed > 0:
            self.pill_dry.set_status(f"Kuru Test {failed} Hata", "fail", dot=True)
            self.nav_dry.set_badge(f"{failed}!", "fail")
        elif warned > 0:
            self.pill_dry.set_status(f"Kuru Test PASS {passed}/{total}", "warn", dot=True)
            self.nav_dry.set_badge(f"{passed}/{total}", "warn")
        else:
            self.pill_dry.set_status(f"Kuru Test PASS {passed}/{total}", "ok", dot=True)
            self.nav_dry.set_badge(f"{passed}/{total}", "ok")

    def _refresh_ui(self):
        # Top bar ROS & mode pills
        ros_ok = self.bridge.is_ros_connected()
        self.pill_ros.set_status(
            "ROS 2 Bağlı" if ros_ok else ("Offline Mod" if self.bridge.offline else "ROS 2 Yok"),
            "ok" if ros_ok else "amber",
            dot=True,
        )
        self.pill_mode.set_status(self.bridge.get_mode_label(), "neutral", dot=False)

        # Battery pill
        power = self.bridge.get_snapshot("power")
        if power["alive"] and power["payload"].get("voltage") is not None:
            v = power["payload"]["voltage"]
            pct = power["payload"].get("percentage")
            p_txt = f" · %{int(round(pct))}" if pct is not None else ""
            if v < self.bridge.CRITICAL_VOLTAGE:
                b_var = "fail"
            elif v < self.bridge.WARNING_VOLTAGE:
                b_var = "amber"
            else:
                b_var = "neutral"
            self.pill_bat.set_status(f"Batarya  {v:.1f} V{p_txt}", b_var, dot=True)
        else:
            self.pill_bat.set_status("Batarya  -- V", "neutral", dot=True)

        # Depth pill
        depth = self.bridge.get_snapshot("depth")
        if depth["alive"]:
            self.pill_depth.set_status(f"Derinlik  {depth['payload'].get('depth', 0.0):.2f} m", "neutral", dot=False)
        else:
            self.pill_depth.set_status("Derinlik  -- m", "neutral", dot=False)

        # DVL pill
        dvl_conn = self.bridge.get_snapshot("dvl_connection")
        dvl_val = self.bridge.get_snapshot("dvl_validity")
        connected = dvl_conn["alive"] and bool(dvl_conn["payload"].get("connected", False))
        acoustic = dvl_val["alive"] and bool(dvl_val["payload"].get("is_valid", False))
        if connected and acoustic:
            self.pill_dvl.set_status("DVL Aktif", "ok", dot=True)
        elif connected:
            self.pill_dvl.set_status("DVL Bağlı (Kuru)", "warn", dot=True)
        else:
            self.pill_dvl.set_status("DVL Kopuk", "fail", dot=True)

        # Always keep Mission Builder sim flag synced even before user opens that tab
        self.mission_tab.refresh()

        # Update active tab
        current = self.stack.currentWidget()
        if hasattr(current, "refresh") and current is not self.mission_tab:
            current.refresh()

    def closeEvent(self, event):
        self._ui_timer.stop()
        self.bridge.shutdown()
        super().closeEvent(event)


def main():
    offline = "--offline" in sys.argv
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)

    bridge = RosBridge(offline=offline)
    window = TaluyMainWindow(bridge)
    window.show()

    def _handle_sig(sig, frame):
        window.close()
        app.quit()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    # Keep Python signal handlers responsive inside Qt loop
    sig_timer = QTimer()
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start(150)

    exit_code = app.exec_()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
