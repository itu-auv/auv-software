#!/usr/bin/env python3
"""Tab 1: Genel Bakış & Kontrol — live sensor summaries, async services, actuators, teleop & manual control."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui_theme import (
    AMBER,
    BORDER_SUBTLE,
    CardFrame,
    GREEN,
    PINK,
    RED,
    StatusPill,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    make_font,
)


class OverviewTab(QWidget):
    """Unified landing page: 4 live sensor cards + Services & Vehicle Control + Event Log (no camera boxes)."""

    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._event_rows = []
        self._init_ui()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("PageContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(12)

        # Header row
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        title = QLabel("Genel Bakış & Kontrol")
        title.setFont(make_font(19, bold=True))
        subtitle = QLabel(
            "Canlı sensör özetleri, asenkron ROS 2 servisleri ve araç kontrolü — tek ekranda."
        )
        subtitle.setFont(make_font(10))
        subtitle.setStyleSheet(f"color: {TEXT_SECONDARY};")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        info_pill = StatusPill(
            "Doğrudan Topic Aboneliği · 10 Hz UI · Subprocess Yok",
            variant="neutral",
            dot=True,
        )
        header.addWidget(info_pill, 0, Qt.AlignVCenter)
        layout.addLayout(header)

        # Row 1: 4 Live Sensor Summary Cards
        sensor_grid = QGridLayout()
        sensor_grid.setSpacing(12)

        self.imu_card = self._build_sensor_card("IMU", self.bridge.topics["imu"])
        self.depth_card = self._build_sensor_card("Derinlik & Basınç", self.bridge.topics["depth"])
        self.dvl_card = self._build_sensor_card("DVL", self.bridge.topics["dvl_connection"])
        self.power_card = self._build_sensor_card(
            "Güç & Batarya", self.bridge.topics["power"], with_bar=True
        )

        sensor_grid.addWidget(self.imu_card["frame"], 0, 0)
        sensor_grid.addWidget(self.depth_card["frame"], 0, 1)
        sensor_grid.addWidget(self.dvl_card["frame"], 0, 2)
        sensor_grid.addWidget(self.power_card["frame"], 0, 3)
        for col in range(4):
            sensor_grid.setColumnStretch(col, 1)
        layout.addLayout(sensor_grid)

        # Row 2: Two-column Services & Vehicle Control Workspace
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # --- LEFT COLUMN ---
        left = QVBoxLayout()
        left.setSpacing(12)

        # 2a. Depth & IMU Calibration Card
        calib_card = CardFrame()
        calib_v = QVBoxLayout(calib_card)
        calib_v.setContentsMargins(16, 12, 16, 12)
        calib_v.setSpacing(9)
        calib_title = QLabel("Derinlik & IMU Kalibrasyonu")
        calib_title.setFont(make_font(11, bold=True))
        calib_v.addWidget(calib_title)

        calib_grid = QGridLayout()
        calib_grid.setSpacing(8)

        d_lbl = QLabel("Hedef Derinlik (m):")
        d_lbl.setFont(make_font(9))
        d_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(-3.0, 0.0)
        self.depth_spin.setValue(-1.0)
        self.depth_spin.setSingleStep(0.1)
        self.depth_spin.setDecimals(1)
        set_depth_btn = QPushButton("Set Depth")
        set_depth_btn.setObjectName("PrimaryBtn")
        set_depth_btn.setMinimumWidth(124)
        set_depth_btn.clicked.connect(lambda: self.bridge.set_depth(self.depth_spin.value()))

        calib_grid.addWidget(d_lbl, 0, 0)
        calib_grid.addWidget(self.depth_spin, 0, 1)
        calib_grid.addWidget(set_depth_btn, 0, 2)

        i_lbl = QLabel("IMU Süresi (sn):")
        i_lbl.setFont(make_font(9))
        i_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.imu_spin = QDoubleSpinBox()
        self.imu_spin.setRange(1.0, 600.0)
        self.imu_spin.setValue(150.0)
        self.imu_spin.setSingleStep(30.0)
        self.imu_spin.setDecimals(1)
        imu_btn = QPushButton("Calibrate IMU")
        imu_btn.setMinimumWidth(124)
        imu_btn.clicked.connect(lambda: self.bridge.calibrate_imu(self.imu_spin.value()))

        calib_grid.addWidget(i_lbl, 1, 0)
        calib_grid.addWidget(self.imu_spin, 1, 1)
        calib_grid.addWidget(imu_btn, 1, 2)
        calib_grid.setColumnStretch(1, 1)
        calib_v.addLayout(calib_grid)
        left.addWidget(calib_card)

        # 2b. ROS 2 Services Grid (3x3)
        srv_card = CardFrame()
        srv_v = QVBoxLayout(srv_card)
        srv_v.setContentsMargins(16, 12, 16, 12)
        srv_v.setSpacing(9)
        srv_hdr = QHBoxLayout()
        srv_title = QLabel("ROS 2 Servisleri")
        srv_title.setFont(make_font(11, bold=True))
        srv_badge = StatusPill("Async", variant="neutral", dot=False, compact=True)
        srv_hdr.addWidget(srv_title)
        srv_hdr.addStretch(1)
        srv_hdr.addWidget(srv_badge)
        srv_v.addLayout(srv_hdr)

        grid = QGridLayout()
        grid.setSpacing(8)
        buttons = [
            ("Start Localization", self.bridge.start_localization, 0, 0),
            ("Enable DVL", lambda: self.bridge.set_dvl_enabled(True), 0, 1),
            ("Disable DVL", lambda: self.bridge.set_dvl_enabled(False), 0, 2),
            ("Clear Objects && KDE", self.bridge.clear_objects, 1, 0),
            ("Cancel Alignment", self.bridge.cancel_alignment, 1, 1),
            ("Reset Pose", self.bridge.reset_pose, 1, 2),
            ("Enable All Vision", lambda: self.bridge.set_all_vision_enabled(True), 2, 0),
            ("Disable All Vision", lambda: self.bridge.set_all_vision_enabled(False), 2, 1),
            ("rqt_image_view Aç", self.bridge.open_rqt_image_view, 2, 2),
        ]
        for label, cb, r, c in buttons:
            b = QPushButton(label)
            b.setMinimumHeight(36)
            b.clicked.connect(cb)
            grid.addWidget(b, r, c)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        srv_v.addLayout(grid)
        left.addWidget(srv_card)

        # 2c. Safety-locked Actuators
        act_card = CardFrame()
        act_v = QVBoxLayout(act_card)
        act_v.setContentsMargins(16, 12, 16, 12)
        act_v.setSpacing(9)
        act_hdr = QHBoxLayout()
        act_title = QLabel("Aktüatörler (Güvenlik Kilitli)")
        act_title.setFont(make_font(11, bold=True))
        self.act_unlock = QCheckBox("Kilidi Aç")
        self.act_unlock.setStyleSheet(f"color: {PINK}; font-weight: 600;")
        self.act_unlock.stateChanged.connect(self._toggle_actuators)
        act_hdr.addWidget(act_title)
        act_hdr.addStretch(1)
        act_hdr.addWidget(self.act_unlock)
        act_v.addLayout(act_hdr)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.drop_btn = QPushButton("Drop Ball")
        self.torp1_btn = QPushButton("Fire Torpedo 1")
        self.torp2_btn = QPushButton("Fire Torpedo 2")
        self.drop_btn.clicked.connect(self.bridge.drop_ball)
        self.torp1_btn.clicked.connect(lambda: self.bridge.launch_torpedo("torpedo_1"))
        self.torp2_btn.clicked.connect(lambda: self.bridge.launch_torpedo("torpedo_2"))
        for b in (self.drop_btn, self.torp1_btn, self.torp2_btn):
            b.setEnabled(False)
            b.setMinimumHeight(34)
            act_row.addWidget(b, 1)
        act_v.addLayout(act_row)
        left.addWidget(act_card)

        cols.addLayout(left, 3)

        # --- RIGHT COLUMN ---
        right = QVBoxLayout()
        right.setSpacing(12)

        # 2d. Teleoperation & Thruster Test
        teleop_card = CardFrame()
        teleop_v = QVBoxLayout(teleop_card)
        teleop_v.setContentsMargins(16, 12, 16, 12)
        teleop_v.setSpacing(9)
        t_title = QLabel("Teleoperation & Kontrol")
        t_title.setFont(make_font(11, bold=True))
        teleop_v.addWidget(t_title)

        t_row1 = QHBoxLayout()
        self.xbox_check = QCheckBox("Xbox (kapalıysa PS5)")
        start_teleop_btn = QPushButton("Start Teleop")
        start_teleop_btn.setMinimumHeight(34)
        start_teleop_btn.clicked.connect(
            lambda: self.bridge.start_teleop("xbox" if self.xbox_check.isChecked() else "ps5")
        )
        stop_teleop_btn = QPushButton("Stop Teleop")
        stop_teleop_btn.setMinimumHeight(34)
        stop_teleop_btn.clicked.connect(self.bridge.stop_teleop)
        t_row1.addWidget(self.xbox_check)
        t_row1.addStretch(1)
        t_row1.addWidget(start_teleop_btn)
        t_row1.addWidget(stop_teleop_btn)
        teleop_v.addLayout(t_row1)

        t_row2 = QHBoxLayout()
        t_row2.setSpacing(8)
        en_btn = QPushButton("Enable Control (20 Hz)")
        en_btn.setObjectName("GreenToggleBtn")
        en_btn.setMinimumHeight(36)
        en_btn.clicked.connect(self.bridge.start_enable_publishing)
        dis_btn = QPushButton("Disable Control")
        dis_btn.setMinimumHeight(36)
        dis_btn.clicked.connect(self.bridge.stop_enable_publishing)
        t_row2.addWidget(en_btn, 1)
        t_row2.addWidget(dis_btn, 1)
        teleop_v.addLayout(t_row2)

        thr_btn = QPushButton("Test Thrusters (1 sn · PWM 1600)")
        thr_btn.setObjectName("DangerBtn")
        thr_btn.setMinimumHeight(34)
        thr_btn.clicked.connect(self._confirm_thruster_test)
        teleop_v.addWidget(thr_btn)
        right.addWidget(teleop_card)

        # 2e. Manual cmd_vel directional pad
        pad_card = CardFrame()
        pad_v = QVBoxLayout(pad_card)
        pad_v.setContentsMargins(16, 12, 16, 12)
        pad_v.setSpacing(9)
        p_title = QLabel("Manuel Kontrol (Basılı Tut → cmd_vel)")
        p_title.setFont(make_font(11, bold=True))
        pad_v.addWidget(p_title)

        pad_grid = QGridLayout()
        pad_grid.setSpacing(6)
        dirs = [
            ("▲", (1, 0, 0, 0), 0, 1, True),
            ("◄", (0, 1, 0, 0), 1, 0, True),
            ("►", (0, -1, 0, 0), 1, 2, True),
            ("▼", (-1, 0, 0, 0), 2, 1, True),
            ("Up", (0, 0, 1, 0), 0, 4, True),
            ("Down", (0, 0, -1, 0), 2, 4, True),
            ("Yaw L", (0, 0, 0, 1), 1, 3, False),
            ("Yaw R", (0, 0, 0, -1), 1, 5, False),
        ]
        for text, vec, r, c, is_lin in dirs:
            b = QPushButton(text)
            b.setMinimumSize(58, 42)
            b.pressed.connect(lambda v=vec, lin=is_lin: self._press_vel(v, lin))
            b.released.connect(self.bridge.stop_manual_velocity)
            pad_grid.addWidget(b, r, c)
        pad_v.addLayout(pad_grid)

        spd_row = QHBoxLayout()
        spd_row.setSpacing(8)
        lin_lbl = QLabel("Linear:")
        lin_lbl.setFont(make_font(9))
        lin_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.lin_spin = QDoubleSpinBox()
        self.lin_spin.setRange(0.1, 0.4)
        self.lin_spin.setSingleStep(0.1)
        self.lin_spin.setValue(0.2)
        ang_lbl = QLabel("Angular:")
        ang_lbl.setFont(make_font(9))
        ang_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.ang_spin = QDoubleSpinBox()
        self.ang_spin.setRange(0.1, 0.4)
        self.ang_spin.setSingleStep(0.1)
        self.ang_spin.setValue(0.2)
        spd_row.addWidget(lin_lbl)
        spd_row.addWidget(self.lin_spin, 1)
        spd_row.addSpacing(6)
        spd_row.addWidget(ang_lbl)
        spd_row.addWidget(self.ang_spin, 1)
        pad_v.addLayout(spd_row)
        right.addWidget(pad_card)

        cols.addLayout(right, 2)
        layout.addLayout(cols)

        # Row 3: Compact Event & Service Log Card
        events_card = CardFrame()
        events_card.setMinimumWidth(0)
        events_layout = QVBoxLayout(events_card)
        events_layout.setContentsMargins(16, 11, 16, 11)
        events_layout.setSpacing(7)

        ev_hdr = QHBoxLayout()
        ev_title = QLabel("Son Sistem & Servis Olayları")
        ev_title.setFont(make_font(11, bold=True))
        ev_sub = QLabel("Zaman damgalı özet kayıt")
        ev_sub.setFont(make_font(9))
        ev_sub.setStyleSheet(f"color: {TEXT_MUTED};")
        ev_hdr.addWidget(ev_title)
        ev_hdr.addStretch(1)
        ev_hdr.addWidget(ev_sub)
        events_layout.addLayout(ev_hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"background-color: {BORDER_SUBTLE}; max-height: 1px; border: none;")
        events_layout.addWidget(sep)

        self.events_container = QVBoxLayout()
        self.events_container.setSpacing(4)
        events_layout.addLayout(self.events_container)
        layout.addWidget(events_card)
        layout.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll)

        self.bridge.event_logged.connect(self._append_event_row)
        for level, msg, ts in reversed(list(self.bridge.events)[:5]):
            self._append_event_row(level, msg, ts)

    def _build_sensor_card(self, title: str, topic: str, with_bar: bool = False):
        frame = CardFrame()
        frame.setMinimumWidth(0)
        frame.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(14, 11, 14, 11)
        vbox.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(6)
        left = QVBoxLayout()
        left.setSpacing(2)
        title_lbl = QLabel(title)
        title_lbl.setFont(make_font(11, bold=True))
        topic_lbl = QLabel(topic)
        topic_lbl.setFont(make_font(8, mono=True))
        topic_lbl.setStyleSheet(f"color: {TEXT_MUTED};")
        topic_lbl.setToolTip(topic)
        topic_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(title_lbl)
        left.addWidget(topic_lbl)
        pill = StatusPill("BEKLİYOR", variant="neutral", dot=False, compact=True)
        top.addLayout(left, 1)
        top.addWidget(pill, 0, Qt.AlignTop)
        vbox.addLayout(top)

        value_lbl = QLabel("--")
        value_lbl.setFont(make_font(11, bold=True))
        value_lbl.setWordWrap(True)
        vbox.addWidget(value_lbl)

        bar = None
        if with_bar:
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                f"QProgressBar {{ background-color: #1E2534; border-radius: 3px; border: none; }}"
                f"QProgressBar::chunk {{ background-color: {GREEN}; border-radius: 3px; }}"
            )
            vbox.addWidget(bar)

        bottom = QHBoxLayout()
        left_foot = QLabel("0.0 Hz")
        left_foot.setFont(make_font(9, bold=True))
        left_foot.setStyleSheet(f"color: {TEXT_MUTED};")
        right_foot = QLabel("--")
        right_foot.setFont(make_font(9, bold=True))
        right_foot.setStyleSheet(f"color: {TEXT_MUTED};")
        bottom.addWidget(left_foot)
        bottom.addStretch(1)
        bottom.addWidget(right_foot)
        vbox.addLayout(bottom)

        return {
            "frame": frame,
            "pill": pill,
            "value": value_lbl,
            "bar": bar,
            "left_foot": left_foot,
            "right_foot": right_foot,
        }

    def _toggle_actuators(self, state):
        en = state == Qt.Checked
        self.drop_btn.setEnabled(en)
        self.torp1_btn.setEnabled(en)
        self.torp2_btn.setEnabled(en)

    def _press_vel(self, vec, is_lin: bool):
        spd = self.lin_spin.value() if is_lin else self.ang_spin.value()
        self.bridge.start_manual_velocity(
            vec[0] * spd, vec[1] * spd, vec[2] * spd, vec[3] * spd
        )

    def _confirm_thruster_test(self):
        reply = QMessageBox.warning(
            self,
            "Thruster Testi Onayı",
            "Tüm thruster'lar 1 saniye boyunca PWM=1600 ile çalıştırılacak.\n"
            "Çevrenin güvenli olduğundan emin misiniz?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.bridge.run_thruster_test(duration_sec=1.0, pulse=1600)

    def _append_event_row(self, level: str, message: str, ts: str):
        color = {"ok": TEXT_PRIMARY, "warn": PINK, "fail": RED}.get(level, TEXT_SECONDARY)
        dot_color = {"ok": GREEN, "warn": PINK, "fail": RED}.get(level, TEXT_MUTED)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 1, 0, 1)
        h.setSpacing(8)

        dot = QLabel("●")
        dot.setFont(make_font(8))
        dot.setStyleSheet(f"color: {dot_color};")

        msg_lbl = QLabel(message)
        msg_lbl.setFont(make_font(9))
        msg_lbl.setStyleSheet(f"color: {color};")
        msg_lbl.setWordWrap(True)

        ts_lbl = QLabel(ts)
        ts_lbl.setFont(make_font(9, mono=True))
        ts_lbl.setStyleSheet(f"color: {TEXT_MUTED};")

        h.addWidget(dot)
        h.addWidget(msg_lbl, 1)
        h.addWidget(ts_lbl)

        self.events_container.insertWidget(0, row)
        self._event_rows.insert(0, row)
        while len(self._event_rows) > 5:
            old = self._event_rows.pop()
            self.events_container.removeWidget(old)
            old.deleteLater()

    def refresh(self):
        # 1. IMU
        imu = self.bridge.get_snapshot("imu")
        if imu["alive"]:
            pl = imu["payload"]
            if pl.get("has_nan", False):
                self.imu_card["pill"].set_status("HATA", "fail", dot=False)
                self.imu_card["value"].setText("NaN / Inf tespit edildi")
                self.imu_card["value"].setStyleSheet(f"color: {RED};")
                self.imu_card["right_foot"].setText("NaN VAR!")
                self.imu_card["right_foot"].setStyleSheet(f"color: {RED};")
            else:
                self.imu_card["pill"].set_status("OK", "ok", dot=False)
                self.imu_card["value"].setText(
                    f"Roll {pl.get('roll', 0.0):.1f}°   Pitch {pl.get('pitch', 0.0):.1f}°   Yaw {pl.get('yaw', 0.0):.1f}°"
                )
                self.imu_card["value"].setStyleSheet(f"color: {TEXT_PRIMARY};")
                self.imu_card["right_foot"].setText("NaN Yok")
                self.imu_card["right_foot"].setStyleSheet(f"color: {GREEN};")
            self.imu_card["left_foot"].setText(f"{imu['hz']:.1f} Hz")
            self.imu_card["left_foot"].setStyleSheet(f"color: {GREEN};")
        else:
            self.imu_card["pill"].set_status("YOK", "neutral", dot=False)
            self.imu_card["value"].setText("Veri bekleniyor...")
            self.imu_card["value"].setStyleSheet(f"color: {TEXT_MUTED};")
            self.imu_card["left_foot"].setText("0.0 Hz")
            self.imu_card["left_foot"].setStyleSheet(f"color: {TEXT_MUTED};")
            self.imu_card["right_foot"].setText("Timeout")
            self.imu_card["right_foot"].setStyleSheet(f"color: {TEXT_MUTED};")

        # 2. Depth
        depth = self.bridge.get_snapshot("depth")
        if depth["alive"]:
            pl = depth["payload"]
            d = pl.get("depth", 0.0)
            ok = pl.get("in_range", True)
            self.depth_card["pill"].set_status("OK" if ok else "UYARI", "ok" if ok else "warn", dot=False)
            self.depth_card["value"].setText(f"{d:.2f} m   {'Aralıkta' if ok else 'Limit dışı'}")
            self.depth_card["value"].setStyleSheet(f"color: {TEXT_PRIMARY};")
            self.depth_card["left_foot"].setText(f"{depth['hz']:.1f} Hz")
            self.depth_card["left_foot"].setStyleSheet(f"color: {TEXT_SECONDARY};")
            self.depth_card["right_foot"].setText("Kalibre" if ok else "Kontrol et")
            self.depth_card["right_foot"].setStyleSheet(f"color: {TEXT_SECONDARY if ok else PINK};")
        else:
            self.depth_card["pill"].set_status("YOK", "neutral", dot=False)
            self.depth_card["value"].setText("-- m")
            self.depth_card["value"].setStyleSheet(f"color: {TEXT_MUTED};")
            self.depth_card["left_foot"].setText("0.0 Hz")
            self.depth_card["right_foot"].setText("Veri yok")

        # 3. DVL
        dvl_conn = self.bridge.get_snapshot("dvl_connection")
        dvl_val = self.bridge.get_snapshot("dvl_validity")
        connected = dvl_conn["alive"] and bool(dvl_conn["payload"].get("connected", False))
        acoustic_ok = dvl_val["alive"] and bool(dvl_val["payload"].get("is_valid", False))

        if connected and acoustic_ok:
            self.dvl_card["pill"].set_status("AKTİF", "ok", dot=False)
            self.dvl_card["value"].setText("Link: BAĞLI     Akustik: Aktif")
            self.dvl_card["value"].setStyleSheet(f"color: {GREEN};")
            self.dvl_card["left_foot"].setText(f"{dvl_conn['hz']:.1f} Hz")
            self.dvl_card["right_foot"].setText("Ping OK")
            self.dvl_card["right_foot"].setStyleSheet(f"color: {GREEN};")
        elif connected:
            self.dvl_card["pill"].set_status("KURU MOD", "warn", dot=False)
            self.dvl_card["value"].setText("Link: BAĞLI     Akustik: Kapalı")
            self.dvl_card["value"].setStyleSheet(f"color: {PINK};")
            self.dvl_card["left_foot"].setText(f"{dvl_conn['hz']:.1f} Hz")
            self.dvl_card["right_foot"].setText("Heartbeat OK")
            self.dvl_card["right_foot"].setStyleSheet(f"color: {TEXT_SECONDARY};")
        else:
            self.dvl_card["pill"].set_status("KOPUK", "fail", dot=False)
            self.dvl_card["value"].setText("Link: KOPUK     Akustik: --")
            self.dvl_card["value"].setStyleSheet(f"color: {RED};")
            self.dvl_card["left_foot"].setText("0.0 Hz")
            self.dvl_card["right_foot"].setText("Heartbeat YOK")
            self.dvl_card["right_foot"].setStyleSheet(f"color: {TEXT_MUTED};")

        # 4. Battery / Power
        power = self.bridge.get_snapshot("power")
        if power["alive"]:
            pl = power["payload"]
            v = pl.get("voltage")
            curr = pl.get("current")
            pct = pl.get("percentage")
            v_str = f"{v:.2f} V" if v is not None else "-- V"
            a_str = f"{curr:.1f} A" if curr is not None else "-- A"
            p_str = f"%{int(round(pct))}" if pct is not None else "--%"

            if v is not None and v < self.bridge.CRITICAL_VOLTAGE:
                variant, badge, bar_col, note = "fail", "KRİTİK", RED, "Hemen şarj!"
            elif v is not None and v < self.bridge.WARNING_VOLTAGE:
                variant, badge, bar_col, note = "amber", "UYARI", AMBER, "Şarj önerilir"
            else:
                variant, badge, bar_col, note = "ok", "OK", GREEN, "Güvenli seviye"

            self.power_card["pill"].set_status(badge, variant, dot=False)
            self.power_card["value"].setText(f"{v_str}      {a_str}      {p_str}")
            self.power_card["value"].setStyleSheet(f"color: {TEXT_PRIMARY};")
            self.power_card["bar"].setValue(int(round(pct)) if pct is not None else 0)
            self.power_card["bar"].setStyleSheet(
                f"QProgressBar {{ background-color: #1E2534; border-radius: 3px; border: none; }}"
                f"QProgressBar::chunk {{ background-color: {bar_col}; border-radius: 3px; }}"
            )
            self.power_card["left_foot"].setText(f"{power['hz']:.1f} Hz")
            self.power_card["right_foot"].setText(note)
            self.power_card["right_foot"].setStyleSheet(f"color: {bar_col};")
        else:
            self.power_card["pill"].set_status("YOK", "neutral", dot=False)
            self.power_card["value"].setText("-- V      -- A      --%")
            self.power_card["value"].setStyleSheet(f"color: {TEXT_MUTED};")
            self.power_card["bar"].setValue(0)
            self.power_card["left_foot"].setText("0.0 Hz")
            self.power_card["right_foot"].setText("Veri yok")
