#!/usr/bin/env python3
"""Page 3: Kuru Test (Dry Test) Raporu — real 3 s active sampling across all cameras & sensors."""

from datetime import datetime
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui_theme import (
    BG_APP,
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


class DryTestTab(QWidget):
    """Page 3 matching Canva 'Kuru Test (Dry Test) Raporu' design."""

    # total, passed, warned, failed, first_fail_label
    summary_updated = pyqtSignal(int, int, int, int, str)

    SAMPLE_DURATION_MS = 3000
    TICK_MS = 100

    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._running = False
        self._elapsed_ms = 0
        self._results = []
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._init_ui()
        # Run a passive initial snapshot so table is cleanly populated
        self._evaluate_checks(passive=True)

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("PageContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)

        # Header
        title = QLabel("Kuru Test (Dry Test) Raporu")
        title.setFont(make_font(20, bold=True))
        sub = QLabel(
            "Tüm kamera ve sensörleri otomatik kontrol eder; DVL su dışındayken bağlantı topic'ini doğrular."
        )
        sub.setFont(make_font(10))
        sub.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(title)
        layout.addWidget(sub)

        # Control Bar card
        ctrl = CardFrame()
        ctrl_v = QVBoxLayout(ctrl)
        ctrl_v.setContentsMargins(18, 14, 18, 14)
        ctrl_v.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.start_btn = QPushButton("▶  Kuru Testi Başlat")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self.start_dry_test)

        self.copy_btn = QPushButton("Raporu Kopyala")
        self.copy_btn.clicked.connect(self.copy_report)

        self.dry_dvl_check = QCheckBox("DVL Kuru Modu (Akustik veri olmadan bağlantı kontrolü)")
        self.dry_dvl_check.setChecked(True)

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.copy_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.dry_dvl_check)
        ctrl_v.addLayout(btn_row)

        status_row = QHBoxLayout()
        self.status_lbl = QLabel("Hazır. Testi başlatarak tüm kamera ve sensörleri doğrulayabilirsin.")
        self.status_lbl.setFont(make_font(9, bold=True))
        self.status_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.pct_lbl = QLabel("%0 · Bekliyor")
        self.pct_lbl.setFont(make_font(9, bold=True))
        self.pct_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        status_row.addWidget(self.status_lbl, 1)
        status_row.addWidget(self.pct_lbl)
        ctrl_v.addLayout(status_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        ctrl_v.addWidget(self.progress)
        layout.addWidget(ctrl)

        # 4 KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(14)
        self.kpi_total = self._build_kpi("Toplam Kontrol", "0", TEXT_PRIMARY)
        self.kpi_pass = self._build_kpi("Başarılı (PASS)", "0", GREEN)
        self.kpi_warn = self._build_kpi("Uyarı (WARN)", "0", PINK)
        self.kpi_fail = self._build_kpi("Başarısız (FAIL)", "0", RED)
        for k in (self.kpi_total, self.kpi_pass, self.kpi_warn, self.kpi_fail):
            kpi_row.addWidget(k["frame"], 1)
        layout.addLayout(kpi_row)

        # Results Table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["BİLEŞEN", "TOPIC", "DURUM", "FREKANS", "TEŞHİS / NOT"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setColumnWidth(2, 104)
        self.table.setMinimumHeight(440)
        layout.addWidget(self.table, 1)

        scroll.setWidget(content)
        root.addWidget(scroll)

    def _build_kpi(self, label: str, value: str, color: str):
        frame = CardFrame()
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(18, 14, 18, 14)
        vbox.setSpacing(6)
        lbl = QLabel(label)
        lbl.setFont(make_font(9))
        lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        val = QLabel(value)
        val.setFont(make_font(26, bold=True))
        val.setStyleSheet(f"color: {color};")
        vbox.addWidget(lbl)
        vbox.addWidget(val)
        return {"frame": frame, "value": val}

    def start_dry_test(self):
        if self._running:
            return
        self._running = True
        self._elapsed_ms = 0
        self.start_btn.setEnabled(False)
        self.progress.setValue(0)
        self.status_lbl.setText("Örnekleme devam ediyor... Tüm sensör ve kameralar dinleniyor (3.0 sn).")
        self.status_lbl.setStyleSheet(f"color: {PINK};")
        self.pct_lbl.setText("%0 · Çalışıyor")
        self.bridge.log_event("ok", "Kuru test başlatıldı (3.0 sn örnekleme).")
        self._timer.start(self.TICK_MS)

    def _on_tick(self):
        self._elapsed_ms += self.TICK_MS
        pct = min(100, int(round(self._elapsed_ms / self.SAMPLE_DURATION_MS * 100)))
        self.progress.setValue(pct)
        self.pct_lbl.setText(f"%{pct} · Çalışıyor")
        if self._elapsed_ms >= self.SAMPLE_DURATION_MS:
            self._timer.stop()
            self._running = False
            self.start_btn.setEnabled(True)
            self._evaluate_checks(passive=False)

    def _evaluate_checks(self, passive: bool = False):
        dry_dvl = self.dry_dvl_check.isChecked()
        rows = []

        # 1. Cameras (include torpedo & realsense unless taluy_mini)
        cam_specs = [("Ön Kamera", "cam_front"), ("Alt Kamera", "cam_bottom")]
        if self.bridge.namespace != "taluy_mini":
            cam_specs.extend([
                ("Torpedo Kamera", "cam_torpedo"),
                ("RealSense Kamera", "cam_realsense"),
            ])

        for label, key in cam_specs:
            snap = self.bridge.get_snapshot(key)
            info = self.bridge.get_camera_info(key)
            if snap["alive"] and snap["hz"] > 0.0:
                res = f"{info['width']}×{info['height']}" if info["width"] > 0 else "aktif"
                rows.append((label, snap["topic"], "PASS", f"{snap['hz']:.1f} Hz", f"{res} görüntü akışı stabil."))
            else:
                rows.append((label, snap["topic"], "FAIL", "0.0 Hz", "3.0 saniyedir frame alınamadı (timeout)."))

        # 2. IMU
        imu = self.bridge.get_snapshot("imu")
        if imu["alive"]:
            pl = imu["payload"]
            if pl.get("has_nan", False):
                rows.append(("IMU", imu["topic"], "FAIL", f"{imu['hz']:.1f} Hz", "NaN veya Inf değeri tespit edildi."))
            else:
                qn = pl.get("q_norm", 1.0)
                if abs(qn - 1.0) > 0.05:
                    rows.append(("IMU", imu["topic"], "WARN", f"{imu['hz']:.1f} Hz", f"Quaternion normu sapmış ({qn:.3f})."))
                else:
                    rows.append(("IMU", imu["topic"], "PASS", f"{imu['hz']:.1f} Hz", f"NaN/Inf yok; quaternion normu {qn:.3f}."))
        else:
            rows.append(("IMU", imu["topic"], "FAIL", "0.0 Hz", "3.0 saniyedir IMU mesajı alınamadı."))

        # 3. Pressure / Depth
        depth = self.bridge.get_snapshot("depth")
        if depth["alive"]:
            pl = depth["payload"]
            d = pl.get("depth", 0.0)
            if not pl.get("finite", True):
                rows.append(("Basınç / Derinlik", depth["topic"], "FAIL", f"{depth['hz']:.1f} Hz", "Geçersiz (NaN/Inf) derinlik verisi."))
            elif not pl.get("in_range", True):
                rows.append(("Basınç / Derinlik", depth["topic"], "WARN", f"{depth['hz']:.1f} Hz", f"Olağandışı değer: {d:.2f} m."))
            else:
                rows.append(("Basınç / Derinlik", depth["topic"], "PASS", f"{depth['hz']:.1f} Hz", f"Değerler aralıkta ({d:.2f} m)."))
        else:
            rows.append(("Basınç / Derinlik", depth["topic"], "FAIL", "0.0 Hz", "Derinlik sensörü verisi alınamadı."))

        # 4. DVL Connection (Dry Mode aware)
        dvl_conn = self.bridge.get_snapshot("dvl_connection")
        dvl_val = self.bridge.get_snapshot("dvl_validity")
        connected = dvl_conn["alive"] and bool(dvl_conn["payload"].get("connected", False))
        acoustic_ok = dvl_val["alive"] and bool(dvl_val["payload"].get("is_valid", False))

        if dry_dvl:
            if connected and acoustic_ok:
                rows.append(("DVL Bağlantısı", dvl_conn["topic"], "PASS", f"{dvl_conn['hz']:.1f} Hz", "Donanım linki BAĞLI ve akustik veri aktif."))
            elif connected:
                rows.append(
                    (
                        "DVL Bağlantısı",
                        dvl_conn["topic"],
                        "PASS",
                        f"{dvl_conn['hz']:.1f} Hz",
                        "Donanım linki BAĞLI (Kuru Mod — su dışı akustik veri kapalı).",
                    )
                )
            else:
                rows.append(("DVL Bağlantısı", dvl_conn["topic"], "FAIL", "0.0 Hz", "DVL connection_status topic'i yok veya kopuk."))
        else:
            if connected and acoustic_ok:
                rows.append(("DVL Bağlantısı", dvl_conn["topic"], "PASS", f"{dvl_val['hz']:.1f} Hz", "Link BAĞLI ve su içi akustik ölçüm geçerli."))
            else:
                note = "Link kopuk." if not connected else "Link bağlı ancak akustik ölçüm geçersiz."
                rows.append(("DVL Bağlantısı", dvl_conn["topic"], "FAIL", f"{dvl_conn['hz']:.1f} Hz", note))

        # 5. Battery / Power
        power = self.bridge.get_snapshot("power")
        if power["alive"]:
            pl = power["payload"]
            v = pl.get("voltage")
            pct = pl.get("percentage")
            p_txt = f" · %{int(round(pct))}" if pct is not None else ""
            if v is not None and v < self.bridge.CRITICAL_VOLTAGE:
                rows.append(("Batarya / Güç", power["topic"], "FAIL", f"{power['hz']:.1f} Hz", f"{v:.2f} V{p_txt} — kritik seviye, şarj gerekli!"))
            elif v is not None and v < self.bridge.WARNING_VOLTAGE:
                rows.append(("Batarya / Güç", power["topic"], "WARN", f"{power['hz']:.1f} Hz", f"{v:.2f} V{p_txt} — düşük voltaj uyarısı."))
            else:
                v_txt = f"{v:.2f} V" if v is not None else "OK"
                rows.append(("Batarya / Güç", power["topic"], "PASS", f"{power['hz']:.1f} Hz", f"{v_txt}{p_txt} — test için güvenli seviye."))
        else:
            rows.append(("Batarya / Güç", power["topic"], "FAIL", "0.0 Hz", "Güç sensörü (power) verisi alınamadı."))

        # 6. Propulsion / Thruster controller status
        prop = self.bridge.get_snapshot("propulsion")
        if prop["alive"]:
            online = bool(prop["payload"].get("online", False))
            if online:
                rows.append(("Thruster / Kontrolcü", prop["topic"], "PASS", f"{prop['hz']:.1f} Hz", "Propulsion board çevrimiçi ve heartbeat aktif."))
            else:
                rows.append(("Thruster / Kontrolcü", prop["topic"], "WARN", f"{prop['hz']:.1f} Hz", "Propulsion board bağlı ancak killswitch/disarmed."))
        else:
            rows.append(("Thruster / Kontrolcü", prop["topic"], "FAIL", "0.0 Hz", "propulsion_board/status verisi alınamadı."))

        self._results = rows
        self._populate_table(rows)

        total = len(rows)
        passed = sum(1 for r in rows if r[2] == "PASS")
        warned = sum(1 for r in rows if r[2] == "WARN")
        failed = sum(1 for r in rows if r[2] == "FAIL")
        first_fail = next((r[0] for r in rows if r[2] == "FAIL"), "")

        self.kpi_total["value"].setText(str(total))
        self.kpi_pass["value"].setText(str(passed))
        self.kpi_warn["value"].setText(str(warned))
        self.kpi_fail["value"].setText(str(failed))

        if not passive:
            ts = datetime.now().strftime("%H:%M:%S")
            self.progress.setValue(100)
            self.pct_lbl.setText("%100 · Tamamlandı")
            if failed == 0:
                self.status_lbl.setText(f"Kuru test tamamlandı — tüm kritik kontroller geçti ({ts}).")
                self.status_lbl.setStyleSheet(f"color: {GREEN};")
                self.bridge.log_event("ok", f"Kuru test tamamlandı: {passed}/{total} PASS, {warned} WARN.")
            else:
                self.status_lbl.setText(f"Kuru test tamamlandı — {failed} kritik hata bulundu ({ts}).")
                self.status_lbl.setStyleSheet(f"color: {RED};")
                self.bridge.log_event("fail", f"Kuru test tamamlandı: {failed} kritik hata ({first_fail}).")

        self.summary_updated.emit(total, passed, warned, failed, first_fail)

    def _populate_table(self, rows):
        self.table.setRowCount(len(rows))
        for i, (comp, topic, status, freq, note) in enumerate(rows):
            self.table.setRowHeight(i, 44)
            is_fail = status == "FAIL"
            bg = QColor("#241116") if is_fail else QColor("#12161F")

            comp_item = QTableWidgetItem(comp)
            comp_item.setFont(make_font(10, bold=True))
            comp_item.setForeground(QColor(TEXT_PRIMARY))
            comp_item.setBackground(bg)

            topic_item = QTableWidgetItem(topic)
            topic_item.setFont(make_font(9, mono=True))
            topic_item.setForeground(QColor(TEXT_SECONDARY))
            topic_item.setBackground(bg)

            freq_item = QTableWidgetItem(freq)
            freq_item.setFont(make_font(9, bold=True))
            freq_item.setForeground(QColor(RED if is_fail else TEXT_PRIMARY))
            freq_item.setBackground(bg)

            note_item = QTableWidgetItem(note)
            note_item.setFont(make_font(9))
            note_item.setForeground(QColor(RED if is_fail else TEXT_SECONDARY))
            note_item.setBackground(bg)

            # Empty cell behind StatusPill widget
            placeholder = QTableWidgetItem("")
            placeholder.setBackground(bg)

            self.table.setItem(i, 0, comp_item)
            self.table.setItem(i, 1, topic_item)
            self.table.setItem(i, 2, placeholder)
            self.table.setItem(i, 3, freq_item)
            self.table.setItem(i, 4, note_item)

            variant = {"PASS": "ok", "WARN": "warn", "FAIL": "fail"}.get(status, "neutral")
            cell_w = QWidget()
            cell_w.setStyleSheet(f"background-color: {bg.name()};")
            ch = QHBoxLayout(cell_w)
            ch.setContentsMargins(6, 0, 6, 0)
            ch.setAlignment(Qt.AlignCenter)
            ch.addWidget(StatusPill(status, variant=variant, dot=True, compact=True))
            self.table.setCellWidget(i, 2, cell_w)

    def copy_report(self):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"TALUY AUV Kuru Test Raporu ({ts})",
            f"Mod: {'DVL Kuru Modu' if self.dry_dvl_check.isChecked() else 'Tam Su İçi Mod'}",
            "-" * 60,
        ]
        for comp, topic, status, freq, note in self._results:
            lines.append(f"[{status}] {comp} ({topic}) | {freq} | {note}")
        text = "\n".join(lines)
        QApplication.clipboard().setText(text)
        old = self.copy_btn.text()
        self.copy_btn.setText("✓ Kopyalandı")
        QTimer.singleShot(1600, lambda: self.copy_btn.setText(old))
        self.bridge.log_event("ok", "Kuru test raporu panoya kopyalandı.")
