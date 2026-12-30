#!/usr/bin/env python3
"""Page 4: Mission Command Builder — reads real auv_smach launch & state_map, copies command."""

from pathlib import Path
import re
from typing import List
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui_theme import (
    BG_APP,
    BG_CODE,
    BG_ELEVATED,
    BORDER_SUBTLE,
    CardFrame,
    StatusPill,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    make_font,
)

DEFAULT_STATES = [
    "init",
    "gate",
    "pinger",
    "torpedo",
    "orbit",
    "bin",
    "octagon",
    "acoustic_tx",
    "acoustic_rx",
    "return",
    "path1",
    "path2",
    "path3",
    "path4",
]


def discover_smach_launch_info():
    """Find auv_smach/launch files and parse state_map keys from start.launch."""
    launch_dirs: List[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory

        launch_dirs.append(Path(get_package_share_directory("auv_smach")) / "launch")
    except Exception:
        pass

    # Also check sibling source tree for dev runs
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "auv_smach" / "launch"
        if candidate.is_dir() and candidate not in launch_dirs:
            launch_dirs.append(candidate)

    launch_files: List[str] = []
    states: List[str] = []

    for ldir in launch_dirs:
        if not ldir.is_dir():
            continue
        for p in sorted(ldir.iterdir()):
            if p.is_file() and (".launch" in p.name) and p.name not in launch_files:
                launch_files.append(p.name)
        start_file = ldir / "start.launch"
        if start_file.is_file() and not states:
            text = start_file.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'name="state_map"\s+default="([^"]*)"', text, re.DOTALL)
            if m:
                parsed = []
                for entry in m.group(1).split(","):
                    if ":" in entry:
                        key = entry.split(":", 1)[0].strip()
                        if key and key not in parsed:
                            parsed.append(key)
                if parsed:
                    states = parsed

    if not launch_files:
        launch_files = ["start.launch"]
    if not states:
        states = list(DEFAULT_STATES)
    return launch_files, states


class MissionBuilderTab(QWidget):
    """Page 4 matching Canva 'Mission Command Builder' design."""

    command_copied = pyqtSignal(str)

    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._launch_files, self._available_states = discover_smach_launch_info()
        self._user_toggled_sim = False
        self._sequence: List[str] = ["init", "gate", "octagon"]
        # Filter default sequence to available states
        self._sequence = [s for s in self._sequence if s in self._available_states]
        self._init_ui()
        self._rebuild_sequence_ui()
        self._update_command()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("PageContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(14)

        # Header
        title = QLabel("Mission Command Builder")
        title.setFont(make_font(20, bold=True))
        sub = QLabel("Eski SMACH sekmesinin yerine geçer: görev state'lerini sırala, tek tıkla ros2 launch komutunu kopyala.")
        sub.setFont(make_font(10))
        sub.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(title)
        layout.addWidget(sub)

        # Two-column layout matching Canva mockup
        cols = QHBoxLayout()
        cols.setSpacing(16)

        # LEFT COLUMN
        left = QVBoxLayout()
        left.setSpacing(14)

        # Selector Card
        sel_card = CardFrame()
        sel_v = QVBoxLayout(sel_card)
        sel_v.setContentsMargins(18, 16, 18, 16)
        sel_v.setSpacing(12)

        lbl = QLabel("State Seç")
        lbl.setFont(make_font(9, bold=True))
        lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        sel_v.addWidget(lbl)

        add_row = QHBoxLayout()
        add_row.setSpacing(10)
        self.state_combo = QComboBox()
        self.state_combo.addItems(self._available_states)
        if "octagon" in self._available_states:
            self.state_combo.setCurrentText("octagon")
        self.state_combo.setMinimumHeight(36)

        add_btn = QPushButton("+ Ekle")
        add_btn.setObjectName("PrimaryBtn")
        add_btn.setMinimumHeight(36)
        add_btn.setMinimumWidth(96)
        add_btn.clicked.connect(self._add_selected_state)

        add_row.addWidget(self.state_combo, 1)
        add_row.addWidget(add_btn)
        sel_v.addLayout(add_row)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"background-color: {BORDER_SUBTLE}; max-height: 1px; border: none;")
        sel_v.addWidget(sep)

        tpl_row = QHBoxLayout()
        tpl_row.setSpacing(8)
        tpl_lbl = QLabel("Hızlı Şablon:")
        tpl_lbl.setFont(make_font(9))
        tpl_lbl.setStyleSheet(f"color: {TEXT_MUTED};")
        tpl_row.addWidget(tpl_lbl)

        pool_tpl = QPushButton("Havuz Hızlı: init → gate")
        pool_tpl.clicked.connect(lambda: self._apply_template(["init", "gate"]))
        comp_tpl = QPushButton("Yarışma: init → gate → torpedo → bin → octagon")
        comp_tpl.clicked.connect(
            lambda: self._apply_template(["init", "gate", "torpedo", "bin", "octagon"])
        )
        clear_btn = QPushButton("Temizle")
        clear_btn.setObjectName("DangerGhostBtn")
        clear_btn.clicked.connect(self._clear_sequence)

        tpl_row.addWidget(pool_tpl)
        tpl_row.addWidget(comp_tpl)
        tpl_row.addStretch(1)
        tpl_row.addWidget(clear_btn)
        sel_v.addLayout(tpl_row)
        left.addWidget(sel_card)

        # Sequence Card
        seq_card = CardFrame()
        seq_v = QVBoxLayout(seq_card)
        seq_v.setContentsMargins(18, 16, 18, 16)
        seq_v.setSpacing(12)

        seq_hdr = QHBoxLayout()
        seq_title = QLabel("Görev Sırası")
        seq_title.setFont(make_font(12, bold=True))
        self.count_pill = StatusPill("0 state", variant="neutral", dot=False, compact=True)
        seq_hdr.addWidget(seq_title)
        seq_hdr.addStretch(1)
        seq_hdr.addWidget(self.count_pill)
        seq_v.addLayout(seq_hdr)

        self.seq_container = QVBoxLayout()
        self.seq_container.setSpacing(8)
        seq_v.addLayout(self.seq_container)
        seq_v.addStretch(1)
        left.addWidget(seq_card, 1)

        cols.addLayout(left, 1)

        # RIGHT COLUMN
        right = QVBoxLayout()
        right.setSpacing(14)

        cmd_card = CardFrame()
        cmd_card.setMinimumWidth(0)
        cmd_card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cmd_v = QVBoxLayout(cmd_card)
        cmd_v.setContentsMargins(18, 16, 18, 16)
        cmd_v.setSpacing(12)

        lf_lbl = QLabel("Launch Dosyası")
        lf_lbl.setFont(make_font(9, bold=True))
        lf_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        cmd_v.addWidget(lf_lbl)

        self.launch_combo = QComboBox()
        self.launch_combo.addItems(self._launch_files)
        if "start.launch" in self._launch_files:
            self.launch_combo.setCurrentText("start.launch")
        self.launch_combo.setMinimumHeight(36)
        self.launch_combo.currentTextChanged.connect(self._update_command)
        cmd_v.addWidget(self.launch_combo)

        # Optional launch flags matching auv_smach/launch/start.launch (2x3 grid to prevent overflow)
        flags_grid = QGridLayout()
        flags_grid.setHorizontalSpacing(10)
        flags_grid.setVerticalSpacing(6)
        self.flag_sim = QCheckBox("use_sim_time")
        self.flag_sim.setChecked(self.bridge.is_sim_mode())
        self.flag_sim.clicked.connect(self._on_sim_flag_clicked)
        self.flag_sim_enable = QCheckBox("sim/set_enabled")
        self.flag_sim_enable.setChecked(self.bridge.is_sim_mode())
        self.flag_sim_enable.setEnabled(self.bridge.is_sim_mode())
        self.flag_roll = QCheckBox("roll")
        self.flag_yaw = QCheckBox("yaw")
        self.flag_coin = QCheckBox("coin_flip")
        self.flag_kde = QCheckBox("ignore_kde")
        all_flags = (
            self.flag_sim,
            self.flag_sim_enable,
            self.flag_roll,
            self.flag_yaw,
            self.flag_coin,
            self.flag_kde,
        )
        for idx, cb in enumerate(all_flags):
            cb.stateChanged.connect(self._update_command)
            flags_grid.addWidget(cb, idx // 3, idx % 3)
        cmd_v.addLayout(flags_grid)

        chdr = QHBoxLayout()
        clbl = QLabel("Oluşturulan ROS 2 Komutu")
        clbl.setFont(make_font(9, bold=True))
        clbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        lang = QLabel("bash")
        lang.setFont(make_font(9, mono=True))
        lang.setStyleSheet(f"color: {TEXT_MUTED};")
        chdr.addWidget(clbl)
        chdr.addStretch(1)
        chdr.addWidget(lang)
        cmd_v.addLayout(chdr)

        code_box = QFrame()
        code_box.setObjectName("CodeBox")
        code_lay = QVBoxLayout(code_box)
        code_lay.setContentsMargins(14, 14, 14, 14)
        self.cmd_label = QLabel("")
        self.cmd_label.setFont(make_font(10, bold=True, mono=True))
        self.cmd_label.setWordWrap(True)
        self.cmd_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.cmd_label.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        code_lay.addWidget(self.cmd_label)
        cmd_v.addWidget(code_box)

        self.copy_btn = QPushButton("Komutu Kopyala")
        self.copy_btn.setObjectName("PrimaryBtn")
        self.copy_btn.setMinimumHeight(40)
        self.copy_btn.clicked.connect(self.copy_command)
        cmd_v.addWidget(self.copy_btn)

        hint = QLabel(
            "Kopyaladıktan sonra terminale yapıştırıp çalıştırabilirsin. State listesi doğrudan "
            "auv_smach/launch/start.launch içindeki state_map üzerinden okunur."
        )
        hint.setFont(make_font(9))
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_MUTED};")
        cmd_v.addWidget(hint)
        right.addWidget(cmd_card)
        right.addStretch(1)

        cols.addLayout(right, 1)
        layout.addLayout(cols, 1)

        scroll.setWidget(content)
        root.addWidget(scroll)

    def _add_selected_state(self):
        state = self.state_combo.currentText().strip()
        if not state:
            return
        self._sequence.append(state)
        self._rebuild_sequence_ui()
        self._update_command()

    def _apply_template(self, states: List[str]):
        self._sequence = [s for s in states if s in self._available_states]
        self._rebuild_sequence_ui()
        self._update_command()

    def _clear_sequence(self):
        self._sequence = []
        self._rebuild_sequence_ui()
        self._update_command()

    def _move_item(self, idx: int, delta: int):
        new_idx = idx + delta
        if 0 <= new_idx < len(self._sequence):
            self._sequence[idx], self._sequence[new_idx] = self._sequence[new_idx], self._sequence[idx]
            self._rebuild_sequence_ui()
            self._update_command()

    def _remove_item(self, idx: int):
        if 0 <= idx < len(self._sequence):
            self._sequence.pop(idx)
            self._rebuild_sequence_ui()
            self._update_command()

    def _rebuild_sequence_ui(self):
        while self.seq_container.count():
            item = self.seq_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        n = len(self._sequence)
        self.count_pill.set_status(f"{n} state", "neutral", dot=False)

        if n == 0:
            empty = QLabel("Henüz state eklenmedi — boş sıra tam görev (full mission) başlatır.")
            empty.setFont(make_font(10))
            empty.setStyleSheet(f"color: {TEXT_MUTED}; padding: 18px 8px;")
            self.seq_container.addWidget(empty)
            return

        for i, state in enumerate(self._sequence):
            row = QFrame()
            row.setStyleSheet(
                f"QFrame {{ background-color: {BG_CODE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 10px; }}"
            )
            h = QHBoxLayout(row)
            h.setContentsMargins(10, 8, 10, 8)
            h.setSpacing(10)

            idx_lbl = QLabel(str(i + 1))
            idx_lbl.setFixedSize(26, 26)
            idx_lbl.setAlignment(Qt.AlignCenter)
            idx_lbl.setFont(make_font(9, bold=True))
            idx_lbl.setStyleSheet(
                f"background-color: {BG_ELEVATED}; color: {TEXT_SECONDARY}; border: none; border-radius: 6px;"
            )

            name_lbl = QLabel(state)
            name_lbl.setFont(make_font(11, bold=True, mono=True))
            name_lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")

            up_btn = QPushButton("▲")
            up_btn.setObjectName("IconBtn")
            up_btn.setFixedSize(30, 28)
            up_btn.setEnabled(i > 0)
            up_btn.clicked.connect(lambda _, idx=i: self._move_item(idx, -1))

            dn_btn = QPushButton("▼")
            dn_btn.setObjectName("IconBtn")
            dn_btn.setFixedSize(30, 28)
            dn_btn.setEnabled(i < n - 1)
            dn_btn.clicked.connect(lambda _, idx=i: self._move_item(idx, 1))

            rm_btn = QPushButton("✕")
            rm_btn.setObjectName("IconDangerBtn")
            rm_btn.setFixedSize(30, 28)
            rm_btn.clicked.connect(lambda _, idx=i: self._remove_item(idx))

            h.addWidget(idx_lbl)
            h.addWidget(name_lbl, 1)
            h.addWidget(up_btn)
            h.addWidget(dn_btn)
            h.addWidget(rm_btn)
            self.seq_container.addWidget(row)

    def build_command(self) -> str:
        launch_file = self.launch_combo.currentText().strip() or "start.launch"
        parts = ["ros2", "launch", "auv_smach", launch_file]
        if self.flag_sim.isChecked():
            parts.append("use_sim_time:=true")
        if self._sequence:
            state_list = ", ".join(f"'{s}'" for s in self._sequence)
            parts.append("test_mode:=true")
            parts.append(f'"test_states:=[{state_list}]"')
        if self.flag_roll.isChecked():
            parts.append("roll:=true")
        if self.flag_yaw.isChecked():
            parts.append("yaw:=true")
        if self.flag_coin.isChecked():
            parts.append("coin_flip:=true")
        if self.flag_kde.isChecked():
            parts.append("ignore_kde:=true")
        launch_cmd = " ".join(parts)
        if self.flag_sim.isChecked() and self.flag_sim_enable.isChecked():
            ns = self.bridge.namespace or "taluy"
            return (
                f'ros2 service call /{ns}/sim/set_enabled std_srvs/srv/SetBool "{{data: true}}" '
                f"&& {launch_cmd}"
            )
        return launch_cmd

    def _update_command(self):
        self.cmd_label.setText(self.build_command())

    def copy_command(self):
        cmd = self.build_command()
        QApplication.clipboard().setText(cmd)
        self.copy_btn.setText("✓ Kopyalandı")
        QTimer.singleShot(1600, lambda: self.copy_btn.setText("Komutu Kopyala"))
        self.bridge.log_event("ok", "SMACH launch komutu panoya kopyalandı.")
        self.command_copied.emit(cmd)

    def _on_sim_flag_clicked(self):
        self._user_toggled_sim = True
        sim_on = self.flag_sim.isChecked()
        self.flag_sim_enable.setEnabled(sim_on)
        self.flag_sim_enable.setChecked(sim_on)

    def refresh(self):
        if not self._user_toggled_sim:
            sim_on = self.bridge.is_sim_mode()
            if self.flag_sim.isChecked() != sim_on:
                self.flag_sim.setChecked(sim_on)
                self.flag_sim_enable.setEnabled(sim_on)
                self.flag_sim_enable.setChecked(sim_on)
