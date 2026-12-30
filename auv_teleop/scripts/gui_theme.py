#!/usr/bin/env python3
"""Shared Obsidian dark theme and reusable PyQt5 widgets for Taluy GUI."""

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

# Color tokens aligned with the 4-page Taluy GUI Canva design
BG_APP = "#090B10"
BG_SIDEBAR = "#0D1017"
BG_CARD = "#12161F"
BG_ELEVATED = "#181E2B"
BG_CODE = "#07090D"

BORDER_SUBTLE = "#222938"
BORDER_STRONG = "#334155"
BORDER_ACTIVE = "#475569"

TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

GREEN = "#22C55E"
GREEN_BG = "#0D2818"
GREEN_BORDER = "#166534"

PINK = "#F472B6"
PINK_BG = "#2A1226"
PINK_BORDER = "#831843"

RED = "#EF4444"
RED_BG = "#2B1215"
RED_BORDER = "#991B1B"

AMBER = "#F59E0B"
AMBER_BG = "#2B1F0A"
AMBER_BORDER = "#92400E"

BLUE = "#38BDF8"

STATUS_STYLES = {
    "ok": (GREEN, GREEN_BG, GREEN_BORDER),
    "warn": (PINK, PINK_BG, PINK_BORDER),
    "fail": (RED, RED_BG, RED_BORDER),
    "amber": (AMBER, AMBER_BG, AMBER_BORDER),
    "neutral": (TEXT_SECONDARY, BG_ELEVATED, BORDER_SUBTLE),
}

APP_STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
}}
QWidget {{
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
}}
QLabel {{
    background-color: transparent;
}}
QFrame#CardFrame {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 12px;
}}
QFrame#ElevatedFrame {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}
QFrame#SidebarFrame {{
    background-color: {BG_SIDEBAR};
    border-right: 1px solid {BORDER_SUBTLE};
}}
QFrame#TopBarFrame {{
    background-color: {BG_SIDEBAR};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QFrame#CodeBox {{
    background-color: {BG_CODE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}
QPushButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: #202838;
    border-color: {BORDER_STRONG};
}}
QPushButton:pressed {{
    background-color: #161C28;
}}
QPushButton:disabled {{
    background-color: #10141C;
    color: {TEXT_MUTED};
    border-color: #1B2130;
}}
QPushButton#PrimaryBtn {{
    background-color: {TEXT_PRIMARY};
    color: {BG_APP};
    border: 1px solid {TEXT_PRIMARY};
    font-weight: 700;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: #E2E8F0;
    border-color: #E2E8F0;
}}
QPushButton#PrimaryBtn:disabled {{
    background-color: #475569;
    color: #0F172A;
    border-color: #475569;
}}
QPushButton#DangerBtn {{
    background-color: {RED_BG};
    color: #FCA5A5;
    border: 1px solid {RED_BORDER};
    font-weight: 700;
}}
QPushButton#DangerBtn:hover {{
    background-color: #3D161B;
    border-color: {RED};
    color: #FECACA;
}}
QPushButton#DangerGhostBtn {{
    background-color: {RED_BG};
    color: {RED};
    border: 1px solid {RED_BORDER};
    font-weight: 600;
}}
QPushButton#DangerGhostBtn:hover {{
    background-color: #3A151A;
    border-color: {RED};
}}
QPushButton#PinkToggleBtn {{
    background-color: {PINK_BG};
    color: {PINK};
    border: 1px solid {PINK_BORDER};
    font-weight: 600;
}}
QPushButton#PinkToggleBtn:hover {{
    background-color: #381833;
    border-color: {PINK};
}}
QPushButton#GreenToggleBtn {{
    background-color: {GREEN_BG};
    color: {GREEN};
    border: 1px solid {GREEN_BORDER};
    font-weight: 600;
}}
QPushButton#QuickActionBtn {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
    padding: 9px 12px;
    text-align: left;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#QuickActionBtn:hover {{
    background-color: {BG_ELEVATED};
    border-color: {BORDER_STRONG};
}}
QPushButton#QuickActionBtn:disabled {{
    color: {TEXT_MUTED};
    background-color: #0F131B;
}}
QPushButton#IconBtn {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 7px;
    padding: 0px;
    font-size: 11px;
    font-weight: 700;
}}
QPushButton#IconBtn:hover {{
    background-color: #202838;
    border-color: {BORDER_STRONG};
}}
QPushButton#IconBtn:disabled {{
    color: {TEXT_MUTED};
    background-color: #10141C;
    border-color: #1B2130;
}}
QPushButton#IconDangerBtn {{
    background-color: {RED_BG};
    color: {RED};
    border: 1px solid {RED_BORDER};
    border-radius: 7px;
    padding: 0px;
    font-size: 11px;
    font-weight: 700;
}}
QPushButton#IconDangerBtn:hover {{
    background-color: #3A151A;
    border-color: {RED};
}}
QPushButton#SegmentBtn {{
    background-color: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#SegmentBtn:checked {{
    background-color: {TEXT_PRIMARY};
    color: {BG_APP};
}}
QPushButton#SegmentBtn:hover:!checked {{
    color: {TEXT_PRIMARY};
}}
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background-color: {BG_CODE};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
}}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {{
    border-color: {BORDER_STRONG};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: {BG_ELEVATED};
    selection-color: {TEXT_PRIMARY};
    outline: 0;
}}
QCheckBox {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER_STRONG};
    background-color: {BG_CODE};
}}
QCheckBox::indicator:checked {{
    background-color: {TEXT_PRIMARY};
    border-color: {TEXT_PRIMARY};
}}
QProgressBar {{
    background-color: {BG_ELEVATED};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {TEXT_PRIMARY};
    border-radius: 3px;
}}
QTableWidget {{
    background-color: {BG_CARD};
    alternate-background-color: #10141D;
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    gridline-color: {BORDER_SUBTLE};
    color: {TEXT_PRIMARY};
    font-size: 12px;
    selection-background-color: {BG_ELEVATED};
}}
QHeaderView::section {{
    background-color: {BG_ELEVATED};
    color: {TEXT_MUTED};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 8px 10px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
}}
QScrollArea {{
    border: none;
    background-color: {BG_APP};
}}
QScrollArea > QWidget > QWidget {{
    background-color: {BG_APP};
}}
QWidget#PageContent {{
    background-color: {BG_APP};
}}
QFrame#SegWrap {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG};
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}
QToolTip {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
}}
"""


def make_font(size=12, bold=False, mono=False):
    family = "JetBrains Mono" if mono else "Inter"
    f = QFont(family, size)
    if mono:
        f.setStyleHint(QFont.Monospace)
    f.setBold(bold)
    return f


class CardFrame(QFrame):
    def __init__(self, parent=None, elevated=False):
        super().__init__(parent)
        self.setObjectName("ElevatedFrame" if elevated else "CardFrame")


class StatusPill(QFrame):
    """Compact rounded status badge with optional leading dot."""

    def __init__(self, text="", variant="neutral", dot=True, compact=False, parent=None):
        super().__init__(parent)
        self._show_dot = dot
        self._compact = compact
        layout = QHBoxLayout(self)
        if compact:
            layout.setContentsMargins(7, 2, 7, 2)
            layout.setSpacing(4)
        else:
            layout.setContentsMargins(10, 4, 10, 4)
            layout.setSpacing(6)

        self._dot_label = QLabel("●")
        self._dot_label.setFont(QFont("Inter", 7 if compact else 8))
        self._dot_label.setVisible(dot)

        self._text_label = QLabel(text)
        font = QFont("Inter", 9 if compact else 10)
        font.setBold(True)
        self._text_label.setFont(font)

        layout.addWidget(self._dot_label)
        layout.addWidget(self._text_label)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.set_status(text, variant, dot=dot)

    def set_status(self, text, variant="neutral", dot=None):
        if dot is not None:
            self._show_dot = dot
        self._dot_label.setVisible(self._show_dot)
        self._text_label.setText(text)
        fg, bg, border = STATUS_STYLES.get(variant, STATUS_STYLES["neutral"])
        radius = 9 if self._compact else 11
        self.setStyleSheet(
            f"StatusPill {{ background-color: {bg}; border: 1px solid {border}; border-radius: {radius}px; }}"
        )
        self._dot_label.setStyleSheet(f"color: {fg}; background: transparent; border: none;")
        self._text_label.setStyleSheet(f"color: {fg}; background: transparent; border: none;")


class SidebarNavButton(QWidget):
    """Sidebar navigation item with active border highlight and optional badge pill."""

    clicked = pyqtSignal()

    def __init__(self, title, badge_text="", badge_variant="ok", parent=None):
        super().__init__(parent)
        self._active = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(42)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 10, 0)
        layout.setSpacing(8)

        self._title_label = QLabel(title)
        self._title_label.setFont(make_font(10, bold=False))
        layout.addWidget(self._title_label, 1)

        self._badge = StatusPill(badge_text, variant=badge_variant, dot=False, compact=True)
        self._badge.setVisible(bool(badge_text))
        layout.addWidget(self._badge)

        self.setAttribute(Qt.WA_StyledBackground, True)
        self._apply_style()

    def set_active(self, active: bool):
        self._active = active
        self._apply_style()

    def set_badge(self, text: str, variant: str = "ok"):
        self._badge.setVisible(bool(text))
        if text:
            self._badge.set_status(text, variant=variant, dot=False)

    def _apply_style(self):
        if self._active:
            self.setStyleSheet(
                f"SidebarNavButton {{ background-color: {BG_ELEVATED}; "
                f"border: 1px solid {BORDER_ACTIVE}; border-radius: 9px; }}"
            )
            self._title_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700; border: none;")
        else:
            self.setStyleSheet(
                "SidebarNavButton { background-color: transparent; "
                "border: 1px solid transparent; border-radius: 9px; } "
                f"SidebarNavButton:hover {{ background-color: {BG_CARD}; }}"
            )
            self._title_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-weight: 500; border: none;")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)
