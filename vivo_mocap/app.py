"""The Vivo VideoMocap window: the original video on the left, the extracted 3D motion on the right."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QProcess,
    QProcessEnvironment,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__, bar_icons, engine, studio_link, theme
from .gl import configure_surface_format
from .history import History
from .scene import PEOPLE_FILE, SCENE_FILE, Take, find_takes
from .videoview import VideoReader, VideoView
from .viewport import LAYOUTS as VIEW_LAYOUTS, Viewport

VIDEO_FILTER = "Videos (*.mp4 *.mov *.avi *.mkv *.m4v *.webm);;All files (*.*)"
MAX_PEOPLE = 10
VIDEO_ITEM = "video:"  # Takes list entries that are an opened, not yet extracted video
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
ASSETS = Path(__file__).resolve().parent / "assets"
SPEEDS = [("0.1x", 0.1), ("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)]
# 35 mm equivalent focal lengths people usually shoot with
LENS_PRESETS = [
    ("Auto (estimate)", 0),
    ("13 mm  ·  phone ultra wide (0.5x)", 13),
    ("24 mm  ·  phone main camera (1x)", 24),
    ("28 mm  ·  wide / compact camera", 28),
    ("35 mm  ·  standard wide", 35),
    ("48 mm  ·  phone 2x", 48),
    ("50 mm  ·  standard lens", 50),
    ("77 mm  ·  phone 3x", 77),
    ("85 mm  ·  portrait lens", 85),
    ("120 mm  ·  phone 5x", 120),
    ("Custom…", -1),
]
SMOOTH_KEYS = ["smooth_finger_sec", "smooth_wrist_sec", "smooth_body_sec", "max_gap_sec", "min_conf"]
SMOOTH_PRESETS = {
    "Default": dict(smooth_finger_sec=0.045, smooth_wrist_sec=0.035, smooth_body_sec=0.0, max_gap_sec=0.4, min_conf=0.3),
    "Smooth": dict(smooth_finger_sec=0.08, smooth_wrist_sec=0.06, smooth_body_sec=0.03, max_gap_sec=0.6, min_conf=0.4),
    "Detailed": dict(smooth_finger_sec=0.025, smooth_wrist_sec=0.02, smooth_body_sec=0.0, max_gap_sec=0.25, min_conf=0.25),
}
SMOOTH_CHOICES = [
    ("Default (recommended)", "Default", "Balanced: steady fingers that still show detail. Good for most videos."),
    ("Smooth (calmer)", "Smooth", "Calmer motion with less jitter; small, fast finger moves get softened. For noisy or dark videos."),
    ("Detailed (sharper)", "Detailed", "Keeps fast, small moves; may jitter a little. For clean, bright, close-up videos."),
    ("Custom", "Custom", "Set each value yourself below."),
]
GAUGE_STYLE = (
    "QProgressBar { background: #3a3d44; border: none; border-radius: 3px; }"
    "QProgressBar::chunk { background: #0a78e6; border-radius: 3px; }"
)


def transport_icon(kind: str, size: int = 32) -> QIcon:
    """White playback icons drawn as shapes (the ⏮ ⏭ characters come out as coloured emoji on Windows)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#ececec"))
    u = size / 32.0

    def triangle(x0, x1):  # pointing from x0 to x1
        painter.drawPolygon(QPolygonF([QPointF(x0 * u, 8 * u), QPointF(x0 * u, 24 * u), QPointF(x1 * u, 16 * u)]))

    if kind == "play":
        triangle(11, 24)
    elif kind == "reverse":
        triangle(21, 8)
    elif kind == "pause":
        painter.drawRect(QRectF(10 * u, 8 * u, 4 * u, 16 * u))
        painter.drawRect(QRectF(18 * u, 8 * u, 4 * u, 16 * u))
    elif kind == "back":
        triangle(19, 9)
        painter.drawRect(QRectF(21 * u, 8 * u, 2.5 * u, 16 * u))
    elif kind == "next":
        painter.drawRect(QRectF(8.5 * u, 8 * u, 2.5 * u, 16 * u))
        triangle(13, 23)
    elif kind == "first":
        painter.drawRect(QRectF(8 * u, 8 * u, 3 * u, 16 * u))
        triangle(23, 11)
    elif kind == "last":
        triangle(9, 21)
        painter.drawRect(QRectF(21 * u, 8 * u, 3 * u, 16 * u))
    painter.end()
    return QIcon(pixmap)


def fold_icon(shown: bool) -> QIcon:
    """The arrow of a header that folds what is under it, as in the other programs."""
    pixmap = QPixmap(56, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#c8c8c8"))
    corners = ((10, 15), (38, 15), (24, 35)) if shown else ((15, 10), (15, 38), (35, 24))
    painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
    painter.end()
    return QIcon(pixmap)


class TimelineSlider(QSlider):
    """A slider that jumps to where the groove is clicked (and can be dragged from there)."""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            from PySide6.QtWidgets import QStyle, QStyleOptionSlider

            option = QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self)
            if not handle.contains(event.position().toPoint()):
                groove = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderGroove, self)
                span = max(groove.width() - handle.width(), 1)
                x = int(event.position().x()) - groove.x() - handle.width() // 2
                value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), x, span)
                self.setValue(value)
                self.sliderMoved.emit(value)
        super().mousePressEvent(event)


def clock(seconds: float) -> str:
    m, s = divmod(max(seconds, 0.0), 60.0)
    return f"{int(m)}:{s:05.2f}"


def duration_text(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    if seconds < 60:
        return f"{max(5, int(round(seconds / 5.0)) * 5)} s"
    minutes = int(round(seconds / 60.0))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def send_to_recycle_bin(path: Path) -> str:
    """Move a file or folder to the Windows Recycle Bin. Returns an error text, or "" on success."""
    if sys.platform != "win32":
        return "the Recycle Bin is only supported on Windows"
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL), ("hNameMappings", ctypes.c_void_p),
                    ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
    op = SHFILEOPSTRUCTW(wFunc=FO_DELETE, pFrom=str(Path(path).resolve()) + "\0\0",
                         fFlags=FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI)
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if code != 0 or op.fAnyOperationsAborted:
        return f"Windows error {code} (a file in it may still be open)"
    return "" if not Path(path).exists() else "still there after deleting"


class VideoOpener(QThread):
    """Opens a video and reads its first frame off the UI thread: on a network drive this can take many seconds."""

    opened = Signal(int, object, str)  # ticket, VideoReader or None, error text

    def __init__(self, ticket: int, path: str, parent=None) -> None:
        super().__init__(parent)
        self.ticket, self.path = ticket, path

    def run(self) -> None:
        try:
            reader = VideoReader(self.path)
            reader.frame(0)
            self.opened.emit(self.ticket, reader, "")
        except Exception as error:  # noqa: BLE001
            self.opened.emit(self.ticket, None, str(error))


class ProgressPanel(QWidget):
    """What the program is doing, above the log: a header with the percentage, two lines of text and a bar.
    It looks the same in Vivo VideoMocap, Lissom Motion Refine, Rigsmith AutoRig and One Click Retarget."""

    COLOURS = {"ready": "#808080", "busy": "#9cc8ff", "ok": "#5ec26a", "error": "#ff6b6b"}

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("progressPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedHeight(90)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(6)
        head = QWidget()
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        row = QHBoxLayout(head)
        row.setContentsMargins(12, 0, 12, 0)
        title = QLabel("Progress")
        title.setObjectName("panelTitle")
        self.percent = QLabel("")
        self.percent.setObjectName("dim")
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(self.percent)
        layout.addWidget(head)
        self.label = QLabel()
        self.label.setWordWrap(True)  # a long step name must never make the window wider
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.label.setContentsMargins(12, 0, 12, 0)
        layout.addWidget(self.label, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setObjectName("progressBar")
        self.bar.valueChanged.connect(lambda v: self.percent.setText(f"{v // 10}%" if v > 0 else ""))
        holder = QHBoxLayout()
        holder.setContentsMargins(12, 0, 12, 0)
        holder.addWidget(self.bar)
        layout.addLayout(holder)
        self.say("Ready", "ready")

    def say(self, text: str, kind: str = "busy") -> None:
        self.label.setText(text)
        self.label.setStyleSheet(f"color: {self.COLOURS[kind]};")


class LogPanel(QWidget):
    """The log under the left panel: a header that folds it, a Clear button, and one line per message with its time.
    It looks the same in Vivo VideoMocap, Lissom Motion Refine, Rigsmith AutoRig and One Click Retarget."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QWidget()
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        row = QHBoxLayout(head)
        row.setContentsMargins(0, 0, 8, 0)
        row.setSpacing(0)
        self.header = QToolButton()
        self.header.setObjectName("category")
        self.header.setText("Log")
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setCheckable(True)
        self.header.setChecked(True)
        self.header.setIcon(fold_icon(True))
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.toggled.connect(self._fold)
        row.addWidget(self.header, 1)
        clear = QPushButton("Clear")
        clear.setObjectName("logClear")
        clear.setToolTip("Empties the log")
        row.addWidget(clear)
        layout.addWidget(head)
        self.text = QTextEdit()
        self.text.setObjectName("log")
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(90)
        self.text.setUndoRedoEnabled(False)
        self.text.document().setMaximumBlockCount(3000)
        self.text.document().setDocumentMargin(4)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        clear.clicked.connect(self.text.clear)
        layout.addWidget(self.text, 1)

    def _fold(self, shown: bool) -> None:
        self.header.setIcon(fold_icon(shown))
        self.text.setVisible(shown)
        self.setMaximumHeight(16777215 if shown else 28)

    def add(self, line: str, style: QTextCharFormat) -> None:
        cursor = self.text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.text.document().isEmpty():
            cursor.insertBlock()
        # lines as far apart as in the two programs made with Tk, which round the font's height up to whole pixels
        font, scale = self.text.fontMetrics(), self.text.devicePixelRatioF()
        height = (math.ceil(font.ascent() * scale) + math.ceil(font.descent() * scale)) / scale
        lines = QTextBlockFormat()
        lines.setLineHeight(height, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
        cursor.setBlockFormat(lines)
        dim = QTextCharFormat()
        dim.setForeground(QColor("#5a5a5a"))
        cursor.insertText(time.strftime("[%H:%M:%S] "), dim)
        cursor.insertText(line, style)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()


class Note(QLabel):
    """A small text under a row. It takes no room while it is empty."""

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setVisible(bool(text))


class Category(QWidget):
    """One collapsible category of the details panel: a header bar and rows of 'name | value'."""

    NAME_WIDTH = 170

    def __init__(self, title: str, expanded: bool = True) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = QToolButton()
        self.header.setObjectName("category")
        self.header.setText(title)
        self.header.setFixedHeight(28)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setCheckable(True)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.toggled.connect(self._toggled)
        outer.addWidget(self.header)
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(0)
        outer.addWidget(self.body)
        self.header.setChecked(expanded)
        self._toggled(expanded)

    def _toggled(self, expanded: bool) -> None:
        self.header.setIcon(fold_icon(expanded))
        self.body.setVisible(expanded)

    def add_row(self, name: str, value: QWidget | QLayout | None, tip: str = "", stretch: bool = False) -> QFrame:
        row = QFrame()
        row.setObjectName("row")
        row.setMinimumHeight(28)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(22, 2, 10, 2)
        layout.setSpacing(6)
        label = QLabel(name)
        label.setFixedWidth(self.NAME_WIDTH)
        layout.addWidget(label)
        if isinstance(value, QLayout):
            layout.addLayout(value, 1)
        elif value is not None:
            layout.addWidget(value, 1 if stretch else 0)
        if not stretch:
            layout.addStretch(1)
        if tip:
            row.setToolTip(tip)
        self.rows.addWidget(row)
        return row

    def add_note(self, text: str) -> QLabel:
        note = Note(text)
        note.setObjectName("note")
        note.setWordWrap(True)
        note.setContentsMargins(22 + self.NAME_WIDTH + 6, 0, 10, 6)
        self.rows.addWidget(note)
        note.setVisible(bool(text))
        return note


class AxisGizmo(QWidget):
    """The small X Y Z cross in the corner of the 3D view."""

    def __init__(self, viewport: Viewport) -> None:
        super().__init__(viewport)
        self.viewport = viewport
        self.setFixedSize(64, 64)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, _event) -> None:
        yaw, pitch = np.radians(self.viewport.yaw), np.radians(self.viewport.pitch)
        forward = -np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, forward)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = painter.font()
        font.setPointSize(7)
        font.setBold(True)
        painter.setFont(font)
        centre = QPointF(24.0, 40.0)
        axes = [("X", (1.0, 0.0, 0.0), "#e0483c"), ("Y", (0.0, 1.0, 0.0), "#6cc24a"), ("Z", (0.0, 0.0, 1.0), "#3c8cf0")]
        for label, axis, colour in sorted(axes, key=lambda item: np.dot(item[1], forward), reverse=True):
            direction = QPointF(float(np.dot(axis, right)), -float(np.dot(axis, up)))
            tip = centre + direction * 20.0
            pen = QPen(QColor(colour))
            pen.setWidthF(1.8)
            painter.setPen(pen)
            painter.drawLine(centre, tip)
            offset = direction * 8.0
            painter.drawText(QRectF(tip.x() + offset.x() - 6, tip.y() + offset.y() - 6, 12, 12), Qt.AlignmentFlag.AlignCenter, label)
        painter.end()


def toggle(text: str, checked: bool, tip: str, slot) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("toggle")
    button.setCheckable(True)
    button.setChecked(checked)
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.toggled.connect(slot)
    return button


def bar_icon(kind: str, primary: bool = False) -> QIcon:
    """One of the top bar's icons (bar_icons.py), the same in every program."""
    icon = QIcon()
    for mode, colour in ((QIcon.Mode.Normal, "#ffffff" if primary else "#d8d8d8"),
                         (QIcon.Mode.Disabled, "#7c8794" if primary else "#5a5a5a")):
        for scale in (1, 1.25, 1.5, 1.75, 2, 3):
            pixmap = QPixmap()
            pixmap.loadFromData(bar_icons.png(kind, round(18 * scale), colour, gap=round(4 * scale)))
            pixmap.setDevicePixelRatio(scale)
            icon.addPixmap(pixmap, mode)
    return icon


def command(text: str, tip: str, slot, primary: bool = False) -> QToolButton:
    kind, _, text = text.partition("  ")
    button = QToolButton()
    button.setIcon(bar_icon(kind, primary))
    button.setIconSize(QSize(22, 18))
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setObjectName("commandPrimary" if primary else "command")
    button.setText(text)
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.clicked.connect(slot)
    return button


def hint_label(text: str, colour: str = "#f0f0f0") -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {colour}; background: transparent;")
    label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return label


class HistoryKeys(QObject):
    """Lets Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y through a number field to the window."""

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.modifiers() & Qt.KeyboardModifier.ControlModifier \
                and event.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            event.ignore()
            return True
        return False


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Vivo VideoMocap {__version__}")
        self.resize(1600, 900)
        self.setAcceptDrops(True)
        self.settings = QSettings("VivoVideoMocap", "Standalone")
        self.take: Take | None = None
        self.video_path: str = ""
        self.process: QProcess | None = None
        self.process_kind = ""
        self.process_buffer = ""
        self.export_target = ""
        self.confirming = False  # the export that runs is for Confirm
        self.stage_index, self.stage_count = 0, len(engine.STAGES)
        self.playing = False
        self.play_time = 0.0
        self.frame = 0
        self.speed = 1.0
        self.direction = 1  # 1 forward, -1 backwards
        self._last_tick = time.perf_counter()

        self.setCentralWidget(self._build())
        self._build_shortcuts()
        self._build_history()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(15)

        self.engine_edit.setText(engine.find_engine(self.settings.value("engine", "")))
        self.python_edit.setText(engine.find_python(self.settings.value("python", "")))
        self.lissom_edit.setText(engine.find_lissom(self.engine_edit.text().strip(), self.settings.value("lissom", "")))
        self.check_lissom()
        self.check_engine()
        self.refresh_takes()
        self.range_changed()
        self.view_changed()
        self.write_log("Drop a video on the window, or press Open Video. Then press Extract Motion.")
        self.write_log("Video: wheel zooms, drag pans, double click resets.   3D: left drag orbits, right drag pans, wheel zooms.")
        self.write_log("Keys: Space play / pause,  Left / Right one frame,  Home / End first / last frame.")
        self.update_buttons()

    # ================================================================== layout
    def _build(self) -> QWidget:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_command_bar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_views())
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 1200])  # the panel is as wide in every program
        root_layout.addWidget(splitter, 1)
        return root

    def _build_command_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("commandBar")
        bar.setFixedHeight(43)  # 42 and the line under it, as in every program
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(4)
        head = QWidget()  # as wide in every program, so that the buttons start at the same place
        head.setObjectName("commandHead")
        head.setMinimumWidth(345)
        head_layout = QHBoxLayout(head)
        head_layout.setContentsMargins(10, 0, 8, 0)
        head_layout.setSpacing(8)
        logo = QLabel()
        icon_path = ASSETS / "icon.png"
        if icon_path.exists():
            logo.setPixmap(QPixmap(str(icon_path)).scaled(26, 26, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        head_layout.addWidget(logo)
        brand = QLabel("Vivo VideoMocap")
        brand.setObjectName("brand")
        head_layout.addWidget(brand)
        tagline = QLabel("Video → 3D motion · Body + Fingers")
        tagline.setObjectName("tagline")
        head_layout.addWidget(tagline)
        head_layout.addStretch(1)
        layout.addWidget(head)
        self.open_button = command("open  Open Video", "Pick the video to capture (a fixed camera works best). You can also drop a video on the window.", self.browse_video)
        self.extract_button = command("play  Extract Motion", "Run body (GVHMR) and hand (WiLoR) capture on the video. Finished steps are kept, so running it again is quick.", self.extract, primary=True)
        self.resmooth_button = command("again  Re-apply Smoothing", "Run only the merge and smoothing step again with the Smoothing settings on the left (a few seconds).", self.resmooth)
        self.stop_button = command("stop  Stop", "Stop the running extraction.", self.stop_process)
        self.export_button = command("export  Export FBX / BVH", "Write the take as FBX and BVH (SMPL-X skeleton with fingers) to a folder you pick.", self.export)
        self.folder_button = command("folder  Output Folder", "Open the take's folder (results, overlay videos, exports).", self.open_take_folder)
        self.confirm_button = command("confirm  Confirm", "Keep this motion in Actorsmith Studio: it shows under My Motions on the left, "
                                      "ready for the next steps. No file has to be exported.", self.confirm)
        self.confirm_button.setVisible(studio_link.active())
        self.reset_button = command("reset  Reset…", "Start again: the options back to their defaults, the open video or take closed, or everything. Nothing on disk is deleted.", self.show_reset_menu)
        for button in (self.open_button, self.extract_button, self.resmooth_button, self.stop_button, self.confirm_button, self.export_button,
                       self.folder_button, self.reset_button):
            layout.addWidget(button)
        layout.addStretch(1)
        self.take_label = QLabel("")
        self.take_label.setObjectName("dim")
        layout.addWidget(self.take_label)
        return bar

    def _build_left(self) -> QWidget:
        details = QWidget()
        details.setObjectName("details")
        dl = QVBoxLayout(details)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(0)

        inp = Category("Input")
        row = QHBoxLayout()
        row.setSpacing(4)
        self.video_edit = QLineEdit()
        self.video_edit.setReadOnly(True)
        self.video_edit.setPlaceholderText("mp4 / mov / avi, or drop a file on the window")
        browse = QPushButton("...")
        browse.setObjectName("small")
        browse.setFixedWidth(34)
        browse.clicked.connect(self.browse_video)
        row.addWidget(self.video_edit, 1)
        row.addWidget(browse)
        inp.add_row("Video", row, "The video to capture: whole bodies in view, camera on a tripod.", stretch=True)
        self.video_info = inp.add_note("")
        self.range_box = QCheckBox("Only part of the video")
        self.range_box.setToolTip("Capture only the part between Start and End. Much faster for long videos; the part becomes its own take.")
        self.range_box.toggled.connect(self.range_changed)
        inp.add_row("Range", self.range_box, "Capture only the part between Start and End: much faster for long videos.")
        self.range_spins = {}
        self.range_rows = []
        for key, label in (("start", "    Start"), ("end", "    End")):
            spin = self._number(0.0, 0.0, 0.1, 0.0, decimals=2)
            spin.setSuffix(" s")
            spin.valueChanged.connect(self.range_changed)
            here = QPushButton("Set to Playhead")
            here.setObjectName("small")
            here.setToolTip(f"Use the current frame of the video as the {key}.")
            here.clicked.connect(lambda _=False, k=key: self.range_to_playhead(k))
            cell = QHBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(spin)
            cell.addWidget(here)
            cell.addStretch(1)
            self.range_spins[key] = spin
            self.range_rows.append(inp.add_row(label, cell, f"{key.title()} of the part to capture, in seconds.", stretch=True))
        self.range_note = inp.add_note("")
        dl.addWidget(inp)

        ext = Category("Extraction")
        self.people_spin = QSpinBox()
        self.people_spin.setRange(1, MAX_PEOPLE)
        self.people_spin.setValue(int(self.settings.value("people", 1)))
        self.people_spin.setFixedWidth(110)
        self.people_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.people_spin.setSuffix("  person")
        self.people_spin.valueChanged.connect(lambda v: self.people_spin.setSuffix("  person" if v == 1 else "  people"))
        self.people_spin.setSuffix("  person" if self.people_spin.value() == 1 else "  people")
        ext.add_row("People to Track", self.people_spin, "How many people to capture. The biggest people in view (closest, longest on screen) come first; "
                    "each gets its own body, fingers and FBX / BVH. Every extra person adds about the time of one more run.")
        self.lens_combo = QComboBox()
        for label, mm in LENS_PRESETS:
            self.lens_combo.addItem(label, mm)
        self.focal_spin = self._number(5, 400, 1, 35, decimals=0)
        self.focal_spin.setSuffix(" mm")
        saved_mm = int(float(self.settings.value("f_mm", 0)))
        preset = next((i for i, (_, mm) in enumerate(LENS_PRESETS) if mm == saved_mm), len(LENS_PRESETS) - 1)
        if preset == len(LENS_PRESETS) - 1:
            self.focal_spin.setValue(saved_mm)
        self.lens_combo.setCurrentIndex(preset)
        self.lens_combo.currentIndexChanged.connect(self.lens_changed)
        ext.add_row("Lens Focal Length", self.lens_combo, "35 mm equivalent focal length of the camera. Pick the camera you shot with, or Custom to type it. "
                    "Auto guesses it; the right value makes depth and walking distances more accurate.", stretch=True)
        self.focal_row = ext.add_row("    Custom (mm)", self.focal_spin, "35 mm equivalent focal length in millimetres.")
        self.lens_changed()
        self.render_box = QCheckBox()
        self.render_box.setChecked(self.settings.value("render", "false") == "true")
        ext.add_row("Overlay Videos", self.render_box, "Also write mp4 overlay videos of person 1 (original | overlay, world view). The window shows the overlay live either way.")
        self.floor_box = QCheckBox()
        self.floor_box.setChecked(self.settings.value("feet_on_floor", "true") == "true")
        ext.add_row("Feet on Floor", self.floor_box,
                    "On: whenever a foot is planted it touches the floor, which removes the slow up / down drift of the "
                    "body (jumps and lifted feet are kept). Turn off for people who barely touch the ground "
                    "(wires, hanging, trampoline): then the floor height is set once for the whole take. "
                    "Changing it on a finished take only redoes the last steps (seconds).")
        self.level_box = QCheckBox()
        self.level_box.setChecked(self.settings.value("lying_on_floor", "true") == "true")
        ext.add_row("Lying on Floor", self.level_box,
                    "On: when the camera stands still, someone who falls or lies down lies on the floor instead of leaning "
                    "out of it. Standing and walking are not changed, and neither are videos with a moving camera. "
                    "Turn off when someone lies on a sofa or a bed. "
                    "Changing it on a finished take redoes the steps after the hands (no new capture).")
        self.refine_box = QCheckBox()
        self.refine_box.setChecked(self.settings.value("refine", "true") == "true")
        ext.add_row("Clean Up (Lissom)", self.refine_box,
                    "Run the body motion through Lissom Motion Refine: feet that stand stay pinned (no sliding), single-frame "
                    "pops are repaired and jitter is filtered as strongly as the capture is noisy. Bone lengths and "
                    "fingers are kept. Needs Lissom Motion Refine (Engine > Lissom Folder). "
                    "Changing it on a finished take only redoes the last steps (seconds).")
        self.export_box = QCheckBox()
        self.export_box.setChecked(self.settings.value("auto_export", "true") == "true")
        ext.add_row("Write FBX / BVH", self.export_box, "Write <take>.fbx and <take>.bvh (person 2: <take>_p2 ...) into the take folder when extraction finishes.")
        dl.addWidget(ext)

        smooth = Category("Smoothing")
        self.smooth_combo = QComboBox()
        for label, key, tip in SMOOTH_CHOICES:
            self.smooth_combo.addItem(label, key)
            self.smooth_combo.setItemData(self.smooth_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        smooth.add_row("Preset", self.smooth_combo, "Default suits most videos. Choose Custom to set each value yourself.", stretch=True)
        self.smooth_note = smooth.add_note("")
        self.smooth_spins = {}
        self.smooth_rows = []
        for key, label, tip in (
            ("smooth_finger_sec", "Fingers", "Gaussian smoothing of finger rotations, in seconds. Higher = calmer fingers, less detail."),
            ("smooth_wrist_sec", "Wrists", "Gaussian smoothing of the wrist rotations from the hand model, in seconds."),
            ("smooth_body_sec", "Body", "Extra smoothing of the body. GVHMR is already smooth; 0 keeps it as is."),
            ("max_gap_sec", "Fill Hand Gaps Up To", "Hand detections missing for shorter than this are filled in smoothly; longer gaps fade to a relaxed hand."),
            ("min_conf", "Hand Confidence", "Hand detections below this confidence are ignored."),
        ):
            spin = self._number(0.0, 2.0, 0.005 if key != "min_conf" else 0.05, float(self.settings.value(f"custom_{key}", self.settings.value(key, SMOOTH_PRESETS["Default"][key]))), decimals=3)
            spin.valueChanged.connect(self.smoothing_edited)
            self.smooth_spins[key] = spin
            self.smooth_rows.append(smooth.add_row(label, spin, tip))
        smooth.add_note("Change these, then press Re-apply Smoothing: only the last steps run again.")
        keys = [k for _, k, _ in SMOOTH_CHOICES]
        saved = self.settings.value("smooth_preset", None)
        if saved not in keys:  # settings from before presets: Default if they match it, else Custom
            values = {k: float(self.settings.value(k, SMOOTH_PRESETS["Default"][k])) for k in SMOOTH_KEYS}
            saved = "Default" if all(abs(values[k] - SMOOTH_PRESETS["Default"][k]) < 1e-6 for k in SMOOTH_KEYS) else "Custom"
            if saved == "Custom":
                for k in SMOOTH_KEYS:
                    self.smooth_spins[k].setValue(values[k])
        self.custom_smoothing = {k: self.smooth_spins[k].value() for k in SMOOTH_KEYS}
        self.smooth_combo.setCurrentIndex(keys.index(saved))
        self.smooth_combo.currentIndexChanged.connect(self.smoothing_preset_changed)
        self.smoothing_preset_changed()
        dl.addWidget(smooth)

        eng = Category("Engine", expanded=False)
        self.engine_edit = QLineEdit()
        self.engine_edit.editingFinished.connect(self.check_engine)
        engine_row = QHBoxLayout()
        engine_row.setSpacing(4)
        engine_row.addWidget(self.engine_edit, 1)
        pick_engine = QPushButton("...")
        pick_engine.setObjectName("small")
        pick_engine.setFixedWidth(34)
        pick_engine.clicked.connect(self.browse_engine)
        engine_row.addWidget(pick_engine)
        eng.add_row("Engine Folder", engine_row, "The Vivo VideoMocap folder that holds pipeline\\, GVHMR\\ and WiLoR\\ (the program's own folder).", stretch=True)
        self.python_edit = QLineEdit()
        self.python_edit.editingFinished.connect(self.check_engine)
        python_row = QHBoxLayout()
        python_row.setSpacing(4)
        python_row.addWidget(self.python_edit, 1)
        pick_python = QPushButton("...")
        pick_python.setObjectName("small")
        pick_python.setFixedWidth(34)
        pick_python.clicked.connect(self.browse_python)
        python_row.addWidget(pick_python)
        eng.add_row("Engine Python", python_row, "python.exe of the engine environment: engine\\env\\python.exe, made by Setup Engine.", stretch=True)
        self.lissom_edit = QLineEdit()
        self.lissom_edit.editingFinished.connect(self.check_lissom)
        lissom_row = QHBoxLayout()
        lissom_row.setSpacing(4)
        lissom_row.addWidget(self.lissom_edit, 1)
        pick_lissom = QPushButton("...")
        pick_lissom.setObjectName("small")
        pick_lissom.setFixedWidth(34)
        pick_lissom.clicked.connect(self.browse_lissom)
        lissom_row.addWidget(pick_lissom)
        eng.add_row("Lissom Folder", lissom_row, "The Lissom Motion Refine folder (its source folder, or the app folder of an "
                    "unpacked release) used by Clean Up. Found by itself when it sits next to this program's folder.", stretch=True)
        self.engine_status = eng.add_note("")
        self.lissom_status = eng.add_note("")
        dl.addWidget(eng)
        dl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(details)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)

        lower = QWidget()
        ll = QVBoxLayout(lower)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.setSpacing(6)
        head = QWidget()  # a header bar with its button, as the log has
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        heading_row = QHBoxLayout(head)
        heading_row.setContentsMargins(12, 0, 8, 0)
        heading = QLabel("Takes   (click one to view it)")
        heading.setObjectName("panelTitle")
        heading_row.addWidget(heading)
        heading_row.addStretch(1)
        self.delete_take_button = QPushButton("Delete")
        self.delete_take_button.setObjectName("logClear")
        self.delete_take_button.setToolTip("Delete the selected take (its folder goes to the Recycle Bin; the original video is kept). Key: Delete")
        self.delete_take_button.clicked.connect(self.delete_selected)
        heading_row.addWidget(self.delete_take_button)
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("search")
        self.search_edit.setPlaceholderText("Search Takes")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.filter_takes)
        ll.addWidget(self.search_edit)
        box = QVBoxLayout()
        box.setSpacing(0)
        header = QLabel("Name  ·  frames  ·  fps")
        header.setObjectName("listHeader")
        box.addWidget(header)
        self.take_list = QListWidget()
        self.take_list.setAlternatingRowColors(True)
        self.take_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.take_list.setMinimumHeight(90)
        self.take_list.itemClicked.connect(self.take_clicked)
        self.take_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.take_list.customContextMenuRequested.connect(self.take_menu)
        self.take_list.currentItemChanged.connect(lambda *_: self.update_buttons())
        delete_key = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.take_list)
        delete_key.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_key.activated.connect(self.delete_selected)
        box.addWidget(self.take_list, 1)
        ll.addLayout(box, 2)

        self.progress_panel = ProgressPanel()
        self.progress = self.progress_panel.bar

        self.log_panel = LogPanel()
        self.log = self.log_panel.text

        left = QSplitter(Qt.Orientation.Vertical)
        takes = QWidget()
        column = QVBoxLayout(takes)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(head)
        column.addWidget(lower, 1)
        left.addWidget(scroll)
        left.addWidget(takes)
        left.addWidget(self.progress_panel)
        left.addWidget(self.log_panel)
        left.setChildrenCollapsible(False)
        for i, stretch in enumerate((3, 2, 0, 0)):  # the progress and the log stand at the same height in every program
            left.setStretchFactor(i, stretch)
        left.setSizes([360, 240, 90, 200])
        return left

    def _view_header(self, title: str, widgets: list[QWidget]) -> QWidget:
        header = QWidget()
        header.setObjectName("viewHeader")
        header.setFixedHeight(34)  # as in every program
        layout = QHBoxLayout(header)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)
        label = QLabel(title)
        label.setObjectName("viewTitle")
        layout.addWidget(label)
        layout.addSpacing(8)
        for widget in widgets:
            if widget is None:
                layout.addStretch(1)
            else:
                layout.addWidget(widget)
        return header

    def _build_views(self) -> QWidget:
        # ---- original video + overlay
        self.video_view = VideoView()
        self.video_toggle = toggle("Video", True, "Show the video frame (off: overlay on black).", self.view_changed)
        self.overlay_mesh = toggle("Mesh", True, "Draw the extracted body mesh over the video.", self.view_changed)
        self.overlay_bones = toggle("Bones", True, "Draw the skeleton (body orange, fingers yellow) over the video.", self.view_changed)
        self.overlay_points = toggle("Hand Points", False, "Raw 2D hand detections before smoothing (left hand green, right hand pink).", self.view_changed)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(5, 100)
        self.opacity_slider.setValue(int(self.settings.value("opacity", 55)))
        self.opacity_slider.setFixedWidth(90)
        self.opacity_slider.setToolTip("Mesh opacity on the video")
        self.opacity_slider.valueChanged.connect(self.view_changed)
        opacity_label = QLabel("Opacity")
        opacity_label.setObjectName("dim")
        fit = QPushButton("Fit")
        fit.setObjectName("toggle")
        fit.setToolTip("Reset zoom and pan (or double click the video).")
        fit.clicked.connect(lambda: self.video_view.reset_view())
        video_panel = QWidget()
        vl = QVBoxLayout(video_panel)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        vl.addWidget(self._view_header("Original Video", [self.video_toggle, self.overlay_mesh, self.overlay_bones, self.overlay_points, None, opacity_label, self.opacity_slider, fit]))
        vl.addWidget(self.video_view, 1)
        video_overlay = QVBoxLayout(self.video_view)
        video_overlay.setContentsMargins(10, 8, 10, 8)
        self.video_hint = hint_label("Drop a video here, or press Open Video.", "#9cc8ff")
        video_overlay.addWidget(self.video_hint)
        video_overlay.addStretch(1)
        self.loading_panel = QFrame()
        self.loading_panel.setObjectName("loadingPanel")
        self.loading_panel.setStyleSheet("#loadingPanel { background: rgba(20, 21, 24, 225); border: 1px solid #3a3d44; border-radius: 6px; }")
        lp = QVBoxLayout(self.loading_panel)
        lp.setContentsMargins(18, 14, 18, 14)
        lp.setSpacing(8)
        self.loading_label = QLabel("Opening video…")
        self.loading_label.setStyleSheet("color: #f0f0f0; background: transparent;")
        self.loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_bar = QProgressBar()
        self.loading_bar.setRange(0, 0)  # busy: opening a file reports no progress
        self.loading_bar.setTextVisible(False)
        self.loading_bar.setFixedHeight(8)
        self.loading_bar.setFixedWidth(320)
        self.loading_bar.setStyleSheet(GAUGE_STYLE)
        self.loading_note = QLabel("")
        self.loading_note.setObjectName("dim")
        self.loading_note.setStyleSheet("background: transparent;")
        self.loading_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lp.addWidget(self.loading_label)
        lp.addWidget(self.loading_bar, 0, Qt.AlignmentFlag.AlignCenter)
        lp.addWidget(self.loading_note)
        self.loading_panel.setVisible(False)
        video_overlay.addWidget(self.loading_panel, 0, Qt.AlignmentFlag.AlignCenter)
        video_overlay.addStretch(1)

        # ---- 3D viewport
        self.viewport = Viewport()
        self.view_mesh = toggle("Mesh", True, "Draw the body mesh.", self.view_changed)
        self.view_bones = toggle("Bones", True, "Draw the skeleton on top of the mesh.", self.view_changed)
        self.view_grid = toggle("Grid", True, "Ground grid (0.5 m squares).", self.view_changed)
        self.view_trail = toggle("Trail", True, "Path of the hips on the ground (bright part: already played).", self.view_changed)
        self.view_camera = toggle("Camera", False, "Where the video camera stood.", self.view_changed)
        self.view_follow = toggle("Follow", self.settings.value("view_follow", "false") == "true",
                                  "Camera moves with the subject when it walks. Off: the camera stays where you put it.", self.view_changed)
        self.view_layout = QComboBox()
        for key, (label, _) in VIEW_LAYOUTS.items():
            self.view_layout.addItem(label, key)
        saved_layout = self.settings.value("view_layout", "1")
        self.view_layout.setCurrentIndex(max(self.view_layout.findData(saved_layout), 0))
        for key in VIEW_LAYOUTS:
            self.viewport.set_view_kinds(key, self.settings.value(f"view_kinds/{key}", None))
        self.viewport.on_views_changed = self.save_views
        self.view_layout.setToolTip("Several views at once (Perspective, Top, Side, Bottom...). Click a view's name (bottom left) "
                                    "to change it; double click a view to show it big, double click again to go back. "
                                    "Flat views: drag to move, wheel to zoom.")
        self.view_layout.setMinimumWidth(90)  # gives way when the window is narrow
        self.view_layout.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view_layout.currentIndexChanged.connect(self.view_changed)
        reset = QPushButton("Reset View")
        reset.setObjectName("toggle")
        reset.clicked.connect(lambda: self.viewport.reset_camera())
        view_panel = QWidget()
        pl = QVBoxLayout(view_panel)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)
        pl.addWidget(self._view_header("3D Viewport", [self.view_mesh, self.view_bones, self.view_grid, self.view_trail, self.view_camera, self.view_follow, self.view_layout, None, reset]))
        pl.addWidget(self.viewport, 1)
        overlay = QVBoxLayout(self.viewport)
        overlay.setContentsMargins(10, 8, 10, 8)
        overlay.setSpacing(2)
        self.status = hint_label("No take loaded. Extract a video or pick a take on the left.", "#9cc8ff")
        self.status.setWordWrap(True)
        overlay.addWidget(self.status)
        overlay.addStretch(1)
        self.gizmo = AxisGizmo(self.viewport)
        overlay.addWidget(self.gizmo, 0, Qt.AlignmentFlag.AlignRight)
        self.viewport.on_camera_changed = self.camera_changed

        views = QSplitter(Qt.Orientation.Horizontal)
        views.addWidget(video_panel)
        views.addWidget(view_panel)
        views.setChildrenCollapsible(False)
        views.setSizes([600, 600])

        # ---- transport, shared by both views
        transport_bar = QWidget()
        transport_bar.setObjectName("transport")
        transport_bar.setFixedHeight(36)  # as in every program
        transport = QHBoxLayout(transport_bar)
        transport.setContentsMargins(8, 5, 10, 5)
        transport.setSpacing(8)
        self.first_button = self._transport_button("first", "First frame (Home)", lambda: self.seek(0))
        self.back_button = self._transport_button("back", "One frame back (Left)", lambda: self.step(-1))
        self.reverse_button = self._transport_button("reverse", "Play backwards / pause", lambda: self.toggle_play(-1))
        self.play_button = self._transport_button("play", "Play / pause (Space)", lambda: self.toggle_play(1))
        self.next_button = self._transport_button("next", "One frame on (Right)", lambda: self.step(1))
        self.last_button = self._transport_button("last", "Last frame (End)", lambda: self.seek(10 ** 9))
        self.slider = TimelineSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.seek)
        self.slider.sliderPressed.connect(lambda: self.seek(self.slider.value()))
        self.frame_label = QLabel("0 / 0     0.00 s")
        self.frame_label.setMinimumWidth(150)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.speed_combo = QComboBox()
        for label, _ in SPEEDS:
            self.speed_combo.addItem(label)
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.setToolTip("Playback speed")
        self.speed_combo.currentIndexChanged.connect(lambda i: setattr(self, "speed", SPEEDS[i][1]))
        self.loop_box = QCheckBox("Loop")
        self.loop_box.setChecked(True)
        for widget in (self.first_button, self.back_button, self.reverse_button, self.play_button, self.next_button, self.last_button, self.slider, self.frame_label, self.speed_combo, self.loop_box):
            transport.addWidget(widget, 1 if widget is self.slider else 0)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(views, 1)
        rl.addWidget(transport_bar)
        return right

    def _transport_button(self, icon: str, tip: str, slot) -> QPushButton:
        button = QPushButton()
        button.setIcon(transport_icon(icon, 60))
        button.setIconSize(QSize(20, 20))
        button.setObjectName("play")
        button.setFixedSize(40, 26)
        button.setToolTip(tip)
        button.clicked.connect(slot)
        return button

    def _build_shortcuts(self) -> None:
        for key, slot in ((Qt.Key.Key_Space, lambda: self.toggle_play(self.direction)), (Qt.Key.Key_Left, lambda: self.step(-1)), (Qt.Key.Key_Right, lambda: self.step(1)),
                          (Qt.Key.Key_Home, lambda: self.seek(0)), (Qt.Key.Key_End, lambda: self.seek(10 ** 9))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)
        # undo / redo of the settings; in a number field too, whose own undo knows only what was typed there
        for key, slot in (("Ctrl+Z", self.undo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Y", self.redo)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)
        self._history_keys = HistoryKeys(self)
        for spin in self.findChildren(QAbstractSpinBox):
            spin.installEventFilter(self._history_keys)
            spin.lineEdit().installEventFilter(self._history_keys)

    # ================================================================== undo / redo of the settings
    def _build_history(self) -> None:
        self.history = History(self._settings_now, self._settings_back, lambda: QApplication.mouseButtons() != Qt.MouseButton.NoButton)
        for name, box in (("Range", self.range_box), ("Overlay Videos", self.render_box), ("Feet on Floor", self.floor_box),
                          ("Lying on Floor", self.level_box), ("Clean Up (Lissom)", self.refine_box), ("Write FBX / BVH", self.export_box)):
            box.toggled.connect(lambda _=False, n=name: self.history.touch(n))
        for name, combo in (("Lens Focal Length", self.lens_combo), ("Smoothing Preset", self.smooth_combo)):
            combo.currentIndexChanged.connect(lambda _=0, n=name: self.history.touch(n))
        for name, spin in (("People to Track", self.people_spin), ("Focal Length", self.focal_spin), ("Range Start", self.range_spins["start"]),
                           ("Range End", self.range_spins["end"]), *((f"Smoothing: {key}", spin) for key, spin in self.smooth_spins.items())):
            spin.valueChanged.connect(lambda _=0, n=name: self.history.touch(n, number=True))

    def _settings_now(self) -> dict:
        return dict(people=self.people_spin.value(), lens=self.lens_combo.currentIndex(), focal=self.focal_spin.value(),
                    render=self.render_box.isChecked(), floor=self.floor_box.isChecked(), level=self.level_box.isChecked(),
                    refine=self.refine_box.isChecked(), export=self.export_box.isChecked(),
                    preset=self.smooth_combo.currentIndex(), smoothing=dict(self.custom_smoothing),
                    range=(self.range_box.isChecked(), self.range_spins["start"].value(), self.range_spins["end"].value()))

    def _settings_back(self, state: dict) -> None:
        self.people_spin.setValue(state["people"])
        self.lens_combo.setCurrentIndex(state["lens"])
        self.focal_spin.setValue(state["focal"])
        for box, key in ((self.render_box, "render"), (self.floor_box, "floor"), (self.level_box, "level"),
                         (self.refine_box, "refine"), (self.export_box, "export")):
            box.setChecked(state[key])
        self.custom_smoothing = dict(state["smoothing"])
        self.smooth_combo.setCurrentIndex(state["preset"])
        self.smoothing_preset_changed()
        on, start, end = state["range"]
        self.range_box.setChecked(on)
        self.range_spins["start"].setValue(start)
        self.range_spins["end"].setValue(end)

    def undo(self) -> None:
        self._history_step(self.history.undo, "Undo")

    def redo(self) -> None:
        self._history_step(self.history.redo, "Redo")

    def _history_step(self, step, word: str) -> None:
        what = step()
        self.write_log(f"{word}: {what}" if what else f"Nothing to {word.lower()}.")

    # ================================================================== reset
    def show_reset_menu(self) -> None:
        """What can be reset, under the Reset button. The same three choices in every program."""
        menu = self.reset_menu = QMenu(self)
        menu.addAction("Options Only", self.reset_options)
        menu.addAction("Video and Take Only", self.start_over)
        menu.addSeparator()
        menu.addAction("Everything", lambda: self.start_over(options=True))
        menu.popup(self.reset_button.mapToGlobal(self.reset_button.rect().bottomLeft()))

    def reset_options(self) -> None:
        """The options as in a new installation. The part of the video that was picked and the engine paths stay."""
        with self.history.group("Reset Options"):
            self._settings_back({**self._settings_now(), "people": 1, "lens": 0, "focal": 35.0, "render": False, "floor": True, "level": True,
                                 "refine": True, "export": True, "preset": 0, "smoothing": dict(SMOOTH_PRESETS["Default"])})
        self.write_log("The options are back to their defaults. Ctrl+Z brings yours back.")

    def start_over(self, options: bool = False) -> None:
        """Closes the open video or take, as when the program was just started. Takes and videos stay on disk and in the list."""
        if self.video_path or self.take is not None:
            answer = QMessageBox.question(self, "Reset", "Close the open video or take" + (" and put the options back to their defaults" if options else "")
                                          + "?\n\nTakes and videos are not deleted; they stay in the Takes list.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.clear_view()
        self.take_list.setCurrentRow(-1)
        self.range_box.setChecked(False)
        self.reset_range(0.0)
        self.write_log("The window is empty again. Drop a video on it, or press Open Video.")
        if options:
            self.reset_options()

    @staticmethod
    def _number(low: float, high: float, step: float, value: float, decimals: int = 2) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setFixedWidth(84)
        return spin

    # ================================================================== log
    def write_log(self, text: str, colour: str | None = None) -> None:
        for line in text.splitlines() or [""]:
            style = QTextCharFormat()
            low = line.strip().lower()
            tint = colour
            if tint is None:
                if low.startswith("error") or "traceback" in low or "failed" in low or "exception" in low:
                    tint = "#ff6b6b"
                elif low.startswith("warning") or "warn" in low[:12]:
                    tint = "#f0a030"
                elif low.startswith("[stage]") or low.startswith("[run]"):
                    tint = "#7fb8ff"
            if tint:
                style.setForeground(QColor(tint))
            if low:
                self.log_panel.add(line, style)

    # ================================================================== engine
    def check_engine(self) -> bool:
        eng, py = self.engine_edit.text().strip(), self.python_edit.text().strip()
        problems = []
        if not engine.is_engine(eng):
            if eng and (Path(eng) / engine.RUN_ALL).is_file():
                problems.append("The engine is not set up yet: run \"Setup Engine.bat\" in the program folder (once, about 15 GB).")
            else:
                problems.append("Engine folder not found (needs pipeline\\run_all.py and GVHMR\\).")
        if not engine.python_ok(py):
            problems.append("Python of the mocap environment not found: run \"Setup Engine.bat\" in the program folder.")
        missing = engine.missing_models(eng) if not problems else []
        if missing:
            yours = [what for _, what, src in missing if src.startswith("you")]
            problems.append("Missing model files: " + ", ".join(what for _, what, _ in missing) + ". "
                            + ("Download the SMPL-X and MANO models (free sign-up, see README), put the zip files in the "
                               "\"models\" folder and run \"Setup Engine.bat\" again." if yours else "Run \"Setup Engine.bat\" again."))
        if problems:
            self.engine_status.setText(" ".join(problems))
            self.engine_status.setStyleSheet("color: #f0a030;")
        else:
            self.engine_status.setText("Engine ready.")
            self.engine_status.setStyleSheet("color: #5ec26a;")
            self.settings.setValue("engine", eng)
            self.settings.setValue("python", py)
            self.refresh_takes()
        self.update_buttons()
        return not problems

    def check_lissom(self) -> bool:
        folder = self.lissom_edit.text().strip()
        ok = engine.is_lissom(folder)
        if ok:
            self.settings.setValue("lissom", folder)
            self.lissom_status.setText("Lissom Motion Refine found: Clean Up is available.")
            self.lissom_status.setStyleSheet("color: #5ec26a;")
        else:
            self.lissom_status.setText("Lissom Motion Refine not found: Clean Up is off. Pick its folder above "
                                       "(the one with core\\pipeline.py).")
            self.lissom_status.setStyleSheet("color: #f0a030;")
        self.refine_box.setEnabled(ok)
        return ok

    def browse_lissom(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Lissom Motion Refine folder", self.lissom_edit.text())
        if folder:
            self.lissom_edit.setText(folder)
            self.check_lissom()

    def browse_engine(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Vivo_VideoMocap engine folder", self.engine_edit.text())
        if folder:
            self.engine_edit.setText(folder)
            self.check_engine()

    def browse_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "python.exe of the mocap environment", self.python_edit.text(), "python.exe (python.exe)")
        if path:
            self.python_edit.setText(path)
            self.check_engine()

    def lens_changed(self) -> None:
        custom = self.lens_combo.currentData() == -1
        self.focal_row.setVisible(custom)
        if custom:
            self.focal_spin.setFocus()

    def focal_mm(self) -> int:
        mm = self.lens_combo.currentData()
        return int(self.focal_spin.value()) if mm == -1 else int(mm)

    def smoothing_preset_changed(self) -> None:
        key = self.smooth_combo.currentData()
        custom = key == "Custom"
        values = self.custom_smoothing if custom else SMOOTH_PRESETS[key]
        for k, spin in self.smooth_spins.items():
            spin.blockSignals(True)
            spin.setValue(values[k])
            spin.blockSignals(False)
            spin.setEnabled(custom)
        self.smooth_note.setText(next(tip for _, k, tip in SMOOTH_CHOICES if k == key) + ("" if custom else "  (Custom to edit the values.)"))

    def smoothing_edited(self) -> None:
        if self.smooth_combo.currentData() == "Custom":
            self.custom_smoothing = {k: spin.value() for k, spin in self.smooth_spins.items()}

    def options(self) -> dict:
        opts = {key: spin.value() for key, spin in self.smooth_spins.items()}
        opts["f_mm"] = self.focal_mm()
        opts["people"] = self.people_spin.value()
        opts["render"] = self.render_box.isChecked()
        opts["export"] = self.export_box.isChecked()
        opts["floor"] = "contact" if self.floor_box.isChecked() else "once"
        opts["level"] = "auto" if self.level_box.isChecked() else "off"
        lissom = self.lissom_edit.text().strip()
        opts["refine"] = self.refine_box.isChecked() and engine.is_lissom(lissom)
        opts["lissom_dir"] = lissom
        return opts

    def save_options(self) -> None:
        for key, spin in self.smooth_spins.items():
            self.settings.setValue(key, spin.value())
        for key, value in self.custom_smoothing.items():
            self.settings.setValue(f"custom_{key}", value)
        self.settings.setValue("smooth_preset", self.smooth_combo.currentData())
        self.settings.setValue("f_mm", self.focal_mm())
        self.settings.setValue("people", self.people_spin.value())
        self.settings.setValue("render", "true" if self.render_box.isChecked() else "false")
        self.settings.setValue("auto_export", "true" if self.export_box.isChecked() else "false")
        self.settings.setValue("feet_on_floor", "true" if self.floor_box.isChecked() else "false")
        self.settings.setValue("lying_on_floor", "true" if self.level_box.isChecked() else "false")
        self.settings.setValue("refine", "true" if self.refine_box.isChecked() else "false")
        self.settings.setValue("opacity", self.opacity_slider.value())

    # ================================================================== video / takes
    def browse_video(self) -> None:
        start = self.settings.value("last_video_folder", "")
        path, _ = QFileDialog.getOpenFileName(self, "Open Video", start, VIDEO_FILTER)
        if path:
            self.set_video(path)

    def set_video(self, path: str) -> None:
        """Open a video in the background with a loading bar; the window stays responsive."""
        path = str(Path(path).resolve())
        self.settings.setValue("last_video_folder", str(Path(path).parent))
        self.open_ticket = getattr(self, "open_ticket", 0) + 1
        self.opening_path = path
        self.opening_started = time.perf_counter()
        name = Path(path).name
        self.loading_label.setText(f"Opening video…   {name}")
        self.loading_note.setText("Network drives can take a while.")
        self.loading_panel.setVisible(True)
        self.video_hint.setVisible(False)
        self.write_log(f"Opening {path}")
        if self.process is None:
            self.progress_panel.say(f"Opening video…  {name}")
        if not hasattr(self, "loading_timer"):
            self.loading_timer = QTimer(self)
            self.loading_timer.timeout.connect(self.loading_tick)
        self.loading_timer.start(250)
        opener = VideoOpener(self.open_ticket, path, self)
        opener.opened.connect(self.video_opened)
        opener.finished.connect(opener.deleteLater)
        opener.start()
        self.update_buttons()

    def loading_tick(self) -> None:
        seconds = time.perf_counter() - self.opening_started
        if seconds > 2:
            self.loading_note.setText(f"{seconds:.0f} s   ·   network drives can take a while.")

    def video_opened(self, ticket: int, reader, error: str) -> None:
        if ticket != self.open_ticket:  # another video was opened meanwhile
            if reader is not None:
                reader.close()
            return
        self.loading_timer.stop()
        self.loading_panel.setVisible(False)
        self.opening_path = None
        seconds = time.perf_counter() - self.opening_started
        if self.process is None:
            self.progress_panel.say("Ready", "ready")
        if reader is None:
            self.write_log(f"ERROR could not open the video: {error}")
            self.video_hint.setVisible(self.video_view.reader is None)
            self.update_buttons()
            return
        path = reader.path
        self.video_path = path
        self.video_edit.setText(path)
        self.video_view.set_take(None)
        self.video_view.set_reader(reader)
        self.video_info.setText(f"{reader.width} × {reader.height},  {reader.fps:.2f} fps,  {reader.count} frames ({reader.count / max(reader.fps, 1):.1f} s)")
        if reader.fps > 40:
            self.video_info.setText(self.video_info.text() + "\nHigh frame rate: the body model is trained on 30 fps; results are fine but slower to compute.")
        self.write_log(f"Video: {path}" + (f"  (opened in {seconds:.0f} s)" if seconds >= 1 else ""))
        # a take with this name already extracted? show it
        eng = self.engine_edit.text().strip()
        existing = engine.outputs_dir(eng) / self.take_name_of(path, reader.count) if eng else None
        if existing is not None and existing.name != Path(path).stem:
            self.write_log(f"Another video named '{Path(path).stem}' was extracted before. This one is a different video: its take is '{existing.name}'.", "#f0a030")
        done = bool(existing and (existing / SCENE_FILE).exists())
        if done:
            self.write_log(f"This video was extracted before: showing take '{existing.name}'. Extract Motion again only redoes missing steps.")
            self.load_take(str(existing))
            self.video_path = path
            self.video_edit.setText(path)
        else:
            self.take = None
            self.viewport.set_take(None)
            self.status.setText("Not extracted yet. Press Extract Motion.")
            self.setup_timeline(reader.count, reader.fps)
        self.reset_range(reader.count / max(reader.fps, 1e-6))
        self.remember_source(path)
        self.refresh_takes(select=str(existing) if done else VIDEO_ITEM + path)
        self.update_buttons()

    # Videos the user opened are kept in the Takes list until they are extracted, so looking at another take never
    # loses them; and each take remembers its original video, so it can be extracted again from the list.
    def pending_videos(self) -> list[str]:
        value = self.settings.value("pending_videos", [])
        return [value] if isinstance(value, str) else list(value or [])

    def take_name_of(self, path: str, frames: int | None = None) -> str:
        """The take a video belongs to. Usually the name of its file; another video of the same name gets its own take."""
        known = self.__dict__.setdefault("video_frames", {})
        if frames:
            known[path] = frames
        try:
            return engine.take_name(self.engine_edit.text().strip(), path, known.get(path))
        except Exception:  # noqa: BLE001  (an older engine, or the file is not reachable right now)
            return Path(path).stem

    def remember_source(self, path: str) -> None:
        pending = [p for p in self.pending_videos() if p != path]
        self.settings.setValue("pending_videos", [path] + pending[:7])
        self.settings.setValue(f"source/{self.take_name_of(path)}", path)

    def take_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if data.startswith(VIDEO_ITEM):
            path = data[len(VIDEO_ITEM):]
            if self.video_path == path and self.take is None:
                return
            if not Path(path).exists():
                self.write_log(f"ERROR video not found (moved, or the drive is not connected): {path}")
                return
            self.set_video(path)
        else:
            self.load_take(data)

    # ------------------------------------------------------------------ range (part of the video)
    def range_available(self) -> bool:
        reader = self.video_view.reader
        return self.take is None and reader is not None and self.video_path is not None and reader.path == self.video_path

    def reset_range(self, duration: float) -> None:
        for spin in self.range_spins.values():
            spin.blockSignals(True)
            spin.setRange(0.0, max(duration, 0.0))
        self.range_spins["start"].setValue(0.0)
        self.range_spins["end"].setValue(duration)
        for spin in self.range_spins.values():
            spin.blockSignals(False)
        self.range_changed()
        self.history.rebase("range")  # a part picked in another video means nothing to this one

    def range_to_playhead(self, key: str) -> None:
        if not self.range_available():
            return
        self.range_spins[key].setValue(self.frame / max(self.fps, 1e-6))

    def range_selection(self) -> tuple[float, float] | None:
        """(start, end) seconds when only part of the video is to be captured, else None."""
        if not (self.range_box.isChecked() and self.range_available()):
            return None
        start, end = self.range_spins["start"].value(), self.range_spins["end"].value()
        duration = self.range_spins["end"].maximum()
        if start <= 0.001 and end >= duration - 0.001:
            return None  # the whole video
        return start, end

    def range_changed(self) -> None:
        on = self.range_box.isChecked()
        available = self.range_available()
        self.range_box.setEnabled(available)
        for row in self.range_rows:
            row.setVisible(on)
            row.setEnabled(available)
        if not on:
            self.range_note.setText("")
        elif not available:
            self.range_note.setText("Open a video (not a finished take) to pick a part of it.")
        else:
            start, end = self.range_spins["start"].value(), self.range_spins["end"].value()
            if end - start < 0.2:
                self.range_note.setText("End must be after Start.")
                self.range_note.setStyleSheet("color: #f0a030;")
            else:
                frames = int(round((end - start) * self.fps))
                full = self.range_spins["end"].maximum()
                self.range_note.setText(f"{clock(start)} → {clock(end)}   ({end - start:.1f} s, about {frames} frames; "
                                        f"{100 * (end - start) / max(full, 1e-6):.0f}% of the video)")
                self.range_note.setStyleSheet("")
        if hasattr(self, "extract_button"):
            self.update_buttons()

    def take_menu(self, point) -> None:
        item = self.take_list.itemAt(point)
        if item is None:
            return
        self.take_list.setCurrentItem(item)
        data = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        if data.startswith(VIDEO_ITEM):
            menu.addAction("Show Video", lambda: self.take_clicked(item))
            menu.addAction("Remove from List", self.delete_selected)
        else:
            menu.addAction("View Take", lambda: self.take_clicked(item))
            menu.addAction("Open Take Folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(data)))
            menu.addSeparator()
            menu.addAction("Delete Take…", self.delete_selected)
        menu.exec(self.take_list.viewport().mapToGlobal(point))

    def busy_with(self, stem: str) -> bool:
        running = getattr(self, "expected_take", None)
        return self.process is not None and running is not None and Path(running).name == stem

    def delete_selected(self) -> None:
        item = self.take_list.currentItem()
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if data.startswith(VIDEO_ITEM):
            path = data[len(VIDEO_ITEM):]
            if self.busy_with(self.take_name_of(path)):
                self.write_log("This video is being extracted. Press Stop first.", "#f0a030")
                return
            # only the list entry goes; the video file itself is not touched
            self.settings.setValue("pending_videos", [p for p in self.pending_videos() if p != path])
            if self.video_path == path and self.take is None:
                self.clear_view()
            self.refresh_takes()
            return
        folder = Path(data)
        if self.busy_with(folder.name):
            self.write_log("This take is being extracted. Press Stop first.", "#f0a030")
            return
        answer = QMessageBox.question(
            self, "Delete Take",
            f"Delete take '{folder.name}'?\n\nIts folder (3D motion, FBX / BVH, overlay videos) goes to the Recycle Bin.\n"
            f"The original video is not touched.\n\n{folder}")
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.take is not None and self.take.folder == folder:
            self.clear_view()  # let go of the take's video file first
        error = send_to_recycle_bin(folder)
        if error:
            self.write_log(f"ERROR could not delete {folder}: {error}")
            return
        self.write_log(f"Deleted take '{folder.name}' (moved to the Recycle Bin).", "#5ec26a")
        source = self.settings.value(f"source/{folder.name}", "")
        if source and Path(source).exists():  # its video can be extracted again from the list
            self.remember_source(source)
        self.refresh_takes()

    def clear_view(self) -> None:
        self.take = None
        self.video_path = None
        self.playing = False
        self.update_play_icons()
        self.video_view.set_take(None)
        self.video_view.set_video(None)
        self.viewport.set_take(None)
        self.video_edit.clear()
        self.video_info.setText("")
        self.take_label.setText("")
        self.status.setText("No take loaded. Extract a video or pick a take on the left.")
        self.video_hint.setVisible(True)
        self.setup_timeline(1, 30.0)
        self.update_buttons()
        self.range_changed()

    def refresh_takes(self, select: str | None = None) -> None:
        eng = self.engine_edit.text().strip() if hasattr(self, "engine_edit") else ""
        self.take_list.clear()
        if not eng:
            return
        outputs = engine.outputs_dir(eng)
        running = Path(self.expected_take).name if self.process is not None and getattr(self, "expected_take", None) else None
        for path in self.pending_videos():
            stem = self.take_name_of(path)
            if (outputs / stem / SCENE_FILE).exists() and stem != running:
                continue
            state = "extracting…" if stem == running else "not extracted yet"
            item = QListWidgetItem(f"{stem}   ·  {state}")
            item.setData(Qt.ItemDataRole.UserRole, VIDEO_ITEM + path)
            item.setToolTip(f"{path}\nOpened video, not extracted yet. Click to show it again, then press Extract Motion.")
            item.setForeground(QColor("#f0a030"))
            self.take_list.addItem(item)
            if select == VIDEO_ITEM + path:
                self.take_list.setCurrentItem(item)
        for folder in find_takes(outputs):
            try:
                with np.load(folder / SCENE_FILE) as data:
                    text = f"{folder.name}   ·  {int(data['num_frames'])} f  ·  {float(data['fps']):.1f} fps"
                people = len(json.loads((folder / PEOPLE_FILE).read_text())["people"]) if (folder / PEOPLE_FILE).exists() else 1
                if people > 1:
                    text += f"  ·  {people} people"
            except Exception:
                text = folder.name
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, str(folder))
            item.setToolTip(str(folder))
            self.take_list.addItem(item)
            if select and Path(select) == folder:
                self.take_list.setCurrentItem(item)
        self.filter_takes()

    def filter_takes(self) -> None:
        text = self.search_edit.text().strip().lower()
        for i in range(self.take_list.count()):
            item = self.take_list.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    def load_take(self, folder: str) -> None:
        try:
            take = Take(folder)
        except Exception as error:  # noqa: BLE001
            self.write_log(f"ERROR could not load take {folder}: {error}")
            return
        self.take = take
        self.video_view.set_take(take)
        self.viewport.set_take(take)
        self.setup_timeline(take.num_frames, take.fps)
        self.video_hint.setVisible(False)
        if not self.video_path or self.take_name_of(self.video_path) != take.name:
            source = self.settings.value(f"source/{take.name}", "")
            self.video_path = source if source and Path(source).exists() else None
            self.video_edit.setText(self.video_path or str(take.video_path))
        exports = [p.name for p in self.export_files(take) if p.exists()]
        people = len(take.people)
        self.status.setText(f"Take '{take.name}': {take.num_frames} frames at {take.fps:.2f} fps, {take.num_frames / take.fps:.1f} s"
                            + (f", {people} people" if people > 1 else "") + "."
                            + (f"   Exported: {', '.join(exports)}" if exports else ""))
        self.take_label.setText(f"Take: {take.name}")
        for i in range(self.take_list.count()):
            data = self.take_list.item(i).data(Qt.ItemDataRole.UserRole)
            if not data.startswith(VIDEO_ITEM) and Path(data) == take.folder:
                self.take_list.setCurrentRow(i)
        self.playing = True
        self.direction = 1
        self.update_play_icons()
        self.update_buttons()
        self.range_changed()

    def setup_timeline(self, frames: int, fps: float) -> None:
        self.num_frames = max(frames, 1)
        self.fps = fps or 30.0
        self.slider.setRange(0, self.num_frames - 1)
        self.play_time = 0.0
        self.show_frame(0)

    # ================================================================== playback
    def show_frame(self, frame: int) -> None:
        frame = int(np.clip(frame, 0, getattr(self, "num_frames", 1) - 1))
        self.frame = frame
        self.video_view.set_frame(frame)
        self.viewport.set_frame(frame)
        if self.slider.value() != frame:
            self.slider.blockSignals(True)
            self.slider.setValue(frame)
            self.slider.blockSignals(False)
        fps = getattr(self, "fps", 30.0)
        total = getattr(self, "num_frames", 1)
        empty = self.take is None and self.video_view.reader is None
        self.frame_label.setText(f"{0 if empty else frame + 1} / {0 if empty else total}    {frame / fps:5.2f} s")
        self.gizmo.update()

    def tick(self) -> None:
        now = time.perf_counter()
        elapsed, self._last_tick = now - self._last_tick, now
        if not self.playing or self.video_view.reader is None:
            return
        self.play_time += min(elapsed, 0.1) * self.speed * self.direction
        frame = int(np.floor(self.play_time * self.fps + 1e-6))
        if frame >= self.num_frames or frame < 0:
            if self.loop_box.isChecked():
                frame = 0 if frame >= self.num_frames else self.num_frames - 1
                self.play_time = frame / self.fps
            else:
                frame = self.num_frames - 1 if frame >= self.num_frames else 0
                self.show_frame(frame)
                self.toggle_play(self.direction)
                return
        if frame != self.frame:
            self.video_view.backward = self.direction < 0
            self.show_frame(frame)

    def toggle_play(self, direction: int = 1) -> None:
        """Play in a direction (1 forward, -1 backwards); the button of the direction that is playing pauses."""
        if self.video_view.reader is None:
            return
        if self.playing and direction == self.direction:
            self.playing = False
        else:
            self.playing = True
            self.direction = direction
            if direction > 0 and self.frame >= self.num_frames - 1:
                self.play_time = 0.0
            elif direction < 0 and self.frame <= 0:
                self.play_time = (self.num_frames - 1) / self.fps
            else:
                self.play_time = self.frame / self.fps
        self.update_play_icons()

    def update_play_icons(self) -> None:
        forward = self.playing and self.direction > 0
        backward = self.playing and self.direction < 0
        self.play_button.setIcon(transport_icon("pause" if forward else "play"))
        self.reverse_button.setIcon(transport_icon("pause" if backward else "reverse"))

    def seek(self, frame: int) -> None:
        if self.video_view.reader is None:
            return
        frame = int(np.clip(frame, 0, self.num_frames - 1))
        self.play_time = frame / self.fps
        self.video_view.backward = self.playing and self.direction < 0
        self.show_frame(frame)

    def step(self, delta: int) -> None:
        if self.playing:
            self.toggle_play(self.direction)
        self.seek(self.frame + delta)

    def save_views(self) -> None:
        """Remember which view each pane of each layout shows."""
        for key in VIEW_LAYOUTS:
            self.settings.setValue(f"view_kinds/{key}", self.viewport.view_kinds(key))

    def camera_changed(self) -> None:
        # the axis gizmo belongs to the orbit camera: shown when that is the only view
        self.gizmo.setVisible(self.viewport.shows_perspective_only())
        self.gizmo.update()

    def view_changed(self) -> None:
        v = self.video_view
        v.show_video = self.video_toggle.isChecked()
        v.show_mesh = self.overlay_mesh.isChecked()
        v.show_bones = self.overlay_bones.isChecked()
        v.show_hand_points = self.overlay_points.isChecked()
        v.mesh_opacity = self.opacity_slider.value() / 100.0
        p = self.viewport
        p.show_mesh = self.view_mesh.isChecked()
        p.show_bones = self.view_bones.isChecked()
        p.show_grid = self.view_grid.isChecked()
        p.show_trail = self.view_trail.isChecked()
        p.show_camera = self.view_camera.isChecked()
        p.set_follow(self.view_follow.isChecked())
        layout = self.view_layout.currentData()
        if p.layout != layout:
            p.set_layout(layout)
        self.settings.setValue("view_follow", "true" if self.view_follow.isChecked() else "false")
        self.settings.setValue("view_layout", layout)
        v.update()
        p.update()

    # ================================================================== running the engine
    def update_buttons(self) -> None:
        running = self.process is not None
        ready = engine.is_engine(self.engine_edit.text().strip()) and engine.python_ok(self.python_edit.text().strip())
        opening = bool(getattr(self, "opening_path", None))
        bad_range = self.range_box.isChecked() and self.range_available() and self.range_spins["end"].value() - self.range_spins["start"].value() < 0.2
        self.extract_button.setEnabled(ready and not running and not opening and bool(self.video_path) and not bad_range)
        if hasattr(self, "range_rows"):
            available = self.range_available()
            self.range_box.setEnabled(available)
            for row in self.range_rows:
                row.setEnabled(available)
        self.resmooth_button.setEnabled(ready and not running and self.take is not None)
        self.export_button.setEnabled(ready and not running and self.take is not None)
        self.confirm_button.setEnabled(ready and not running and self.take is not None)
        self.stop_button.setEnabled(running)
        self.open_button.setEnabled(not running)
        self.reset_button.setEnabled(not running and not opening)
        self.folder_button.setEnabled(self.take is not None or bool(self.video_path))
        self.delete_take_button.setEnabled(self.take_list.currentItem() is not None)

    def start_process(self, kind: str, args: list[str]) -> None:
        python = self.python_edit.text().strip()
        self.process = QProcess(self)
        env = QProcessEnvironment()
        for key, value in engine.process_env(python).items():
            env.insert(key, value)
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(self.engine_edit.text().strip())
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(lambda error: self.write_log(f"ERROR process: {error}"))
        self.process_kind = kind
        self.process_buffer = ""
        self.stage_index = 0
        self.process_started = time.perf_counter()
        self.progress_base = ""
        self.job = None
        if kind == "extract":
            off = {"render": "--no_render" in args, "export": "--no_export" in args,
                   "refine": "--refine" in args and args[args.index("--refine") + 1] == "off"}
            plan = [st for st in engine.STAGES if not off.get(st, False)]
            requested = int(args[args.index("--people") + 1]) if "--people" in args else 1
            self.job = {"plan": plan, "requested": requested, "frames": None, "people": None, "stage": None, "state": None,
                        "start": None, "bar": None, "done": set()}
        if not hasattr(self, "eta_timer"):
            self.eta_timer = QTimer(self)
            self.eta_timer.timeout.connect(self.update_time_left)
        self.eta_timer.start(1000)
        self.write_log(f"\n> {Path(python).name} " + " ".join(f'"{a}"' if " " in a else a for a in args), "#808080")
        self.process.start(python, args)
        self.progress.setValue(0)
        self.update_buttons()

    def extract(self, force: str | None = None) -> None:
        if not self.video_path or not self.check_engine():
            return
        self.save_options()
        self.progress_panel.say("Starting…")
        self.expected_take = engine.outputs_dir(self.engine_edit.text().strip()) / self.take_name_of(self.video_path)
        args = engine.extract_args(self.engine_edit.text().strip(), self.video_path, self.options(), force if isinstance(force, str) else None)
        part = self.range_selection()
        if part:
            args += ["--start", f"{part[0]:.3f}", "--end", f"{part[1]:.3f}"]
            self.write_log(f"Capturing only {clock(part[0])} → {clock(part[1])} of the video.")
        self.start_process("extract", args)
        self.remember_source(self.video_path)
        self.refresh_takes(select=VIDEO_ITEM + self.video_path)

    def resmooth(self) -> None:
        if self.take is None:
            return
        self.save_options()
        self.progress_panel.say("Re-applying smoothing…")
        args = engine.extract_args(self.engine_edit.text().strip(), str(self.take.video_path), self.options(), "merge")
        args += ["--take_name", self.take.name, "--fps", f"{self.take.fps:.6f}"]
        if "--people" not in args:
            args += ["--people", str(len(self.take.people))]
        else:  # re-smoothing keeps the people the take has
            args[args.index("--people") + 1] = str(len(self.take.people))
        self.expected_take = self.take.folder
        self.start_process("extract", args)

    def stop_process(self) -> None:
        if self.process is None:
            return
        pid = self.process.processId()
        if pid and sys.platform == "win32":
            # run_all starts child processes; end the whole tree
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.process.kill()
        self.write_log("Stopped.", "#f0a030")

    def read_output(self) -> None:
        if self.process is None:
            return
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        self.process_buffer += chunk
        parts = self.process_buffer.replace("\r\n", "\n").split("\n")
        self.process_buffer = parts.pop()
        for line in parts:
            pieces = [p for p in line.split("\r") if p.strip()]
            if not pieces:
                continue
            final = pieces[-1]
            self.parse_progress(final)
            if engine.PERCENT_RE.search(final) and "100%" not in final:
                continue  # in-between progress bar states are shown in the gauge, not the log
            self.write_log(final)
        # a tqdm bar that is still running ends with \r and no newline
        pending = [p for p in self.process_buffer.split("\r") if p.strip()]
        if pending:
            self.parse_progress(pending[-1])
            self.process_buffer = pending[-1] if not self.process_buffer.endswith("\r") else ""

    def parse_progress(self, line: str) -> None:
        text = line.strip()
        now = time.perf_counter()
        job = getattr(self, "job", None)
        if job is not None:
            for regex, key in ((engine.RUN_FRAMES_RE, "frames"), (engine.RUN_PEOPLE_RE, "people")):
                found = regex.match(text)
                if found:
                    job[key] = int(found.group(1))
            found = engine.RUN_TAKE_RE.match(text)
            if found and self.process_kind == "extract":
                self.expected_take = engine.outputs_dir(self.engine_edit.text().strip()) / found.group(1).strip()
        match = engine.STAGE_RE.match(text)
        if match:
            stage, index, count, state = match.groups()
            if job is not None:
                self.learn_stage_time(now)
                job.update(stage=stage, state=state, start=now, bar=None)
                job["done"].add(stage)
            self.stage_index, self.stage_count = int(index), int(count)
            self.stage_name = stage
            self.person_text = ""
            label = engine.STAGE_LABELS.get(stage, stage)
            self.set_progress_text(f"Step {index}/{count}: {label}" + ("  (already done)" if state == "skip" else ""))
            if job is None:  # extraction: the bar follows the time estimate (update_time_left)
                self.progress.setValue(int(1000 * (int(index) - 1) / int(count)))
            return
        person = engine.PERSON_RE.match(text)
        if person and self.stage_index:
            self.person_text = f"  · person {person.group(1)}/{person.group(2)}"
            label = engine.STAGE_LABELS.get(getattr(self, "stage_name", ""), "")
            self.set_progress_text(f"Step {self.stage_index}/{self.stage_count}: {label}{self.person_text}")
            return
        percent = engine.PERCENT_RE.search(line)
        if percent and self.stage_index:
            within = int(percent.group(1)) / 100.0
            if job is None:
                self.progress.setValue(int(1000 * (self.stage_index - 1 + within) / self.stage_count))
            what = line.split(":")[0].strip()[:40] if ":" in line else ""
            label = engine.STAGE_LABELS.get(getattr(self, "stage_name", ""), "")
            self.set_progress_text(f"Step {self.stage_index}/{self.stage_count}: {label}{getattr(self, 'person_text', '')}   {what} {percent.group(1)}%")
            left = engine.REMAINING_RE.search(line)
            if left and job is not None:
                parts = [int(v) for v in left.group(1).split(":")]
                seconds = parts[-1] + 60 * parts[-2] + (3600 * parts[0] if len(parts) == 3 else 0)
                job["bar"] = (seconds, now)

    # ------------------------------------------------------------------ time left
    def stage_cost(self, stage: str) -> tuple[float, float]:
        a, b = engine.STAGE_COST.get(stage, (0.0, 5.0))
        learned = self.settings.value(f"timing/{stage}", None)
        try:
            a = float(learned) if learned is not None else a
        except (TypeError, ValueError):
            pass
        return a, b

    def stage_estimate(self, stage: str) -> float:
        job = self.job
        a, b = self.stage_cost(stage)
        people = job.get("people") or job["requested"]
        return a * (job.get("frames") or 0) * people + b * people

    def learn_stage_time(self, now: float) -> None:
        """When a step that really ran ends, remember how long it took per frame on this PC."""
        job = self.job
        if job.get("stage") is None or job.get("state") != "run" or not job.get("frames"):
            return
        people = job.get("people") or job["requested"]
        stage = job["stage"]
        a_old, b = self.stage_cost(stage)
        work = job["frames"] * people
        if work < 150:
            return  # too short to say much
        a_new = max(now - job["start"] - b * people, 0.0) / work
        known = self.settings.value(f"timing/{stage}", None) is not None
        self.settings.setValue(f"timing/{stage}", 0.5 * (a_old + a_new) if known else a_new)

    def time_left(self) -> float | None:
        job = getattr(self, "job", None)
        if job is None or not job.get("frames") or job.get("stage") is None:
            return None
        now = time.perf_counter()
        left = 0.0
        if job["state"] == "run":
            left = max(self.stage_estimate(job["stage"]) - (now - job["start"]), 0.0)
            if job.get("bar"):
                seconds, when = job["bar"]
                left = max(left, seconds - (now - when))
        later = job["plan"][job["plan"].index(job["stage"]) + 1:] if job["stage"] in job["plan"] else []
        return left + sum(self.stage_estimate(st) for st in later)

    def set_progress_text(self, text: str) -> None:
        self.progress_base = text
        self.update_time_left()

    def update_time_left(self) -> None:
        base = getattr(self, "progress_base", "")
        if self.process is None or getattr(self, "job", None) is None:
            return
        left = self.time_left()
        elapsed = time.perf_counter() - self.process_started
        suffix = f"   ·   {duration_text(elapsed)} so far" if elapsed >= 5 else ""
        if left is not None:
            suffix = f"   ·   about {duration_text(left)} left" if left >= 3 else "   ·   finishing…"
            # the bar shows the share of the expected total time that has passed, so it matches the time left
            # (the steps take very different times: the body step alone is most of a run). It never moves back.
            share = elapsed / max(elapsed + left, 1e-6)
            self.progress.setValue(max(self.progress.value(), min(int(1000 * share), 990)))
        self.progress_panel.say(base + suffix)
        self.progress_panel.label.setToolTip(f"Running for {duration_text(elapsed)}. The time left is an estimate; "
                                       "it gets better after each run on this PC.")

    def process_finished(self, exit_code: int, _status) -> None:
        if self.process_buffer.strip():
            self.write_log(self.process_buffer.strip())
        kind = self.process_kind
        seconds = time.perf_counter() - getattr(self, "process_started", time.perf_counter())
        if getattr(self, "job", None) is not None and exit_code == 0:
            self.learn_stage_time(time.perf_counter())
        self.job = None
        if hasattr(self, "eta_timer"):
            self.eta_timer.stop()
        self.progress_panel.label.setToolTip("")
        self.process.deleteLater()
        self.process = None
        ok = exit_code == 0
        self.progress.setValue(1000 if ok else self.progress.value())
        self.progress_panel.say(("Done" if ok else "Failed / stopped") + f"  ({duration_text(seconds)})", "ok" if ok else "error")
        if kind == "extract":
            if ok:
                folder = Path(self.expected_take)
                self.write_log(f"Finished in {seconds:.0f} s. Take folder: {folder}", "#5ec26a")
                self.refresh_takes(select=str(folder))
                if (folder / SCENE_FILE).exists():
                    keep = self.frame
                    self.load_take(str(folder))
                    self.seek(keep)
            else:
                self.write_log(f"ERROR extraction ended with code {exit_code}. See the lines above.")
        elif kind == "export":
            if ok:
                self.finish_export()
            else:
                self.confirming = False
                self.write_log(f"ERROR export ended with code {exit_code}.")
        self.update_buttons()

    # ================================================================== export / folders
    @staticmethod
    def export_files(take: Take) -> list[Path]:
        files = []
        for actor in take.people:
            base = take.name if actor.index == 0 else f"{take.name}_p{actor.index + 1}"
            files += [actor.folder / f"{base}.fbx", actor.folder / f"{base}.bvh", actor.folder / f"{base}.motion.npz"]
        return files

    def export(self) -> None:
        if self.take is None:
            return
        start = self.settings.value("export_folder", str(self.take.folder))
        folder = QFileDialog.getExistingDirectory(self, "Export FBX / BVH to", start)
        if not folder:
            return
        self.settings.setValue("export_folder", folder)
        self.export_target = folder
        self.progress_panel.say("Exporting…")
        self.start_export()

    def start_export(self) -> None:
        self.export_queue = [(str(a.folder), self.take.name if a.index == 0 else f"{self.take.name}_p{a.index + 1}") for a in self.take.people]
        self.export_next()

    def export_next(self) -> None:
        folder, name = self.export_queue.pop(0)
        self.start_process("export", engine.export_args(self.engine_edit.text().strip(), folder, name))

    def finish_export(self) -> None:
        if getattr(self, "export_queue", None):
            self.export_next()
            return
        if self.confirming:
            self.confirming = False
            self.keep_motions()
            return
        written = []
        for source in self.export_files(self.take):
            if not source.exists():
                continue
            target = Path(self.export_target) / source.name
            if target.resolve() != source.resolve():
                shutil.copy2(source, target)
            written.append(str(target))
        if written:
            self.write_log("Exported:\n  " + "\n  ".join(written), "#5ec26a")
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.export_target))
        else:
            self.write_log("ERROR export finished but no FBX / BVH was written.")

    def confirm(self) -> None:
        """Inside Actorsmith Studio: the take goes into its library. Its FBX is written first if that is missing or old."""
        if self.take is None or self.process is not None:
            return
        fresh = all(fbx.exists() and fbx.stat().st_mtime >= (fbx.parent / SCENE_FILE).stat().st_mtime for fbx in self.take_fbx())
        if fresh:
            self.keep_motions()
        else:
            self.confirming = True
            self.progress_panel.say("Confirming…")
            self.start_export()

    def take_fbx(self) -> list[Path]:
        return [path for path in self.export_files(self.take) if path.suffix == ".fbx"]

    def keep_motions(self) -> None:
        try:
            names = [studio_link.keep("motions", fbx.stem, str(fbx), "Vivo VideoMocap") for fbx in self.take_fbx()]
        except OSError as error:
            self.write_log(f"ERROR the motion could not be confirmed: {error}")
            return
        self.write_log("Confirmed. It is under My Motions on the left: " + ", ".join(names), "#5ec26a")

    def open_take_folder(self) -> None:
        folder = self.take.folder if self.take else (Path(self.video_path).parent if self.video_path else None)
        if folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ================================================================== window
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in VIDEO_EXTS:
                if self.process is None:
                    self.set_video(path)
                return
            if Path(path).is_dir() and (Path(path) / SCENE_FILE).exists():
                self.load_take(path)
                return

    def closeEvent(self, event) -> None:
        if self.process is not None:
            answer = QMessageBox.question(self, "Vivo VideoMocap", "An extraction is still running. Stop it and quit?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.stop_process()
        self.save_options()
        super().closeEvent(event)


def run(paths: list[str] | None = None, screenshot: str | None = None) -> int:
    configure_surface_format()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Vivo VideoMocap")
    theme.apply(app)
    icon = ASSETS / "icon.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    window = MainWindow()
    theme.dark_title_bar(window)
    window.show()
    for path in paths or []:
        p = Path(path)
        if p.is_dir() and (p / SCENE_FILE).exists():
            window.load_take(str(p))
        elif p.suffix.lower() in VIDEO_EXTS:
            window.set_video(str(p))
    if screenshot:
        # for testing: pause in the middle of the take, save the window as an image and quit
        def grab() -> None:
            if window.playing:
                window.toggle_play()
            if window.video_view.reader is not None:
                window.seek(window.num_frames // 2)
            app.processEvents()
            window.grab().save(screenshot)
            app.quit()

        QTimer.singleShot(1500, grab)
    return app.exec()
