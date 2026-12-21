"""Draws the program icon and writes vivo_mocap/assets/icon.png and icon.ico.

    python tools/make_icon.py [sheet.png]

The picture: a strip of film (the video) with a blue skeleton stepping out of it, joints lit up like mocap
markers, which is what the program does: motion comes out of the video as a 3D skeleton.
"""
from __future__ import annotations

import os
import struct
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen  # noqa: E402

FILM = "#ff9d2e"
FILM_DARK = "#c96f12"
WINDOW_TOP = "#262b38"
WINDOW_BOTTOM = "#1a1e28"
BONE = "#2f9bff"
OUTLINE = "#11141b"
JOINT = "#ffffff"
REC = "#ff4040"
BACK_TOP = "#2b3040"
BACK_BOTTOM = "#14171e"

# the film frame (on a 256 grid)
FILM_RECT = QRectF(22, 70, 150, 128)
BAND = 22  # height of the perforated bands

# a figure stepping out of the frame to the right, on the 256 grid
HEAD = (178.0, 56.0, 17.0)
JOINTS = {
    "neck": (170, 82), "pelvis": (150, 142),
    "l_elbow": (138, 104), "l_hand": (112, 92),
    "r_elbow": (200, 104), "r_hand": (228, 84),
    "l_knee": (126, 178), "l_foot": (98, 204),
    "r_knee": (184, 168), "r_foot": (210, 208),
}
BONES = [
    ("neck", "pelvis"), ("neck", "l_elbow"), ("l_elbow", "l_hand"), ("neck", "r_elbow"), ("r_elbow", "r_hand"),
    ("pelvis", "l_knee"), ("l_knee", "l_foot"), ("pelvis", "r_knee"), ("r_knee", "r_foot"),
]


def film(painter: QPainter, detail: bool) -> None:
    r = FILM_RECT
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(FILM))
    painter.drawRoundedRect(r, 14, 14)
    window = QRectF(r.left() + 10, r.top() + BAND, r.width() - 20, r.height() - 2 * BAND)
    grad = QLinearGradient(window.topLeft(), window.bottomLeft())
    grad.setColorAt(0.0, QColor(WINDOW_TOP))
    grad.setColorAt(1.0, QColor(WINDOW_BOTTOM))
    painter.setBrush(grad)
    painter.drawRoundedRect(window, 5, 5)
    if detail:
        painter.setBrush(QColor(OUTLINE))
        holes = 5
        step = (r.width() - 28) / (holes - 1)
        for i in range(holes):
            x = r.left() + 14 + i * step - 6
            painter.drawRoundedRect(QRectF(x, r.top() + 6, 12, 10), 2.5, 2.5)
            painter.drawRoundedRect(QRectF(x, r.bottom() - 16, 12, 10), 2.5, 2.5)
        # REC dot in the corner of the picture
        painter.setBrush(QColor(REC))
        painter.drawEllipse(QPointF(window.left() + 16, window.top() + 16), 7.5, 7.5)


def figure(painter: QPainter, detail: bool) -> None:
    path = QPainterPath()
    for a, b in BONES:
        path.moveTo(*JOINTS[a])
        path.lineTo(*JOINTS[b])
    head = QRectF(HEAD[0] - HEAD[2], HEAD[1] - HEAD[2], 2 * HEAD[2], 2 * HEAD[2])
    for colour, width, grow in ((OUTLINE, 27.0, 6.0), (BONE, 14.0, 0.0)):
        painter.setPen(QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colour))
        painter.drawEllipse(head.adjusted(-grow, -grow, grow, grow))
    if detail:
        # mocap markers on the joints
        for name in ("neck", "pelvis", "l_elbow", "r_elbow", "l_knee", "r_knee", "l_hand", "r_hand", "l_foot", "r_foot"):
            x, y = JOINTS[name]
            painter.setBrush(QColor(OUTLINE))
            painter.drawEllipse(QPointF(x, y), 9.5, 9.5)
            painter.setBrush(QColor(JOINT))
            painter.drawEllipse(QPointF(x, y), 6.0, 6.0)


def draw(size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 256.0, size / 256.0)
    back = QLinearGradient(QPointF(0, 0), QPointF(0, 256))
    back.setColorAt(0.0, QColor(BACK_TOP))
    back.setColorAt(1.0, QColor(BACK_BOTTOM))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(back)
    painter.drawRoundedRect(QRectF(4, 4, 248, 248), 58, 58)
    detail = size >= 32
    film(painter, detail)
    figure(painter, detail)
    painter.end()
    return image


def png_bytes(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data)


def dib_bytes(image: QImage) -> bytes:
    """A 32 bit bitmap as an .ico file stores it: bottom row first, height doubled, followed by an empty mask."""
    size = image.width()
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    rows = [bytes(image.constScanLine(row))[: size * 4] for row in range(size - 1, -1, -1)]
    mask_row = b"\x00" * (((size + 31) // 32) * 4)
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    return header + b"".join(rows) + mask_row * size


def main() -> int:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vivo_mocap", "assets")
    os.makedirs(folder, exist_ok=True)
    draw(256).save(os.path.join(folder, "icon.png"))
    sizes = (16, 20, 24, 32, 40, 48, 64, 256)
    entries = [png_bytes(draw(size)) if size == 256 else dib_bytes(draw(size)) for size in sizes]
    offset = 6 + 16 * len(sizes)
    with open(os.path.join(folder, "icon.ico"), "wb") as handle:
        handle.write(struct.pack("<HHH", 0, 1, len(sizes)))
        for size, entry in zip(sizes, entries):
            handle.write(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(entry), offset))
            offset += len(entry)
        for entry in entries:
            handle.write(entry)
    if len(sys.argv) > 1:  # a sheet with every size, to look at
        sheet = QImage(700, 290, QImage.Format.Format_ARGB32)
        sheet.fill(QColor("#8a8f99"))
        painter = QPainter(sheet)
        painter.fillRect(350, 0, 350, 290, QColor("#f2f2f2"))
        for half in (0, 350):
            painter.drawImage(half + 10, 10, draw(256))
            y = 10
            for size in (64, 48, 32, 24, 16):
                painter.drawImage(half + 276, y, draw(size))
                y += size + 8
        painter.end()
        sheet.save(sys.argv[1])
    print("icon written to", folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
