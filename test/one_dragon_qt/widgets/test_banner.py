"""首页封面遮罩：白色图标在明暗主题下都要看得清。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor, QImage, QRegion
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import Theme, qconfig, setTheme

from one_dragon_qt.widgets.banner import GradientOverlay


def _contrast_with_white(color: QColor) -> float:
    def linear(value: float) -> float:
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    luminance = (
        0.2126 * linear(color.redF()) + 0.7152 * linear(color.greenF()) + 0.0722 * linear(color.blueF())
    )
    return 1.05 / (luminance + 0.05)


@pytest.mark.parametrize('theme', [Theme.LIGHT, Theme.DARK])
def test_white_icons_stay_readable_on_bright_cover(theme):
    _app = QApplication.instance() or QApplication([])
    previous = qconfig.theme
    try:
        setTheme(theme)
        overlay = GradientOverlay()
        overlay.resize(1068, 760)
        cover = QImage(1068, 760, QImage.Format.Format_RGB32)
        cover.fill(QColor(200, 200, 200))
        overlay.render(cover, QPoint(), QRegion(), QWidget.RenderFlag(0))
    finally:
        setTheme(previous)

    # 右侧图标中心距右边约 32px。WCAG 普通文字要求 4.5
    for y in (380, 650):
        assert _contrast_with_white(cover.pixelColor(1036, y)) >= 4.5
