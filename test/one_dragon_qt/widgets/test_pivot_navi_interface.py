"""多子页面容器：左侧列表图标跟随主题。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication
from qfluentwidgets import FluentIcon, Theme, qconfig, setTheme

from one_dragon_qt.widgets.base_interface import BaseInterface
from one_dragon_qt.widgets.pivot_navi_interface import PivotNavigatorInterface


class _Pages(PivotNavigatorInterface):
    def create_sub_interface(self) -> None:
        for index in range(2):
            self.add_sub_interface(BaseInterface(f'page{index}', f'页面{index}', FluentIcon.HOME))


@pytest.fixture
def restore_theme():
    app = QApplication.instance() or QApplication([])
    previous = qconfig.theme
    yield app
    setTheme(previous)


def _lightness(page: _Pages) -> float:
    image = page._master_list.item(0).icon().pixmap(16, 16).toImage()
    pixels = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
    solid = [color.lightness() for color in pixels if color.alpha() > 128]
    return sum(solid) / len(solid)


def test_list_icons_follow_theme(restore_theme):
    setTheme(Theme.LIGHT)
    page = _Pages('pages', '父页面', FluentIcon.HOME)
    assert _lightness(page) < 64

    setTheme(Theme.DARK)
    assert _lightness(page) > 192
