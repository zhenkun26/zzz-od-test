"""主窗口外壳：标题栏位置、导航栏高度与全局搜索条目。

真实窗口依赖系统窗口句柄，这里用普通 QWidget 承载被测方法，只验证布局计算。
"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QStackedWidget, QWidget
from qfluentwidgets import FluentIcon, NavigationBar, NavigationItemPosition

from one_dragon_qt.widgets.base_interface import BaseInterface
from one_dragon_qt.widgets.pivot_navi_interface import PivotNavigatorInterface
from one_dragon_qt.windows.main_app_window_base import MainAppWindowBase
from one_dragon_qt.windows.window import PhosWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class _Shell(QWidget):
    def __init__(self, available: QRect) -> None:
        super().__init__()
        self._available = available
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.winId()  # 与真实窗口一致：句柄先于显示创建
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.navigationInterface = NavigationBar(self)
        layout.addWidget(self.navigationInterface)
        layout.addStretch(1)
        self.titleBar = QWidget(self)
        self.titleBar.resize(10, 32)

    def screen(self) -> SimpleNamespace:
        return SimpleNamespace(availableGeometry=lambda: self._available)

    def resizeEvent(self, event) -> None:
        PhosWindow.update_title_bar_geometry(self)


def test_title_bar_leaves_room_for_navigation_on_first_show(app):
    shell = _Shell(QRect(0, 0, 1920, 1040))
    shell.resize(1140, 760)
    shell.show()
    assert shell.titleBar.x() >= shell.navigationInterface.width() > 0

    shell.navigationInterface.setVisible(False)
    PhosWindow.update_title_bar_geometry(shell)
    assert shell.titleBar.x() == 0


@pytest.mark.parametrize('available_height', [1040, 700])
def test_window_fits_screen_and_main_pages_stay_reachable(app, available_height):
    available = QRect(0, 25, 1440, available_height)
    shell = _Shell(available)
    navigation = shell.navigationInterface
    shell.resize(1140, 600)
    shell.move(100, 60)
    shell.show()
    for index in range(5):
        navigation.addItem(f'main{index}', FluentIcon.HOME, '页面', position=NavigationItemPosition.SCROLL)
    for index in range(7):
        navigation.addItem(f'bottom{index}', FluentIcon.HOME, '页面', position=NavigationItemPosition.BOTTOM)

    MainAppWindowBase._fit_height_to_navigation(shell)
    app.processEvents()

    assert available.contains(shell.geometry())
    hidden_height = navigation.scrollArea.verticalScrollBar().maximum()
    assert (hidden_height == 0) == (available_height == 1040)


def test_search_uses_display_name_for_stacked_pages(app):
    class Pages(PivotNavigatorInterface):
        def create_sub_interface(self) -> None:
            self.add_sub_interface(BaseInterface('run_interface', '运行页', FluentIcon.HOME), enable_page_stack=True)
            self.add_sub_interface(BaseInterface('plan_interface', '计划页', FluentIcon.HOME))

    window = SimpleNamespace(stackedWidget=QStackedWidget())
    window.stackedWidget.addWidget(Pages('pages', '父页面', FluentIcon.HOME))

    titles = [entry.title for entry in MainAppWindowBase.collect_search_entries(window)]

    assert titles == ['父页面', '运行页', '计划页']
