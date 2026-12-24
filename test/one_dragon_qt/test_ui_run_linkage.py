"""页面联动：切换回调、统一跳转、跨页面运行状态与日志消费方。"""

from __future__ import annotations

import logging
import os
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication, QLabel

from one_dragon.base.operation.application.application_run_context import (
    ApplicationRunContextStateEventEnum,
)
from one_dragon.base.operation.context_event_bus import ContextEventBus
from one_dragon_qt.common.navigation import navigate
from one_dragon_qt.view.app_run_interface import AppRunInterface
from one_dragon_qt.view.installer_interface import InstallerInterface
from one_dragon_qt.widgets.base_interface import BaseInterface
from one_dragon_qt.widgets.log_display_card import LogReceiver
from one_dragon_qt.widgets.page_stack_wrapper import PageStackWrapper
from zzz_od.gui.view.one_dragon import zzz_one_dragon_interface as od_module
from zzz_od.gui.view.setting import app_setting_interface as setting_module


@pytest.fixture(scope='module')
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


class _Page(BaseInterface):
    def __init__(self, name: str, events: list[str], *_args, **_kwargs) -> None:
        super().__init__(object_name=name, nav_text_cn=name, nav_icon='')
        self.events = events
        self.refreshed = 0
        self.ran: list[str] = []

    def on_interface_shown(self) -> None:
        self.events.append(f'+{self.objectName()}')

    def on_interface_hidden(self) -> None:
        self.events.append(f'-{self.objectName()}')

    def refresh(self) -> None:
        self.refreshed += 1

    def _on_app_card_run(self, app_id: str) -> None:
        self.ran.append(app_id)


@pytest.fixture
def one_dragon(app: QApplication, monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []

    def register(self) -> None:
        self._page_builders = {
            spec.id: lambda name=spec.id: PageStackWrapper(_Page(name, events), self.stacked_widget)
            for spec in self.task_model.tasks()
        }

    monkeypatch.setattr(od_module.ZOneDragonInterface, '_register_page_builders', register)
    monkeypatch.setattr(od_module, 'ZOneDragonRunInterface', _Page)
    ctx = SimpleNamespace(
        ready_for_application=False,
        signal=SimpleNamespace(start_onedragon=False),
        run_context=SimpleNamespace(is_context_stop=True),
    )
    interface = od_module.ZOneDragonInterface(ctx)
    yield interface, events
    interface.deleteLater()


def test_task_pages_only_get_callbacks_while_interface_is_active(one_dragon) -> None:
    interface, events = one_dragon
    interface.show_task('notify')
    assert events == []

    interface.on_interface_shown()
    interface.show_task('notify')
    interface.show_task('ridu_weekly')
    interface.on_interface_hidden()
    assert events == ['+notify', '-notify', '+ridu_weekly', '-ridu_weekly']

    events.clear()
    interface.ctx.signal.start_onedragon = True
    interface.on_interface_shown()
    assert events == ['+one_dragon_run']


def test_navigation_link_opens_lazy_task_page(one_dragon) -> None:
    interface, _ = one_dragon
    window = SimpleNamespace(one_dragon_interface=interface, stackedWidget=None)
    link_ids = [item_id for item_id, _ in interface.search_items()]
    assert 'hollow_zero' in link_ids and 'hollow_zero' not in interface._built_pages
    assert navigate(window, 'page:one_dragon_interface#hollow_zero')
    assert interface._current_task_id == 'hollow_zero'
    assert interface._nav_rows['hollow_zero']._selected


def test_left_switch_refreshes_page_and_run_button_reaches_runner(one_dragon) -> None:
    interface, _ = one_dragon
    interface.show_task('notify')
    interface._on_nav_row_toggled('notify', True)
    assert interface._current_page().refreshed == 1

    interface._on_run_single_app('charge_plan')
    assert interface._current_task_id == 'one_dragon_run'
    assert interface._current_page().ran == ['charge_plan']

    interface.ctx.run_context.is_context_stop = False
    interface._on_run_single_app('charge_plan')
    assert interface._current_page().ran == ['charge_plan']


def test_setting_page_hidden_when_switching_category(app: QApplication, monkeypatch) -> None:
    events: list[str] = []

    def create(self) -> None:
        for name in ('first', 'second'):
            self._add_setting_page(name, _Page(name, events), setting_module.FluentIcon.INFO, name)

    monkeypatch.setattr(setting_module.AppSettingInterface, 'create_sub_interface', create)
    page = setting_module.AppSettingInterface(SimpleNamespace(ready_for_application=False))
    page._select_category('second')
    assert events == []
    page.on_interface_shown()
    page._select_category('first')
    page.on_interface_hidden()
    assert events == ['+second', '-second', '+first', '-first']


class _RunPage(AppRunInterface):
    def __init__(self, ctx) -> None:
        super().__init__(ctx, 'mine', 'run_page', '运行页')


def test_run_page_follows_run_started_elsewhere(app: QApplication) -> None:
    run_context = SimpleNamespace(
        event_bus=ContextEventBus(), run_status_text='空闲',
        is_context_running=False, is_context_pause=False, is_context_stop=True,
    )
    bus = ContextEventBus()
    ctx = SimpleNamespace(
        run_context=run_context, key_start_running='', key_stop_running='',
        listen_event=bus.listen_event, unlisten_all_event=bus.unlisten_all_event,
    )
    page = _RunPage(ctx)
    page.on_interface_shown()
    assert '空闲' in page.state_text.text()

    run_context.is_context_running, run_context.is_context_stop = True, False
    run_context.run_status_text = '运行中'
    run_context.event_bus.dispatch_event(ApplicationRunContextStateEventEnum.START)
    deadline = time.monotonic() + 3
    while '运行中' not in page.state_text.text() and time.monotonic() < deadline:
        app.processEvents()
    assert '运行中' in page.state_text.text()

    # 离开再回来不能清空本次运行已显示的日志
    page.log_card._entries.append(SimpleNamespace(level='info', important=False, time='', text='已有日志'))
    page.on_interface_hidden()
    assert not run_context.event_bus.has_event_listener(ApplicationRunContextStateEventEnum.START)
    page.on_interface_shown()
    assert len(page.log_card._entries) == 1
    page.log_card.stop()


def test_installer_reads_structured_log_entries(app: QApplication) -> None:
    receiver = LogReceiver()
    receiver.update = True
    receiver.emit(logging.LogRecord('t', logging.INFO, '', 0, '正在安装依赖', None, None))
    label = QLabel()
    InstallerInterface.update_log_display(SimpleNamespace(log_receiver=receiver, log_display_label=label))
    assert '正在安装依赖' in label.text()
