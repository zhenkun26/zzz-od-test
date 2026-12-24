"""总览页：入口能打开真实页面、运行前检查与任务数量。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QStackedWidget

from one_dragon_qt.common.navigation import navigate, parse_link
from zzz_od.gui.view.overview import overview_interface
from zzz_od.gui.view.overview.overview_interface import OverviewInterface


@pytest.fixture
def page(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    apps = [SimpleNamespace(enabled=enabled) for enabled in (True, False, True)]
    ctx = SimpleNamespace(
        ready_for_application=False,
        current_instance_idx=1,
        one_dragon_config=SimpleNamespace(current_active_instance=SimpleNamespace(name='01')),
        app_group_manager=SimpleNamespace(get_one_dragon_group_config=lambda _idx: SimpleNamespace(app_list=apps)),
        signal=SimpleNamespace(start_onedragon=False),
    )
    overview = OverviewInterface(ctx)
    overview.links = []
    monkeypatch.setattr(overview, '_navigate', overview.links.append)
    return overview


def test_feature_rows_open_existing_pages(test_context):
    _app = QApplication.instance() or QApplication([])
    from one_dragon_qt.view.help_interface import HelpInterface
    from zzz_od.gui.view.accounts.app_accounts_interface import AccountsInterface
    from zzz_od.gui.view.game_assistant.game_assistant_interface import (
        GameAssistantInterface,
    )
    from zzz_od.gui.view.one_dragon.zzz_one_dragon_interface import ZOneDragonInterface
    from zzz_od.gui.view.setting.app_setting_interface import AppSettingInterface
    from zzz_od.gui.view.standalone.zzz_standalone_app_interface import (
        ZStandaloneAppInterface,
    )

    stacked = QStackedWidget()
    for page_type in (
        ZOneDragonInterface, GameAssistantInterface, ZStandaloneAppInterface,
        AccountsInterface, AppSettingInterface, HelpInterface,
    ):
        stacked.addWidget(page_type(test_context))
    window = SimpleNamespace(stackedWidget=stacked)

    links = [row[3] for row in overview_interface._FEATURE_ROWS]
    # 插件与资源管理依赖下载队列等窗口服务，这里不构造
    opened = {parse_link(link).page for link in links if navigate(window, link)}
    assert opened == {parse_link(link).page for link in links} - {'plugin_interface', 'resource_manager_interface'}


@pytest.mark.parametrize('go_to_settings', [True, False])
def test_start_checks_requirements_first(page, monkeypatch, go_to_settings):
    monkeypatch.setattr(overview_interface, 'check_pre_flight', lambda _ctx: [('缺少模型', 'resource_page', None)])
    monkeypatch.setattr(
        overview_interface, 'PreFlightCheckDialog',
        lambda messages, _parent: SimpleNamespace(exec=lambda: messages == ['缺少模型'] and go_to_settings),
    )

    page._on_start_one_dragon()

    assert page.ctx.signal.start_onedragon is not go_to_settings
    assert page.links == ['page:resource_page' if go_to_settings else 'page:one_dragon_interface']


def test_app_count_waits_for_context(page):
    page.refresh_snapshot()
    assert page._kpi_values['apps'].text() == '—'

    page.ctx.ready_for_application = True
    page.refresh_snapshot()
    assert page._kpi_values['apps'].text() == '2 / 3'
