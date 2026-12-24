"""总览页：任务行打开对应页面、运行前检查、权限提示与完成进度。"""

import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QStackedWidget

from one_dragon_qt.common.navigation import navigate
from zzz_od.gui.view.overview import overview_interface
from zzz_od.gui.view.overview.overview_interface import OverviewInterface


@pytest.fixture
def page(monkeypatch):
    _app = QApplication.instance() or QApplication([])
    apps = [
        SimpleNamespace(app_id=app_id, enabled=enabled)
        for app_id, enabled in (('email', True), ('random_play', False), ('city_fund', True))
    ]
    done = {'email': 1, 'city_fund': 0}
    ctx = SimpleNamespace(
        ready_for_application=False,
        current_instance_idx=1,
        one_dragon_config=SimpleNamespace(current_active_instance=SimpleNamespace(name='01')),
        app_group_manager=SimpleNamespace(get_one_dragon_group_config=lambda _idx: SimpleNamespace(app_list=apps)),
        signal=SimpleNamespace(start_onedragon=False),
        run_context=SimpleNamespace(
            standalone_apps=[],
            get_config=lambda **_: SimpleNamespace(plan_list=[]),
            get_run_record=lambda app_id, instance_idx: SimpleNamespace(run_status_under_now=done.get(app_id, 0)),
        ),
    )
    overview = OverviewInterface(ctx)
    overview.links = []
    monkeypatch.setattr(overview, '_navigate', overview.links.append)
    return overview


def test_task_rows_open_their_own_task_page(page, test_context):
    from zzz_od.gui.view.one_dragon.zzz_one_dragon_interface import ZOneDragonInterface

    stacked = QStackedWidget()
    one_dragon = ZOneDragonInterface(test_context)
    stacked.addWidget(one_dragon)
    window = SimpleNamespace(stackedWidget=stacked)

    for task_id, (row, *_) in page._plan_rows.items():
        row.click()
        assert navigate(window, page.links[-1])
        assert one_dragon._current_task_id == task_id


@pytest.mark.parametrize(
    ('missing', 'expected'),
    [
        ({'辅助功能', '模拟输入', '屏幕录制', '输入监控'}, ['辅助功能', '屏幕录制', '输入监控']),
        ({'模拟输入'}, ['模拟输入']),
    ],
)
@pytest.mark.skipif(sys.platform != 'darwin', reason='仅 macOS 有这些权限')
def test_checks_list_every_missing_permission(page, monkeypatch, missing, expected):
    from zzz_od.macos import permissions, window

    names = ('辅助功能', '屏幕录制', '模拟输入', '输入监控')
    monkeypatch.setattr(permissions, 'read_permissions', lambda: {name: name not in missing for name in names})
    monkeypatch.setattr(window, 'cloud_client_url', lambda: object())
    assert [item['title'] for item in page._collect_checks()] == [f'{name}权限待授权' for name in expected]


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


def test_daily_progress_counts_finished_apps_after_ready(page):
    page.refresh_snapshot()
    assert page._kpi_values['daily'].text() == '—'

    page.ctx.ready_for_application = True
    page.refresh_snapshot()
    assert page._kpi_values['daily'].text() == '1 / 2'
    assert page._kpi_hints['daily'].text() == '剩余：丽都城募'
