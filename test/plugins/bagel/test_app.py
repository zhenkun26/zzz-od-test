"""通过宿主真实工厂和任务运行记录检查启动边界。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

from one_dragon.base.operation.application_run_record import AppRunRecord

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.parametrize('screen', ['prepare_carried', 'hud_spawn', 'exit_confirm', 'warehouse_after_settle'])
def test_unauthorized_start_cannot_open_or_recover_a_run(host: MacCloudContext, screen: str) -> None:
    run = host.run_context
    assert 'bagel' in run.standalone_apps and 'bagel' in run.default_group_apps
    assert not run.is_app_need_notify('bagel')
    app = run.get_application('bagel', 99, 'one_dragon')
    assert app.config.zero_map == '雅努斯幻境'
    host.controller.read = lambda: frame(screen)
    with fast_sleep(app):
        result = app.execute()
    assert not result.success and '当前画面未操作' in result.status, result.status
    assert not host.controller.events
    assert app.run_record.run_status == AppRunRecord.STATUS_FAIL
    assert run.is_context_stop


def test_wrong_account_never_updates_a_record_or_sends_input(host: MacCloudContext) -> None:
    run = host.run_context
    run.current_instance_idx = 98
    app = run.get_application('bagel', 98, 'one_dragon')
    before = app.run_record.run_status
    host.controller.read = lambda: frame('hub_main' if not host.controller.events else 'prepare_carried')
    with fast_sleep(app):
        result = app.execute()
    assert not result.success and '账号' in result.status and run.is_context_stop
    assert not host.controller.events and app.run_record.run_status == before


@pytest.mark.parametrize('changed', ['account', 'group'])
def test_switch_during_the_application_start_event_cannot_rebind_the_device(
    host: MacCloudContext, changed: str,
) -> None:
    from one_dragon.base.operation.application_base import ApplicationEventId

    run = host.run_context
    app = run.get_application('bagel', 99, 'one_dragon')
    other = run.get_run_record('bagel', 98)
    initial = other.run_status

    def switch(event: str, app_id: str) -> None:
        if event == ApplicationEventId.APPLICATION_START.value and app_id == 'bagel':
            if changed == 'account':
                host.current_instance_idx = 98
            else:
                run.current_group_id = 'secondary'

    host.dispatch_event.side_effect = switch
    host.controller.read = lambda: frame('hub_main' if not host.controller.events else 'map_janus_high_risk')
    def unexpected(*_args: object) -> None:
        raise RuntimeError('实例或组切换后发生输入')

    host.controller.on_action = unexpected
    with fast_sleep(app):
        result = app.execute()
    assert not result.success and not host.controller.events and run.is_context_stop
    assert app.run_record.run_status == AppRunRecord.STATUS_FAIL
    assert other.run_status == initial
