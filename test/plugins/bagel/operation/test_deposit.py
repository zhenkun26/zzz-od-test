"""仓库只允许本局安全箱的单次转存。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.parametrize('name', ['warehouse_after_deposit', 'sell_confirm', 'sell_quick_select',
                                  'settle_auction_coin_notice_two_buttons', 'settle_auction_coin_notice'])
def test_no_deposit_from_empty_or_obscured_page(host: MacCloudContext, name: str) -> None:
    from bagel.operation.deposit import BagelDeposit
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = ctx.exit_confirmed = True
    ctx.stored = 5
    host.controller.read = lambda: frame(name)
    op = BagelDeposit(ctx)
    with fast_sleep(op):
        assert not op.execute().success
    assert not host.controller.events and not ctx.deposited


@pytest.mark.parametrize(('before', 'after', 'clicks'), [
    ('全部(280/280)', None, 0),
    ('全部(221/280)', '全部(220/280)', 1),
    ('全部(221/280)', '全部(222/300)', 1),
    ('全部(221/280)', None, 1),
])
def test_incomplete_deposit_does_not_retry_or_report_success(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch, before: str, after: str | None, clicks: int,
) -> None:
    from bagel.operation import deposit
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = ctx.exit_confirmed = True
    ctx.stored = 5
    driver = host.controller
    driver.read = lambda: frame('warehouse_after_deposit' if driver.events and after else 'warehouse_after_settle')
    monkeypatch.setattr(deposit, 'read_area', lambda *_: after if driver.events and after else before)
    op = deposit.BagelDeposit(ctx)
    with fast_sleep(op):
        assert not op.execute().success
    assert len(driver.events) == clicks and not ctx.deposited


@pytest.mark.parametrize('name', ['result_exit_with_safe', 'exit_confirm', 'pause_menu'])
def test_late_start_is_not_authorized_exit(host: MacCloudContext, name: str) -> None:
    from bagel.operation.exit import BagelExit
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    ctx.stored = 1
    host.controller.read = lambda: frame(name)
    op = BagelExit(ctx)
    with fast_sleep(op):
        assert not op.execute().success
    assert not host.controller.events and not ctx.exit_confirmed


def test_trace_failure_after_deposit_does_not_retry_or_save(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from bagel.operation.deposit import BagelDeposit
    from bagel.session import ForegroundSession, SessionContext

    from one_dragon.base.operation.operation import Operation

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = ctx.exit_confirmed = True
    ctx.stored = 5
    driver = host.controller
    driver.read = lambda: frame('warehouse_after_settle')
    op = BagelDeposit(ctx)
    save = Mock()
    monkeypatch.setattr(Operation, 'save_screenshot', save)
    failed = False

    def crash_after_action(**_kwargs: str) -> None:
        nonlocal failed
        if driver.events and not failed:
            failed = True
            raise RuntimeError('模拟节点结束时的日志异常')

    monkeypatch.setattr(op, '_emit_debug_round_trace', crash_after_action)
    with fast_sleep(op):
        result = op.execute()
    assert failed and not result.success and not ctx.deposited
    save.assert_not_called()
    assert len(driver.events) == 1
