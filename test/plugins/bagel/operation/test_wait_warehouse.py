"""确认只点已知转化提示的「确认」，避开「前往竞拍」。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.parametrize('notice', ['settle_auction_coin_notice', 'settle_auction_coin_notice_two_buttons', 'mimic_notice'])
def test_only_confirm_the_known_conversion_once(host: MacCloudContext, notice: str) -> None:
    from bagel.operation.wait_warehouse import BagelWaitWarehouse
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = ctx.exit_confirmed = True
    ctx.stored = 5
    driver = host.controller
    driver.read = lambda: frame(notice if driver.count <= 2 else 'warehouse_after_settle')
    op = BagelWaitWarehouse(ctx)
    with fast_sleep(op):
        result = op.execute()
    assert result.success, result.status
    assert driver.count >= 5 and len(driver.events) == 1
    page = '贝果-拟态单质提示' if notice == 'mimic_notice' else '贝果-竞拍卡转化提示'
    area = host.screen_loader.get_area(page, '确认').rect
    x, y, _alt = driver.events[0][1]
    assert area.x1 <= x < area.x2 and area.y1 <= y < area.y2
    if notice.endswith('two_buttons'):
        assert x > 1000
