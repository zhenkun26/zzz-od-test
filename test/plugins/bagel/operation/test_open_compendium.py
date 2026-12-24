"""从手册的不同已知子页只进入目标卡，所有点击由替身设备核对。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


def test_daily_tab_to_bagel(host: MacCloudContext) -> None:
    from bagel.operation.open_compendium import BagelOpenCompendium
    from bagel.session import ForegroundSession, SessionContext

    driver = host.controller
    steps = ['../快捷手册-日常/默认', 'compendium', 'compendium', 'hub_main']
    driver.read = lambda: frame(steps[len(driver.events)])
    op = BagelOpenCompendium(SessionContext(host, ForegroundSession(host)))
    with fast_sleep(op):
        result = op.execute()
    assert result.success and len(driver.events) == 3, (result.status, driver.events)
    for event, area in zip(driver.events, ('TAB列表', '分类列表', '前往列表'), strict=True):
        assert event[0] == 'click'
        x, y, _alt = event[1]
        rect = host.screen_loader.get_area('快捷手册', area).rect
        assert rect.x1 <= x < rect.x2 and rect.y1 <= y < rect.y2
