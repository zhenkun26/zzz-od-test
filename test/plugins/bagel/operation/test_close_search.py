"""搜查结束不可在面板未消失时重复点返回。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


def test_stuck_panel_does_not_receive_a_second_click(host: MacCloudContext) -> None:
    from bagel.operation.close_search import BagelCloseSearch
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    host.controller.read = lambda: frame('search_weapon_box')
    op = BagelCloseSearch(ctx)
    with fast_sleep(op):
        assert not op.execute().success
    assert len(host.controller.events) == 1
    assert host.controller.events[0][1][:2] == host.screen_loader.get_area('贝果-局内', '搜查返回').center.tuple()
