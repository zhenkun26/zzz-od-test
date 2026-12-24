"""用 Cora 武备箱原图和受控换格模拟拖入。真实图中第二格正在加载，先模拟揭示为空。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import search_frames

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.parametrize('accept', [True, False])
def test_verified_empty_slot_transfer(host: MacCloudContext, accept: bool) -> None:
    from bagel.operation.store import BagelStoreSafe
    from bagel.session import ForegroundSession, SessionContext
    from bagel.vision.slots import SAFE_SLOT_CENTERS, locate_result_centers

    first, after = search_frames()
    ctrl = host.controller
    ctrl.read = lambda: after if ctrl.events and accept else first
    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    op = BagelStoreSafe(ctx)
    with fast_sleep(op):
        outcome = op.execute()
    assert ctrl.events, outcome.status
    assert ctrl.events[0] == ('drag', (locate_result_centers(first, 1)[0].tuple(), SAFE_SLOT_CENTERS[0].tuple()))
    if accept:
        assert outcome.success and op.moved == 1 and len(ctrl.events) == 1, (outcome.status, ctrl.events)
    else:
        assert not op.moved and not outcome.success, outcome.status


@pytest.mark.parametrize('full', [False, True])
def test_empty_container_and_full_safe_do_not_replace_items(host: MacCloudContext, full: bool) -> None:
    from bagel.operation.store import BagelStoreSafe
    from bagel.session import ForegroundSession, SessionContext
    from bagel.vision.slots import SAFE_SLOT_CENTERS

    before, after = search_frames()
    if full:
        for dest in SAFE_SLOT_CENTERS:
            source = SAFE_SLOT_CENTERS[0]
            before[dest.y-48:dest.y+48, dest.x-42:dest.x+42] = after[
                source.y-48:source.y+48, source.x-42:source.x+42
            ]
    else:
        # 搜查结果已空，恢复左侧原始空安全箱。
        after[840:957, 205:720] = before[840:957, 205:720]
    host.controller.read = lambda: before if full else after
    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    ctx.stored = len(SAFE_SLOT_CENTERS) if full else 0
    op = BagelStoreSafe(ctx)
    with fast_sleep(op):
        result = op.execute()
    assert result.success and not op.moved, result.status
    assert not host.controller.events
