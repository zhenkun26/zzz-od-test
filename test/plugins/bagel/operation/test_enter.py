"""用 Cora 原图执行入场状态机，只在当前画面命中预期控件时换帧。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.parametrize('selected', ['雅努斯幻境', '黑水基地'])
def test_zero_entry_two_observations_and_exact_investment(host: MacCloudContext, selected: str) -> None:
    from bagel.operation.enter import BagelEnter
    from bagel.session import ForegroundSession, SessionContext

    initial = 'map_janus_high_risk' if selected == '雅努斯幻境' else 'map_blackwater_high_risk'
    phases = [
        ('hub_main', '贝果计划-主页面', '前往空洞'),
        (initial, '贝果-选图', '前往备战'),
        ('prepare_cleared', '贝果-备战', '前往空洞'),
        ('enter_confirm_low_value', '贝果-入场确认', '确认'),
        ('enter_confirm_no_team_equip', '贝果-入场确认', '确认'),
        ('enter_investment_zero', '贝果-入场确认', '零投资前往空洞'),
        ('hud_big_map', '贝果-局内', '大地图返回'),
    ]
    driver = host.controller
    polls: dict[str, int] = {}

    def read() -> np.ndarray:
        """读取当前阶段的 sRGB 图。"""
        name = phases[0][0] if phases else 'hud_spawn'
        polls[name] = polls.get(name, 0) + 1
        return frame(name)

    def advance(action: str, detail: tuple[int, int, bool]) -> None:
        name, page, area = phases[0]
        assert action == 'click'
        assert host.screen_loader.get_area(page, area).center.tuple() == detail[:2]
        if name in ('prepare_cleared', 'enter_investment_zero'):
            assert polls[name] >= 2
        phases.pop(0)

    driver.read, driver.on_action = read, advance
    scope = SessionContext(host, ForegroundSession(host))
    op = BagelEnter(scope, selected)
    with fast_sleep(op):
        result = op.execute()
    assert result.success and scope.entered, (result.status, phases, driver.events)
    assert not phases
    assert len(driver.events) == 7


@pytest.mark.parametrize('name', ['prepare_carried', 'prepare_item_detail', 'blank_slot', 'gray_cover'])
def test_equipment_or_unreadable_slot_blocks_a_zero_container_display(host: MacCloudContext, name: str) -> None:
    from bagel.operation.enter import BagelEnter
    from bagel.operation.loadout import LOADOUT_CENTERS
    from bagel.session import ForegroundSession, SessionContext

    driver = host.controller
    chosen = {'blank_slot': 'prepare_cleared', 'gray_cover': 'prepare_carried'}.get(name, name)
    image = frame(chosen).copy()
    if name == 'gray_cover':
        for center in LOADOUT_CENTERS:
            image[center.y-30:center.y+30, center.x-30:center.x+30] = 32
    if name == 'blank_slot':
        p = LOADOUT_CENTERS[0]
        image[p.y-30:p.y+30, p.x-30:p.x+30] = 0
    driver.read = lambda: [frame('hub_main'), frame('map_janus_high_risk'), image][len(driver.events)]
    scope = SessionContext(host, ForegroundSession(host))
    op = BagelEnter(scope, '雅努斯幻境')
    with fast_sleep(op):
        result = op.execute()
    assert not result.success and not scope.entered
    assert len(driver.events) == 2
    assert '携带物' in result.status or '槽位' in result.status


def test_bad_values_and_duplicate_glyph_are_not_zero(host: MacCloudContext) -> None:
    from bagel.operation.enter import allowed_warning, zero_investment
    from bagel.vision.screen import zero_containers

    for v in ('100', '', '00', '0.0', '0元'):
        assert allowed_warning(f'当前装备价值为{v}，未达到推荐价值258000，将会面临极大挑战，是否继续前往？') is None
        assert not zero_containers({'背包数量': f'{v}/20', '安全箱数量': '0/5'})
    rgb = frame('enter_investment_zero').copy()
    rect = host.screen_loader.get_area('贝果-入场确认', '投资金额').rect
    roi = rgb[rect.y1:rect.y2, rect.x1:rect.x2]
    roi[:, -100:] = roi[:, 185:285]
    assert not zero_investment(host, rgb)
    roi[:] = 0
    assert not zero_investment(host, rgb)


def test_difficulty_switch_and_investment_change_stop_before_spending(host: MacCloudContext) -> None:
    from bagel.operation.enter import BagelEnter
    from bagel.session import ForegroundSession, SessionContext

    ctrl = host.controller
    page = frame('enter_investment_zero')
    changed = page.copy()
    rect = host.screen_loader.get_area('贝果-入场确认', '投资金额').rect
    changed[rect.y1:rect.y2, rect.x1:rect.x2] = 0
    phases = ['hub_main', 'map_blackwater_hard', 'map_blackwater_high_risk', 'prepare_cleared']
    first = True

    def read() -> np.ndarray:
        """同一入场链在两次读取之间使金额不可辨，返回标准 RGB 图。"""
        nonlocal first
        if len(ctrl.events) < len(phases):
            return frame(phases[len(ctrl.events)])
        if first:
            first = False
            return page
        return changed

    ctrl.read = read
    ctx = SessionContext(host, ForegroundSession(host))
    op = BagelEnter(ctx, '黑水基地')
    with fast_sleep(op):
        result = op.execute()
    assert not result.success and not ctx.entered and '金额' in result.status, (result.status, ctrl.events)
    assert len(ctrl.events) == 4 and not first
    assert ctrl.events[1][1][:2] == host.screen_loader.get_area('贝果-选图', '高危').center.tuple()


def test_locked_map_cannot_be_entered(host: MacCloudContext) -> None:
    from bagel.operation.enter import BagelEnter
    from bagel.session import ForegroundSession, SessionContext

    ctrl = host.controller
    ctrl.read = lambda: frame('map_janus_high_risk' if ctrl.events else 'hub_main')
    ctx = SessionContext(host, ForegroundSession(host))
    op = BagelEnter(ctx, '黑水基地')
    with fast_sleep(op):
        result = op.execute()
    assert not result.success and not ctx.entered
    assert len(ctrl.events) == 1
