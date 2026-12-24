"""七个出生点的完整单局回放。模拟移动反馈、提示行、光圈和格子动画，执行真实子操作。"""

from __future__ import annotations

from math import cos, hypot, radians, sin
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import cv2
import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame, minimap_image, prompt_image, search_frames

from one_dragon.base.operation.application.group_application import GroupApplication
from one_dragon.base.operation.application_run_record import AppRunRecord
from one_dragon.base.operation.operation_base import OperationResult

if TYPE_CHECKING:
    import numpy as np
    from bagel.route.catalog import Catalog
    from bagel.route.route_model import BagelRoutePoint

    from one_dragon.base.geometry.point import Point
    from zzz_od.macos.context import MacCloudContext


def _group(host: MacCloudContext, monkeypatch: pytest.MonkeyPatch) -> tuple[GroupApplication, Mock]:
    """下一项只有在贝果正常交接时允许执行，使用真实的组内调度。"""
    app = SimpleNamespace(app_id='next_test', op_name='交接检查', execute=Mock(return_value=OperationResult(True)))
    config = SimpleNamespace(app_list=[
        SimpleNamespace(app_id='bagel', enabled=True), SimpleNamespace(app_id=app.app_id, enabled=True),
    ])
    ctx = host.run_context
    host.app_group_manager = SimpleNamespace(get_group_config=lambda **_kwargs: config)
    real_app, real_record = ctx.get_application, ctx.get_run_record
    monkeypatch.setattr(ctx, 'get_application', lambda app_id, **kwargs: (
        app if app_id == app.app_id else real_app(app_id, **kwargs)
    ))
    monkeypatch.setattr(ctx, 'get_run_record', lambda app_id, *args, **kwargs: (
        None if app_id == app.app_id else real_record(app_id, *args, **kwargs)
    ))
    ctx.current_app_id = 'group_one_dragon'
    group = GroupApplication(host, 'one_dragon')
    group.need_check_game_win = False
    return group, app.execute


def test_group_stops_after_uncertain_action(host: MacCloudContext, monkeypatch: pytest.MonkeyPatch) -> None:
    from one_dragon.base.operation.operation import Operation

    group, successor = _group(host, monkeypatch)
    save = Mock()
    monkeypatch.setattr(Operation, 'save_screenshot', save)
    host.controller.on_action = Mock(side_effect=OSError('设备回执丢失'))
    with fast_sleep(group):
        result = group.execute()
    assert not result.success and len(host.controller.events) == 1
    assert host.run_context.get_run_record('bagel', 99).run_status == AppRunRecord.STATUS_FAIL
    successor.assert_not_called()
    save.assert_not_called()


# 来自 Cora 出生参考裁图的初始位姿。记录的是底图像素和逆时针度数，随后只接受动作驱动的位移。
SPAWNS = {
    'janus_video_store': (822, 348, 3),
    'janus_worksite_station': (341, 432, 1),
    'janus_south_station': (1002, 466, 93),
    'blackwater_maintenance_sewer': (407, 193, 178),
    'blackwater_maintenance_d23': (374, 211, 270),
    'blackwater_warehouse_ne': (349, 485, 271),
    'blackwater_warehouse_sw': (254, 574, 181),
}


def _copy_cell(source: np.ndarray, start: Point, dest: np.ndarray, end: Point) -> None:
    """在标准 RGB 样本里模拟单格物品变化，不修改共享帧。"""
    dest[end.y-48:end.y+48, end.x-42:end.x+42] = source[start.y-48:start.y+48, start.x-42:start.x+42]


def _panels(previous: np.ndarray, stored: int, electronic: bool) -> tuple[np.ndarray, np.ndarray]:
    """合成下一箱的标准 RGB 搜查图。每次只显示一件货，左侧安全箱延续之前的占用。"""
    from bagel.vision.slots import SAFE_SLOT_CENTERS, locate_result_centers

    before = frame('search_electronic_safe').copy() if electronic else search_frames()[0]
    centers = locate_result_centers(before, 2 if electronic else 1)
    empty = centers[4]
    if electronic:
        for center in centers[1:4]:
            _copy_cell(before, empty, before, center)
    before[840:957, 205:720] = previous[840:957, 205:720]
    after = before.copy()
    _copy_cell(before, centers[0], after, SAFE_SLOT_CENTERS[stored])
    _copy_cell(before, empty, after, centers[0])
    return before, after


class Field:
    """自由移动的合成场地，不模拟碰撞和受击。只根据实际发出的转向和前进指令决定下一帧。"""

    def __init__(self, host: MacCloudContext, spawn: str, catalog: Catalog) -> None:
        self.x, self.y, self.heading = SPAWNS[spawn]
        self.seen = 0
        self.lift_ticks = 0
        self.rect = host.screen_loader.get_area('贝果-局内', '定位小地图').rect
        self.layers = {item.name: item for item in catalog.layers}
        self.route = catalog.routes[spawn]
        self.floor = self.route.points[0].layer
        self.positions = [(self.floor, self.x, self.y)]
        self.spawn = frame('video_store_hud').copy()
        self.spawn[self.rect.y1:self.rect.y2, self.rect.x1:self.rect.x2] = frame(f'minimap/{spawn}')
        self.entrance = next((point for point in self.route.points if point.kind == 'elevator'), None)
        self.has_arrived = False
        self.leave: BagelRoutePoint | None = None
        self.crossing: tuple[BagelRoutePoint, BagelRoutePoint] | None = None
        self.near_crossing = False
        for start, end in zip(self.route.points, self.route.points[1:], strict=False):
            if start.kind == 'elevator':
                self.leave = end
            elif start.layer != end.layer:
                self.crossing = start, end
        self.highlights = {
            'box': prompt_image('prompt_pickup_over_box', highlight=True),
            'electronic_safe': prompt_image('prompt_pickup_over_safe', highlight=True, electronic=True),
            'mechanical_safe': prompt_image('prompt_pickup_over_safe', highlight=True),
        }

    def near(self, point: BagelRoutePoint, radius: float = 10) -> bool:
        return self.floor == point.layer and hypot(self.x - point.x, self.y - point.y) < radius

    def render(self, target: BagelRoutePoint | None) -> np.ndarray:
        """首次进入局内和出生核验使用上游小地图原图，之后从当前地图层和位置生成标准 RGB 帧。"""
        from bagel.route.route_model import interaction_kind

        self.seen += 1
        if self.seen <= 3:
            return self.spawn
        if self.entrance and self.near(self.entrance, 6):
            if self.lift_ticks < 2:
                self.lift_ticks += 1
                hidden = self.spawn.copy()
                hidden[self.rect.y1:self.rect.y2, self.rect.x1:self.rect.x2] = frame('heading/none_elevator')
                return hidden
            self.x, self.y, self.floor = self.leave.x, self.leave.y, self.leave.layer
            self.has_arrived = True
            self.positions.append((self.floor, self.x, self.y))
        layer = self.layers[self.floor]
        image = self.spawn
        if target and self.near(target):
            image = self.highlights[interaction_kind(target.kind)]
        rgb = image.copy()
        rgb[self.rect.y1:self.rect.y2, self.rect.x1:self.rect.x2] = minimap_image(
            layer.image_path, layer.origin, self.x, self.y, self.heading,
        )
        return rgb

    def move(self, action: str, value: float) -> None:
        assert not self.lift_ticks or self.has_arrived
        if action == 'turn':
            self.heading = (self.heading + value) % 360
            return
        self.x += 56 * value * cos(radians(self.heading))
        self.y -= 56 * value * sin(radians(self.heading))
        if self.crossing:
            a, b = self.crossing
            self.near_crossing |= self.near(a, 5)
            if self.near_crossing and hypot(self.x-b.x, self.y-b.y) < hypot(self.x-a.x, self.y-a.y):
                self.floor = b.layer
        self.positions.append((self.floor, self.x, self.y))


@pytest.mark.parametrize(('spawn', 'fault'), [
    *(pytest.param(name, 'none', id=name) for name in SPAWNS),
    pytest.param('janus_video_store', 'lost_position', id='lost_position'),
    pytest.param('janus_video_store', 'blocked_return', id='blocked_return'),
])
def test_from_world_to_safe_and_verified_deposit(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch, spawn: str, fault: str,
) -> None:
    from bagel.route.catalog import Catalog
    from bagel.route.route_model import interaction_kind
    from bagel.vision.slots import SAFE_SLOT_CENTERS, WAREHOUSE_SAFE_CENTERS

    ctrl = host.controller
    group, successor = _group(host, monkeypatch)
    janus = spawn.startswith('janus_')
    name = '雅努斯幻境' if janus else '黑水基地'
    host.run_context.get_config('bagel', 99, 'one_dragon').zero_map = name
    field = Field(host, spawn, Catalog.load(name))
    map_image = 'map_janus_high_risk' if janus else 'map_blackwater_high_risk'
    targets = {}
    generated = {'world': frame('../大世界/普通'), 'warehouse': frame('warehouse_after_deposit').copy()}
    ring = frame('safe_unlock_calibration').copy()
    cv2.circle(ring, (960, 543), 196, (255, 40, 40), 7)
    generated['ring'] = ring
    # 每个面板都由实际点击和拖入切换，单靠轮询不能进入下一环节。
    phases = [
        ('world', '大世界-普通', '快捷手册'), ('compendium', '快捷手册', '分类列表'),
        ('compendium', '快捷手册', '前往列表'), ('hub_main', '贝果计划-主页面', '前往空洞'),
        (map_image, '贝果-选图', '前往备战'), ('prepare_cleared', '贝果-备战', '前往空洞'),
        ('enter_confirm_low_value', '贝果-入场确认', '确认'),
        ('enter_confirm_no_team_equip', '贝果-入场确认', '确认'),
        ('enter_investment_zero', '贝果-入场确认', '零投资前往空洞'),
        ('hud_big_map', '贝果-局内', '大地图返回'),
    ]
    stock = frame('search_weapon_box')
    full = frame('warehouse_after_settle')
    for point in field.route.points:
        if point.kind in {'beacon', 'elevator'}:
            continue
        number = len(targets)
        key = f'field{number}'
        targets[key] = point
        phases.append((key, 'interact', ''))
        electronic = interaction_kind(point.kind) == 'electronic_safe'
        if electronic:
            phases.append(('ring', 'interact', ''))
        generated[f'box{number}'], stock = _panels(stock, number, electronic)
        generated[f'stored{number}'] = stock
        phases.extend([(f'box{number}', 'drag', str(number)), (f'stored{number}', '贝果-局内', '搜查返回')])
        center = WAREHOUSE_SAFE_CENTERS[number]
        _copy_cell(full, center, generated['warehouse'], center)

    phases.extend([
        ('finish', '战斗画面', '菜单'),
        ('pause_menu', '战斗-菜单', '按钮-退出战斗'), ('exit_confirm', '贝果-退出确认', '确认'),
        ('result_exit_with_safe', '贝果-结算', '继续'), ('warehouse', '贝果-仓库', '放入仓库'),
        ('warehouse_after_deposit', '贝果-仓库', '返回研究站'), ('hub_main', '菜单', '返回'),
    ])

    def read() -> np.ndarray:
        """返回标准 RGB 回放帧。"""
        phase = phases[0][0] if phases else 'world'
        if phase == 'hub_main' and len(phases) == 1 and fault == 'blocked_return':
            return frame('settle_auction_coin_notice_two_buttons')
        if phase == 'finish' and fault == 'lost_position':
            # 只有普攻和计时与终点一致，地图突然跳回出生地。
            return field.spawn
        if phase == 'finish' or phase in targets:
            return field.render(targets.get(phase))
        return generated[phase] if phase in generated else frame(phase)

    def apply(action: str, detail: object) -> None:
        phase, page, area = phases[0]
        if action in ('walk', 'turn'):
            assert phase in targets
            field.move(action, detail)
            return
        if action == 'click':
            rect = host.screen_loader.get_area(page, area).rect
            x, y, alt = detail
            assert rect.x1 <= x < rect.x2 and rect.y1 <= y < rect.y2
            if area in {'菜单', '快捷手册'}:
                assert alt
        else:
            assert page == action
            if phase in targets:
                assert field.near(targets[phase])
                assert (detail >= 1) == (interaction_kind(targets[phase].kind) == 'mechanical_safe')
            if action == 'drag':
                assert detail[1] == SAFE_SLOT_CENTERS[int(area)].tuple()
        phases.pop(0)

    ctrl.read, ctrl.on_action = read, apply
    with fast_sleep(group):
        result = group.execute()
    record = host.run_context.get_run_record('bagel', 99)
    assert sum(kind == 'drag' for kind, _ in ctrl.events) == len(targets), (
        result.status, field.positions[-3:], phases[:2], ctrl.events[-4:], ctrl.count,
    )
    if fault != 'none':
        assert not result.success and host.run_context.is_context_stop
        assert record.run_status == AppRunRecord.STATUS_FAIL
        assert phases[0][0] == ('finish' if fault == 'lost_position' else 'hub_main')
        assert len(phases) == (7 if fault == 'lost_position' else 1)
        successor.assert_not_called()
        return
    assert result.success and not phases, (result.status, phases[:2], ctrl.events[-4:], ctrl.count)
    for point in field.route.points:
        limit = 4 if point.kind == 'beacon' else 10
        assert any(
            layer == point.layer and hypot(x - point.x, y - point.y) < limit
            for layer, x, y in field.positions
        ), point
    assert sum(kind == 'interact' for kind, _ in ctrl.events) == len(targets) + 1
    assert {'walk', 'turn'} <= {kind for kind, _ in ctrl.events}
    assert record.is_done
    successor.assert_called_once()


@pytest.mark.parametrize('boundary', ['startup', 'finish'])
def test_host_exception_cannot_hand_the_group_to_another_app(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch, boundary: str,
) -> None:
    from one_dragon.base.operation.application_base import ApplicationEventId
    from one_dragon.base.operation.operation import Operation

    group, successor = _group(host, monkeypatch)
    target = ApplicationEventId.APPLICATION_START if boundary == 'startup' else ApplicationEventId.APPLICATION_STOP
    save = Mock()
    monkeypatch.setattr(Operation, 'save_screenshot', save)

    def fail_message(event: str, app_id: str) -> None:
        if event == target.value and app_id == 'bagel':
            raise RuntimeError('测试事件总线不可用')

    host.dispatch_event.side_effect = fail_message
    host.controller.read = lambda: frame('prepare_carried')
    with fast_sleep(group):
        result = group.execute()
    successor.assert_not_called()
    save.assert_not_called()
    assert not result.success and host.run_context.is_context_stop
    assert not host.controller.events
    assert host.run_context.get_run_record('bagel', 99).run_status == AppRunRecord.STATUS_FAIL
