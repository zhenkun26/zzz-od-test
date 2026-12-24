"""标准建档图独立构造高窗。基准位置来自资产，避免正向和反向同时用错分界。"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.screen import screen_utils
from one_dragon.utils import cv2_utils
from zzz_od.auto_battle.auto_battle_agent_context import AutoBattleAgentContext
from zzz_od.cloud.screens import CloudScreenContext
from zzz_od.game_data.agent import AgentEnum
from zzz_od.macos.projection import project_frame

if TYPE_CHECKING:
    from test.conftest import TestContext

if sys.platform != 'darwin':
    pytest.skip('需要 macOS 窗口映射', allow_module_level=True)

from zzz_od.macos.window import Viewport


def _window(w: int, h: int, fullscreen: bool = False) -> Viewport:
    frame = Rect(-w, -40, 0, h - 40 if fullscreen else h - 8)
    content = Rect(-w, frame.y2 - h, 0, frame.y2)
    return Viewport(16, frame, content, 1920, 1080, 61, fullscreen)


def _render(view: Viewport, rgb: np.ndarray, scale: int = 1) -> np.ndarray:
    """把等比长图 RGB 按像素密度显示于有标题栏或全屏的窗口，再经标准 sRGB 采集。"""
    raw = np.full((view.frame.height * scale, view.frame.width * scale, 3), 32, dtype=np.uint8)
    h = view.content.height * scale
    raw[-h:] = cv2.resize(rgb, (raw.shape[1], h))
    return view.crop(raw)


@pytest.mark.parametrize(('state', 'view', 'density'), [
    ('默认', _window(1659, 1041), 1), ('精英', _window(1710, 1073, True), 2),
])
def test_confirmed_battle_preserves_anchored_hud_and_inverse(
    test_context: TestContext, state: str, view: Viewport, density: int,
) -> None:
    base = test_context.load_screen('战斗画面', state)
    # 上下各半按宽度缩放并贴边，空出的区域延续场景颜色。
    taller = np.concatenate((base[:540], np.repeat(base[539:540], 125, axis=0), base[540:]))
    normalized = _render(view, taller, density)
    projected, frame = project_frame(test_context, view, normalized)
    attack = test_context.screen_loader.get_area('战斗画面', '按键-普通攻击')
    assert test_context.tm.crop_and_match_template(
        frame, attack.rect, 'battle', attack.template_id, threshold=0.9,
    ).max is not None
    assert frame.shape == base.shape
    matcher = AutoBattleAgentContext(test_context)
    candidates = [(agent.value, None) for agent in AgentEnum]
    for name, winner in (('头像-3-1', 'yeshunguang'), ('头像-3-2', 'sunna'), ('头像-3-3', 'zhao')):
        area = test_context.screen_loader.get_area('战斗画面', name).rect
        _, matched = matcher._match_agent_in(cv2_utils.crop_image_only(frame, area), name == '头像-3-1', candidates, area)
        assert matched == winner
        assert projected.point(area.center)[1] == pytest.approx(
            view.content.y1 + area.center.y * view.content.width / 1920, abs=1,
        )
    for rect in (attack.rect, test_context.screen_loader.get_area('战斗画面', '连携条').rect):
        y = projected.point(rect.center)[1]
        assert y == pytest.approx(view.content.y2 - (1080 - rect.center.y) * view.content.width / 1920, abs=1)
    ys = [projected.point(Point(960, y))[1] for y in range(1080)]
    assert ys == sorted(ys)
    assert ys[540] == pytest.approx(view.content.center.y, abs=1)
    assert projected.visible_area(Rect(0, 0, 1920, 1080)) == view.content
    assert projected.point(Point(960, 1080)) is None


def test_chain_requires_battle_and_same_frame_evidence(
    test_context: TestContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = _window(1659, 1041)
    rgb = np.full((1205, 1920, 3), 63, dtype=np.uint8)
    bar = test_context.screen_loader.get_area('战斗画面', '连携条').rect
    # 颜色取自战斗-连携条流水线的 HSV 范围，稍加厚度以模拟缩放后的中心线。
    color = cv2.cvtColor(np.uint8([[[15, 183, 237]]]), cv2.COLOR_HSV2RGB)[0, 0]
    rgb[125 + bar.y1 - 3:125 + bar.y2 + 3, bar.x1:bar.x2] = color
    normalized = _render(view, rgb)
    op = SimpleNamespace(is_running=False)
    monkeypatch.setattr(test_context.auto_battle_context, 'auto_op', op)
    assert project_frame(test_context, view, normalized)[0] == view
    op.is_running = True
    projected, frame = project_frame(test_context, view, normalized)
    assert projected.row_map
    np.testing.assert_allclose(frame[bar.center.y, bar.center.x], color, atol=1)
    result = test_context.load_screen('实战模拟室', '战斗结果-获得奖励')
    assert project_frame(test_context, view, result)[0] == view


@pytest.mark.parametrize(('w', 'h'), [(900, 564), (1659, 1041), (1710, 1073)])
def test_dimmed_cloud_handbook_needs_both_tab_and_resource_strip(
    test_context: TestContext, monkeypatch: pytest.MonkeyPatch, w: int, h: int,
) -> None:
    loader = CloudScreenContext()
    loader.reload()
    monkeypatch.setattr(test_context, 'screen_loader', loader)
    view = _window(w, h)
    world = test_context.load_screen('大世界', '普通')
    assert project_frame(test_context, view, world)[0] == view
    daily = test_context.load_screen('快捷手册-日常', '默认').copy()
    for name, key in (('以太电池', 'charge'), ('TAB列表', 'daily')):
        r = loader.get_area('快捷手册', name).rect
        fixture = Path(__file__).parents[1] / 'cloud' / f'compendium_{key}.webp'
        daily[r.y1:r.y2, r.x1:r.x2] = cv2_utils.read_image(str(fixture))
    height = round(w * 9 / 16)
    gap = (h - height) // 2
    overlay = cv2.resize(world, (w, h)) // 3
    overlay[gap:gap + height] = cv2.resize(daily, (w, height))
    image = _render(view, overlay)
    panel, rgb = project_frame(test_context, view, image)
    assert panel.content == Rect(-w, view.content.y1 + gap, 0, view.content.y1 + gap + height)
    assert screen_utils.is_target_screen(test_context, rgb, '快捷手册-日常')
    assert panel.point(r.center)[1] == view.content.y1 + gap + r.center.y * height // 1080
    clipped = replace(view, clipped_bottom=32)
    assert project_frame(test_context, clipped, image)[0] is clipped
    assert project_frame(test_context, panel, rgb)[1] is rgb
    # 仅留下资源栏不能触发居中取景。
    daily[r.y1:r.y2] = 0
    overlay[gap:gap + height] = cv2.resize(daily, (w, height))
    assert project_frame(test_context, view, _render(view, overlay))[0] == view
