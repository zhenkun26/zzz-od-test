"""在建档图上验证快速候选、位移回退和双人队兜底，不依赖本机模型。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from one_dragon.utils import cv2_utils
from zzz_od.auto_battle.auto_battle_agent_context import AutoBattleAgentContext
from zzz_od.auto_battle.avatar_match import match_aligned_avatar
from zzz_od.game_data.agent import AgentEnum

if TYPE_CHECKING:
    from test.conftest import TestContext


def test_fast_match_and_shifted_fallback_preserve_team(test_context: TestContext) -> None:
    ctx = SimpleNamespace(
        tm=test_context.tm, template_loader=test_context.template_loader, screen_loader=test_context.screen_loader,
        env_config=SimpleNamespace(is_debug=False), mac_native_battle=True,
    )
    worker = AutoBattleAgentContext(ctx)
    worker.init_screen_area()
    frame = test_context.load_screen('战斗画面', '默认')
    candidates = [(a.value, name) for a in AgentEnum for name in a.value.get_template_id_priority_list()]
    prefix = 'avatar_2_'
    area = worker.area_agent_3_2
    crop = cv2_utils.crop_image_only(frame, area.rect)
    # 同组中已知存在全黑模板，不能让其非有限相关系数污染整组。
    aligned = match_aligned_avatar(ctx, crop, area.area_name, prefix, candidates)
    assert aligned is not None and aligned[1] == 'sunna'
    assert match_aligned_avatar(ctx, np.zeros_like(crop), area.area_name, prefix, candidates) is None
    assert match_aligned_avatar(ctx, np.roll(crop, 2, axis=1), area.area_name, prefix, candidates) is None
    for source in (frame, np.roll(frame, 2, axis=1)):
        assert [name for _, name in worker._check_agent_in_parallel(source)] == ['yeshunguang', 'sunna', 'zhao']

    pair = frame.copy()
    for slot in (worker.area_agent_3_2, worker.area_agent_3_3):
        rect = slot.rect
        pair[rect.y1:rect.y2, rect.x1:rect.x2] = 0
    target = worker.area_agent_2_2.rect
    pair[target.y1:target.y2, target.x1:target.x2] = np.roll(crop, -1, axis=1)
    assert [name for _, name in worker._check_agent_in_parallel(pair)] == ['yeshunguang', 'sunna']
