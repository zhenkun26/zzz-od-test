"""录像店只接受已营业的经营主页。实拍子页、空白状态和对话冲突都不能授权返回。"""

import sys
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from test.conftest import TestContext

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.ocr.ocr_match_result import OcrMatchResult
from zzz_od.macos.background import Action, Blocked, Frame, Observation
from zzz_od.macos.background_random_play import RandomPlayVision
from zzz_od.macos.background_vision import BackgroundVision

if sys.platform != 'darwin':
    pytest.skip('使用 Mac 取景数据结构', allow_module_level=True)

from zzz_od.macos.window import Viewport


@pytest.fixture
def route(test_context: TestContext) -> RandomPlayVision:
    return RandomPlayVision(BackgroundVision(test_context.ocr), at_store=lambda _: False)


def _frame(image: np.ndarray) -> Frame:
    """将存档 sRGB 画面映射到缩放且有偏移的模拟内容区。"""
    box = Rect(35, 48, 995, 588)
    return Frame(image, Viewport(0, box, box, 1920, 1080), 1.0)


def _label(text: str, x: int, y: int) -> OcrMatchResult:
    return OcrMatchResult(0.99, x - 15, y - 10, 30, 20, data=text)


@pytest.mark.parametrize('page', ['普通', '吼吼先生'])
def test_world_has_no_inherent_store_authority(
    route: RandomPlayVision, test_context: TestContext, page: str,
) -> None:
    with pytest.raises(Blocked, match='store_arrival_unverified'):
        route.read(_frame(test_context.load_screen('大世界', page)), Action.TALK_TO_CLERK)


def test_repeated_card_labels_must_select_the_same_district(
    route: RandomPlayVision, test_context: TestContext,
) -> None:
    # 实拍布亚斯特城区底栏也有同名营业点，但澄辉坪两个标题都指向右下卡，不能选底栏。
    current = _frame(test_context.load_screen('地图', '布亚斯特城区'))
    assert route.read(current, Action.DISTRICT).point == (835, 443)
    with pytest.raises(Blocked, match='district_unconfirmed'):
        route.read(current, Action.VIDEO_STORE)
    hits = [_label('澄辉坪', 320, 220), _label('澄辉坪', 1600, 790)]
    with pytest.raises(Blocked, match='district_unconfirmed'):
        route._map_point(hits, Action.DISTRICT)


@pytest.mark.parametrize('peers', [
    ['随便观', 'HDD'],
    ['随便观', '随便观'],
    ['随便观', '阿朔', '吼吼饼铺'],
    ['随便观', '阿朔', '录像店营业点'],
])
def test_other_district_shared_or_duplicate_stops_are_not_proof(
    route: RandomPlayVision, peers: list[str],
) -> None:
    hits = [_label('澄辉坪', 155, 520), _label('录像店营业点', 1112, 1040)]
    hits.extend(_label(name, 180 + 300 * n, 1041) for n, name in enumerate(peers))
    with pytest.raises(Blocked, match='district_unconfirmed|video_store_unconfirmed'):
        route._map_point(hits, Action.VIDEO_STORE)


def test_correct_district_without_the_store_does_not_select_a_neighbor(route: RandomPlayVision) -> None:
    hits = [_label('澄辉坪', 155, 520), _label('随便观', 214, 1043), _label('阿朔', 513, 1043)]
    with pytest.raises(Blocked, match='video_store_unconfirmed'):
        route._map_point(hits, Action.VIDEO_STORE)


@pytest.mark.parametrize(('page', 'action'), [
    ('POINT_3-阿玖旁白', Action.VIEW_BUSINESS),
    ('经营状况-未营业', Action.LEAVE_STORE),
    ('昨日账本', Action.LEAVE_STORE),
    ('宣传员选择', Action.LEAVE_STORE),
    ('录像带上架', Action.LEAVE_STORE),
    ('开始营业-确认', Action.LEAVE_STORE),
    ('营业后确认', Action.LEAVE_STORE),
])
def test_other_store_screens_never_press_buttons(
    route: RandomPlayVision, test_context: TestContext, page: str, action: Action,
) -> None:
    with pytest.raises(Blocked):
        route.read(_frame(test_context.load_screen('影像店营业', page)), action)


@pytest.mark.parametrize('failure', [
    'wrong_prompt', 'reordered', 'interrupted', 'swapped', 'third', 'cut', 'partial', 'clipped_window',
])
def test_choice_requires_a_complete_unambiguous_dialog(
    route: RandomPlayVision, failure: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits = [
        _label('录像店一切顺利，要查看具体的经营状况吗？', 956, 926),
        _label('查看经营状况', 1549, 665), _label('暂时不用', 1527, 744),
    ]
    frame = _frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
    if failure == 'wrong_prompt':
        hits[0].data = '出发吗？'
    elif failure == 'reordered':
        hits[0].data = '要查看具体的经营状况吗？录像店一切顺利'
    elif failure == 'interrupted':
        hits[0].data = '录像店一切顺利，要进入其他内容吗？要查看具体的经营状况吗？'
    elif failure == 'swapped':
        hits[1].data, hits[2].data = hits[2].data, hits[1].data
    elif failure == 'third':
        hits.append(_label('其余选项', 1550, 565))
    elif failure == 'cut':
        hits[1].y = 687
    elif failure == 'partial':
        hits[1].data = '经营状况'
    else:
        frame = replace(frame, view=replace(frame.view, clipped_bottom=16))
    monkeypatch.setattr(route.vision, 'read', Mock(return_value=Observation('unknown')))
    monkeypatch.setattr(route.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=hits))
    with pytest.raises(Blocked, match='business_dialog_unconfirmed|business_options_unconfirmed|store_view_unconfirmed'):
        route.read(frame, Action.VIEW_BUSINESS)


@pytest.mark.parametrize('conflict', [
    '咨询中', '昨日账本', '领取奖励', '开始营业', '确认', '上架筛选', '是否退出？', '取消', '继续',
])
def test_overlay_has_priority_over_the_underlying_store(
    route: RandomPlayVision, test_context: TestContext, monkeypatch: pytest.MonkeyPatch, conflict: str,
) -> None:
    frame = _frame(test_context.load_screen('影像店营业', '经营状况'))
    hits = [
        _label('经营状况', 1416, 51), _label('正在营业', 1669, 973),
        _label('留言信息', 866, 420), _label(conflict, 955, 525),
    ]
    monkeypatch.setattr(route.vision, 'read', Mock(return_value=Observation('unknown')))
    monkeypatch.setattr(route.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=hits))
    with pytest.raises(Blocked, match='business_intervention_required'):
        route.read(frame, Action.LEAVE_STORE)
