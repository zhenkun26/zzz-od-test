"""用脱敏的 sRGB 单窗口帧回放饼铺路线。假设备只记录动作，不接入系统输入。"""

import sys
from unittest.mock import Mock

import numpy as np
import pytest
from test.conftest import TestContext

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.ocr.ocr_match_result import OcrMatchResult
from one_dragon.base.screen import screen_utils
from zzz_od.macos.background import (
    Action,
    BackgroundRun,
    Blocked,
    Frame,
    Observation,
    Task,
)
from zzz_od.macos.background_signin import SignInVision
from zzz_od.macos.background_vision import BackgroundVision

if sys.platform != 'darwin':
    pytest.skip('使用 Mac 单窗口取景', allow_module_level=True)

from zzz_od.macos.window import Viewport


@pytest.fixture
def signin(test_context: TestContext) -> SignInVision:
    return SignInVision(BackgroundVision(test_context.ocr))


def _frame(image: np.ndarray, start: float = 0) -> Frame:
    """模拟内容区有偏移、不同于截图像素尺寸的 sRGB 图像。"""
    rect = Rect(30, 60, 990, 600)
    return Frame(image, Viewport(23, rect, rect, 1920, 1080, 91), start)


@pytest.mark.parametrize('clipped', [False, True])
def test_captured_route_requires_bakery_then_verified_return(
    signin: SignInVision, test_context: TestContext, clipped: bool,
) -> None:
    world = test_context.load_screen('大世界', '吼吼先生')
    district = test_context.load_screen('地图', '布亚斯特城区')
    dialog = test_context.load_screen('地图', '饼铺传送确认')
    counter = test_context.load_screen('吼吼饼铺', '今日已领取')
    if clipped:
        signin = SignInVision(signin.vision, clipped_bottom=16)
    for image in (world, district, dialog, counter):
        assert screen_utils.is_target_screen(signin.vision, image, '吼吼饼铺') == (image is counter)
    with pytest.raises(Blocked, match='overlay_detected'):
        signin.vision.read(_frame(dialog))
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        signin.read(_frame(dialog, 1), Action.TELEPORT, _frame(counter))
    # 光照变化模拟两次不同的云帧，保留全部 UI、文字和动作目标原样。
    moving = world.copy()
    moving[385:475, 542:634] ^= 64
    sequence = [
        world, moving, district, district, district, district, dialog, dialog,
        world, moving, counter, counter, world,
    ]
    frames = iter(_frame(im.copy(), float(i)) for i, im in enumerate(sequence))
    send = Mock()
    run = BackgroundRun(lambda: next(frames), signin.vision.read, send, Mock(), Mock(), signin.read)
    assert run.execute(Task.SIGNIN) == {'screen': 'world', 'signin': 'already_claimed', 'reward_claimed': False}
    assert run.page == 'world'
    clicks = {call.args[1]: call.args[2] for call in send.call_args_list}
    assert len(send.call_args_list) == 6
    assert list(clicks) == [Action.MAP, Action.DISTRICT, Action.BAKERY, Action.TELEPORT, Action.INTERACT, Action.LEAVE]
    assert clicks[Action.MAP] is None and clicks[Action.INTERACT] is None
    # 独立按实拍按钮和卡片的可点击范围反查，防止映射误用屏幕像素或误点邻居。
    for action, expected in (
        (Action.DISTRICT, Rect(12, 105, 630, 362)),
        (Action.BAKERY, Rect(376, 1000, 638, 1002) if clipped else Rect(376, 1036, 638, 1049)),
        (Action.TELEPORT, Rect(996, 606, 1225, 614) if clipped else Rect(996, 620, 1225, 632)),
        (Action.LEAVE, Rect(82, 32, 150, 34) if clipped else Rect(82, 48, 150, 55)),
    ):
        x, y = clicks[action]
        assert expected.x1 <= (x - 30) * 2 < expected.x2
        assert expected.y1 <= (y - 60) * 2 < expected.y2


def _word(label: str, x: int, y: int) -> OcrMatchResult:
    return OcrMatchResult(0.99, x - 5, y - 5, 10, 10, data=label)


@pytest.mark.parametrize('glyph', ['0', '口', '20'])
def test_regular_badge_needs_darkening_coverage_and_three_stable_labels(
    signin: SignInVision, test_context: TestContext, monkeypatch: pytest.MonkeyPatch, glyph: str,
) -> None:
    source = _frame(test_context.load_screen('地图', '布亚斯特城区'))
    image = test_context.load_screen('地图', '饼铺传送确认')
    dialog = _frame(image, 1)
    labels = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    icon = OcrMatchResult(0.6, 1315, 741, 220, 107, data=glyph)
    monkeypatch.setattr(signin.vision, 'check_teleport_obstructions', Mock())
    ocr = Mock(side_effect=[[*labels, icon], labels])
    monkeypatch.setattr(signin.vision.ocr_service, 'get_ocr_result_list', ocr)
    assert signin.read(dialog, Action.TELEPORT, source).point == (594, 373)

    # 同图副本也有纹理，必须证明弹窗盖过了原图。只核对 OCR 截到的局部会漏掉左侧的变化。
    altered = image.copy()
    altered[756:786, 1381:1400] = 0
    narrow = OcrMatchResult(0.6, 1405, 745, 8, 100, data=glyph)
    partial = OcrMatchResult(0.6, 1405, 745, 180, 100, data=glyph)
    for before, current, extra, bright in (
        (_frame(image.copy()), dialog, [icon], labels),
        (source, dialog, [narrow], labels),
        (source, _frame(altered, 1), [partial], labels),
        (source, dialog, [icon, icon], labels),
        (source, dialog, [icon], [*labels, _word('支付', 950, 520)]),
        (source, dialog, [icon], [_word('是否传送至该地点？', 970, 525), *labels[1:]]),
        (source, dialog, [icon], [labels[0], _word('取消', 827, 638), labels[2]]),
    ):
        ocr.side_effect = [[*labels, *extra], bright]
        with pytest.raises(Blocked, match='teleport_unconfirmed'):
            signin.read(current, Action.TELEPORT, before)


@pytest.mark.parametrize('failure', [
    'missing', 'wrong_question', 'swapped', 'low_confirm', 'payment', 'duplicate', 'reward', 'lobby',
    '连接中断', '活跃度奖励-确认', '活跃度奖励-奖励预览', '点击进入游戏',
])
def test_confirmation_is_not_a_general_permission(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    words = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    if failure == 'missing':
        words.pop(1)
    elif failure == 'wrong_question':
        words[0].data = '是否消耗资源传送至该地点？'
    elif failure == 'swapped':
        words[1].data, words[2].data = '确认', '取消'
    elif failure == 'low_confirm':
        words[2] = _word('确认', 1129, 689)
    elif failure == 'payment':
        words.append(_word('支付', 958, 306))
    elif failure == 'duplicate':
        words.append(words[-1])
    def area_hits(_image: np.ndarray, page: str, area: str) -> list[OcrMatchResult]:
        if area != failure:
            return []
        return [_word(signin.vision.screen_loader.get_area(page, area).text, 0, 0)]

    overlay = {'reward': '打开游戏-月卡到账', 'lobby': '云绝区零-首页'}.get(failure)
    monkeypatch.setattr(screen_utils, 'is_target_screen', lambda _, _im, page: page == overlay)
    monkeypatch.setattr(signin.vision, '_words', area_hits)
    monkeypatch.setattr(signin.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=words))
    with pytest.raises(Blocked, match='teleport_unconfirmed|reward_overlay|session_unavailable|overlay_detected'):
        signin.read(_frame(np.zeros((2, 2, 3), np.uint8), 1), Action.TELEPORT, _frame(np.zeros((2, 2, 3), np.uint8)))


@pytest.mark.parametrize(('word', 'x', 'y', 'value'), [
    ('PRODU', 959, 556, 24), ('PAY', 417, 491, 28), ('PRODU', 417, 491, 98),
    ('支付', 417, 491, 10), ('0', 1425, 794, 28), ('确认', 418, 491, 26),
])
def test_dark_overlay_or_unverified_number_cannot_authorize_a_click(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch, word: str, x: int, y: int, value: int,
) -> None:
    stage = SignInVision(signin.vision, clipped_bottom=16)
    image = np.full((1080, 1920, 3), value, np.uint8)
    labels = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    monkeypatch.setattr(stage.vision, 'check_teleport_obstructions', Mock())
    monkeypatch.setattr(stage.vision.ocr_service, 'get_ocr_result_list', Mock(
        side_effect=[[*labels, _word(word, x, y)], labels],
    ))
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        stage.read(_frame(image, 1), Action.TELEPORT, _frame(image.copy()))


def test_only_clipped_layout_can_use_verified_dim_decoration(
    signin: SignInVision, test_context: TestContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _frame(test_context.load_screen('地图', '传送确认弹窗'), 1)
    source = _frame(test_context.load_screen('地图', '选传送点'))
    stage = SignInVision(signin.vision, clipped_bottom=16)
    assert stage.read(dialog, Action.TELEPORT, source).page == 'teleport'
    words = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    monkeypatch.setattr(stage.vision, 'check_teleport_obstructions', Mock())
    monkeypatch.setattr(stage.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=words))
    assert signin.read(dialog, Action.TELEPORT, source).page == 'teleport'
    too_narrow = SignInVision(signin.vision, clipped_bottom=32)
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        too_narrow.read(dialog, Action.TELEPORT, source)
    ocr = Mock(return_value=[*words, _word('PRODU', 433, 490)])
    monkeypatch.setattr(stage.vision.ocr_service, 'get_ocr_result_list', ocr)
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        signin.read(dialog, Action.TELEPORT, source)
    ocr.side_effect = [ocr.return_value, [*words, _word('付款', 827, 680)]]
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        stage.read(dialog, Action.TELEPORT, source)


def test_same_hue_without_spatial_detail_cannot_explain_a_large_zero(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = SignInVision(signin.vision, clipped_bottom=16)
    before = np.full((1080, 1920, 3), (60, 90, 120), np.uint8)
    after = before // 2
    labels = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    zero = OcrMatchResult(0.58, 1315, 741, 220, 107, data='0')
    monkeypatch.setattr(stage.vision, 'check_teleport_obstructions', Mock())
    monkeypatch.setattr(stage.vision.ocr_service, 'get_ocr_result_list', Mock(side_effect=[[*labels, zero], labels]))
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        stage.read(_frame(after, 1), Action.TELEPORT, _frame(before))


@pytest.mark.parametrize('glyph', ['口', '20'])
def test_map_icon_requires_spatial_agreement_and_original_location(
    signin: SignInVision, test_context: TestContext, monkeypatch: pytest.MonkeyPatch, glyph: str,
) -> None:
    stage = SignInVision(signin.vision, clipped_bottom=16)
    dialog = _frame(test_context.load_screen('地图', '饼铺传送确认'), 1)
    source = _frame(test_context.load_screen('地图', '布亚斯特城区'))
    other = _frame(test_context.load_screen('地图', '选传送点'))
    labels = [_word('是否传送至该地点？', 955, 525), _word('取消', 827, 626), _word('确认', 1129, 626)]
    square = OcrMatchResult(0.6, 1317, 745, 214, 100, data=glyph)
    text = _word('THE INTERNAL SP', 459, 503)
    monkeypatch.setattr(stage.vision, 'check_teleport_obstructions', Mock())
    monkeypatch.setattr(stage.vision.ocr_service, 'get_ocr_result_list', Mock(
        side_effect=[[*labels, square, text], labels, [*labels, square, text], labels],
    ))
    assert stage.read(dialog, Action.TELEPORT, source).page == 'teleport'
    with pytest.raises(Blocked, match='teleport_unconfirmed'):
        stage.read(dialog, Action.TELEPORT, other)
    changed = dialog.image.copy()
    changed[760:788, 1372:1392] = 0
    assert not stage._decoration(square, _frame(changed, 1), source, 36)
    relocated = OcrMatchResult(0.6, 720, 745, 214, 100, data=glyph)
    assert not stage._decoration(relocated, dialog, source, 36)


@pytest.mark.parametrize('missing', ['吼吼先生', 'CHECKIN'])
def test_wrong_world_location_never_authorizes_interaction(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch, missing: str,
) -> None:
    words = [_word('吼吼先生', 935, 134), _word('CHECKIN', 1200, 225)]
    monkeypatch.setattr(signin.vision, 'read', Mock(return_value=Observation('world')))
    monkeypatch.setattr(signin.vision.ocr_service, 'get_ocr_result_list', Mock(
        return_value=[word for word in words if word.data != missing],
    ))
    with pytest.raises(Blocked, match='baker_unconfirmed'):
        signin.read(_frame(np.zeros((1080, 1920, 3), np.uint8)), Action.INTERACT)


@pytest.mark.parametrize('failure', ['duplicate', 'wrong_row', 'wrong_area', 'other_district'])
def test_target_must_be_unique_and_in_the_selected_district(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    words = [
        _word('布亚斯特城区', 530, 329), _word('未来邦布研究室', 214, 1043),
        _word('吼吼饼铺', 514, 1043), _word('片刻闲', 780, 1043), _word('录像店营业点', 1000, 1043),
    ]
    if failure == 'duplicate':
        words.append(_word('吼吼饼铺', 867, 1043))
    elif failure == 'wrong_row':
        words[2] = _word('吼吼饼铺', 490, 285)
    elif failure == 'wrong_area':
        words[0] = _word('布亚斯特城区', 516, 1032)
    else:
        words[1].data, words[3].data = '随便观', '阿朔'
    monkeypatch.setattr(signin.vision, 'read', Mock(return_value=Observation('map', regions=4)))
    monkeypatch.setattr(signin.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=words))
    with pytest.raises(Blocked, match='bakery_unconfirmed|district_unconfirmed'):
        signin.read(_frame(np.zeros((2, 2, 3), np.uint8)), Action.BAKERY)


@pytest.mark.parametrize('text', ['每日可领取一次', '查看今天的卡片', '同类型奖励', '今日已领取同类型奖励，确认'])
def test_collectible_or_incomplete_state_cannot_authorize_an_exit(
    signin: SignInVision, monkeypatch: pytest.MonkeyPatch, text: str,
) -> None:
    words = [_word('集卡兑换', 1384, 886), _word(text, 1378, 971)]
    monkeypatch.setattr(signin.vision, 'read', Mock(return_value=Observation('unknown')))
    monkeypatch.setattr(screen_utils, 'is_target_screen', Mock(return_value=True))
    monkeypatch.setattr(signin.vision.ocr_service, 'get_ocr_result_list', Mock(return_value=words))
    with pytest.raises(Blocked, match='claim_not_verified'):
        signin.read(_frame(np.zeros((2, 2, 3), np.uint8)), Action.LEAVE)
