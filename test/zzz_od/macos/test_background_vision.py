"""后台菜单只读识别。使用仓库截图，不触碰真实设备和账号。"""

import sys
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from test.conftest import TestContext

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from zzz_od.macos.background import (
    Action,
    BackgroundRun,
    Blocked,
    Frame,
    Observation,
    Task,
)
from zzz_od.macos.background_vision import BackgroundVision, _resources

if sys.platform != 'darwin':
    pytest.skip('Mac 云窗口取景', allow_module_level=True)

from zzz_od.macos.window import Viewport


@pytest.fixture
def vision(test_context: TestContext) -> BackgroundVision:
    return BackgroundVision(test_context.ocr)


@pytest.mark.parametrize(('page', 'state', 'expected'), [
    ('大世界', '普通', 'world'),
    ('地图', '选传送点', 'map'),
    ('云绝区零-闲置断开', '普通', 'idle'),
    ('云绝区零-首页', '普通', 'lobby'),
    ('打开游戏', 'ready', 'login'),
])
def test_named_screen(
    test_context: TestContext, vision: BackgroundVision, page: str, state: str, expected: str,
) -> None:
    rect = Rect(25, 30, 1945, 1110)
    view = Viewport(11, rect, rect, 1920, 1080, 83)
    reading = vision.read(Frame(test_context.load_screen(page, state), view, 1.0))
    assert reading.page == expected
    if expected == 'map':
        assert reading.regions >= 3
        assert reading.point is not None
    if expected == 'world':
        assert reading.can_open_map and reading.can_open_book


def test_confirmation_blocks_underlying_map(
    test_context: TestContext, vision: BackgroundVision,
) -> None:
    rect = Rect(0, 0, 1920, 1080)
    image = test_context.load_screen('地图', '传送确认弹窗')
    with pytest.raises(Blocked, match='overlay_detected'):
        vision.read(Frame(image, Viewport(11, rect, rect, 1920, 1080, 83), 1.0))


def test_daily_panel_on_dimmed_tall_world(test_context: TestContext, vision: BackgroundVision) -> None:
    daily = test_context.load_screen('快捷手册-日常', '默认')
    tall = cv2.copyMakeBorder(daily, 60, 60, 0, 0, cv2.BORDER_REPLICATE)
    rect = Rect(10, 20, 1930, 1220)
    frame = Frame(cv2.resize(tall, (1920, 1080)), Viewport(11, rect, rect, 1920, 1080, 83), 0.0)
    result = vision.read(frame)
    assert result.page == 'daily'
    assert result.resources == (74, 2400, 2)
    assert result.final_mark


@pytest.fixture
def clipped_window() -> Viewport:
    return Viewport(
        23, Rect(-1948, 70, -289, 1143), Rect(-1948, 134, -289, 1143), 1920, 1080, 91, False, 32,
    )


@pytest.mark.parametrize('density', [1, 2])
def test_clipped_map_and_dim_handbook_use_the_same_visible_panel(
    vision: BackgroundVision, test_context: TestContext, clipped_window: Viewport, density: int,
) -> None:
    # 底部只剩 22 点留边。地图须在补黑之前识别两侧黑边，手册外面仍能看到暗化的大世界。
    pixels = np.full((1073 * density, 1659 * density, 3), 215, np.uint8)
    for screen, state, background in [('地图', '区域选择', 0), ('快捷手册-日常', '默认', 39)]:
        sample = test_context.load_screen(screen, state)
        pixels[64 * density:] = background
        pixels[118 * density:1051 * density] = cv2.resize(sample, (1659 * density, 933 * density))
        view = clipped_window.frame_view(pixels)
        rgb = view.crop(pixels)
        assert rgb is not None
        result = vision.read(Frame(rgb, view, 1), clipped_menu=clipped_window)
        if screen == '地图':
            assert view.content == Rect(-1948, 188, -289, 1121)
            assert result.page == 'map' and result.regions >= 3
            assert result.point is not None
            x, y = result.point
            # 区域选择样本的返回模板在 (92,23) 至 (140,80)，两种偏移下都只能点到同一模板。
            assert 92 <= (x + 1948) * 1920 / 1659 < 140
            assert 23 <= (y - 188) * 1080 / 933 < (y + 32 - 188) * 1080 / 933 < 80
        else:
            assert view == clipped_window
            assert result.page == 'daily' and result.resources == (74, 2400, 2) and result.final_mark


@pytest.mark.parametrize('failure', ['no_bands', 'too_short', 'fractional_edge'])
def test_clipped_map_refuses_unverified_frame_or_button(
    vision: BackgroundVision, test_context: TestContext, clipped_window: Viewport,
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from zzz_od.macos import background_vision

    view = clipped_window
    if failure == 'fractional_edge':
        # 高 630 点的地图上，返回模板上界为 23×630/1080≈13.42，逻辑点 13 已经落在图标上方。
        clipped_window = Viewport(
            23, Rect(-1240, 0, -120, 770), Rect(-1240, 64, -120, 770), 1920, 1080, 91, False, 32,
        )
        view = clipped_window.centered_panel()
        assert view is not None
    if failure == 'too_short':
        view = clipped_window.centered_panel()
        assert view is not None
        monkeypatch.setattr(
            background_vision.screen_utils, 'find_template_coord_in_area', Mock(return_value=MatchResult(1, 92, 23, 48, 24)),
        )
    image = test_context.load_screen('地图', '区域选择')
    with pytest.raises(Blocked, match='map_unconfirmed'):
        vision.read(Frame(image, view, 1), clipped_menu=clipped_window)


@pytest.mark.parametrize(('fault', 'reason'), [
    ('none', ''), ('off_row', 'daily_tab_unconfirmed'), ('duplicate', 'daily_tab_unconfirmed'),
    ('pay', 'manual_confirmation_required'), ('reward', 'reward_overlay'), ('login', 'session_unavailable'),
    ('multiple_titles', 'session_unavailable'), ('long_title', 'session_unavailable'),
    ('full_text', 'session_unavailable'), ('raw_title', 'session_unavailable'),
])
def test_clipped_tab_requires_visible_row_and_a_clear_reconstructed_panel(
    vision: BackgroundVision, clipped_window: Viewport, monkeypatch: pytest.MonkeyPatch, fault: str, reason: str,
) -> None:
    from zzz_od.macos import background_vision

    # 在模拟的其他标签上保持下层「日常」文字可见，冲突提示只在复原后的面板分辨率下命中。
    raw = np.full((1080, 1920, 3), 39, np.uint8)
    tab = MatchResult(1, 956, 124 if fault == 'off_row' else 160, 60, 38, data='日常')
    tabs = [MatchResult(1, 766, 160, 66, 40, data='目标'), tab]
    if fault == 'duplicate':
        tabs.append(tab)

    def words(image: np.ndarray, page: str, area: str) -> list[MatchResult]:
        if area == 'TAB列表':
            return tabs
        if fault in ('login', 'multiple_titles', 'long_title') and image is not raw and area == '点击进入游戏':
            label = '请点击进入游戏' if fault == 'long_title' else '点击进入游戏'
            return [MatchResult(1, 900, 885, 120, 30, data=label)] * (2 if fault == 'multiple_titles' else 1)
        return []

    def full_text(image: np.ndarray) -> list[MatchResult]:
        if fault == 'pay' and image is not raw:
            return [MatchResult(1, 710, 325, 83, 30, data='确认购买')]
        if (fault == 'full_text' and image is not raw) or (fault == 'raw_title' and image is raw):
            return [MatchResult(1, 900, 885, 120, 30, data='点击进入游戏')]
        return []

    def matches(_ctx: BackgroundVision, image: np.ndarray, page: str) -> bool:
        return page == '快捷手册-目标' or (fault == 'reward' and image is not raw and page == '打开游戏-月卡到账')

    monkeypatch.setattr(vision, '_words', words)
    monkeypatch.setattr(background_vision.screen_utils, 'is_target_screen', matches)
    monkeypatch.setattr(vision.ocr_service, 'get_ocr_result_list', full_text)
    world = Observation('world', can_open_book=True)
    daily = Observation('daily', resources=(74, 2400, 2))
    images = iter([np.zeros_like(raw), np.full_like(raw, 40), raw, raw, raw, raw])
    outcomes = iter([world, world, None, daily, daily, world])

    def read(frame: Frame) -> Observation:
        return next(outcomes) or vision.read(frame, clipped_menu=clipped_window)

    send = Mock()
    run = BackgroundRun(lambda: Frame(next(images), clipped_window, 1), read, send, Mock(), Mock())
    if reason:
        with pytest.raises(Blocked, match=reason):
            run.execute(Task.DAILY)
        assert [call.args[1:] for call in send.call_args_list] == [(Action.BOOK, None)]
    else:
        assert run.execute(Task.DAILY)['screen'] == 'world'
        assert [call.args[1:] for call in send.call_args_list] == [
            (Action.BOOK, None), (Action.DAILY, (-1097, 326)), (Action.BOOK, None),
        ]


@pytest.mark.parametrize('repeat', [True, False])
def test_fake_or_duplicate_map_names_cannot_authorize_return(
    vision: BackgroundVision, monkeypatch: pytest.MonkeyPatch, repeat: bool,
) -> None:
    from zzz_od.macos import background_vision

    rect = Rect(0, 0, 1920, 1080)
    name = next(iter(vision.map_service.area_name_map))
    hits = [Mock(data=name)] * 3 if repeat else [Mock(data=f'不存在的区域{n}') for n in range(3)]
    bottom = [Mock(data=n) for n in list(vision.map_service.area_name_map)[:4]]
    words = Mock(side_effect=lambda _im, page, area: {'主区域名称': hits, '传送点名称': bottom}.get(area, []))
    monkeypatch.setattr(vision, '_words', words)
    monkeypatch.setattr(background_vision.screen_utils, 'is_target_screen', lambda *_: False)
    monkeypatch.setattr(background_vision.screen_utils, 'find_template_coord_in_area', Mock())
    result = vision.read(Frame(np.zeros((1080, 1920, 3), np.uint8), Viewport(1, rect, rect, 1920, 1080, 1), 0))
    assert result.page == 'unknown'
    assert result.point is None
    assert any(call.args[1:] == ('地图', '主区域名称') for call in words.call_args_list)
    assert all(call.args[2] != '传送点名称' for call in words.call_args_list)


def test_missing_battery_value_is_not_zero() -> None:
    words = {}
    for x, value in [(160, '000/240'), (340, '2400'), (480, '0')]:
        hits = MatchResultList(only_best=False)
        hits.append(MatchResult(0.99, x, 20, 30, 20))
        words[value] = hits
    assert _resources(words) == (0, 2400, 0)
    assert _resources({('7400' if key == '2400' else key): hits for key, hits in words.items()}) is None
    del words['0']
    assert _resources(words) is None


@pytest.mark.parametrize('text', ['请先登录', '登录', '前方排队人数', '支付确认', '确认购买', '时长不足'])
def test_lobby_markers_cannot_override_interruption(
    vision: BackgroundVision, text: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import background_vision

    monkeypatch.setattr(background_vision.screen_utils, 'is_target_screen', lambda _, _im, p: p == '云绝区零-首页')
    monkeypatch.setattr(vision, '_words', Mock(return_value=[]))
    monkeypatch.setattr(vision.ocr_service, 'get_ocr_result_list', Mock(return_value=[Mock(data=text)]))
    rect = Rect(0, 0, 1920, 1080)
    with pytest.raises(Blocked, match='manual_confirmation_required'):
        vision._entry(Frame(np.zeros((5, 5, 3), np.uint8), Viewport(1, rect, rect, 1920, 1080, 1), 0), False)


def test_login_progress_does_not_authorize_a_click(
    vision: BackgroundVision, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import background_vision

    monkeypatch.setattr(background_vision.screen_utils, 'is_target_screen', lambda *_: False)
    rect = Rect(0, 0, 1920, 1080)
    frame = Frame(np.zeros((5, 5, 3), np.uint8), Viewport(1, rect, rect, 1920, 1080, 1), 0)
    monkeypatch.setattr(vision, '_words', Mock(return_value=[Mock(data='登录游戏服务器中')]))
    full = Mock(return_value=[Mock(data='登录游戏服务器中')])
    monkeypatch.setattr(vision.ocr_service, 'get_ocr_result_list', full)
    assert vision._entry(frame, False).point is None
    full.return_value = [Mock(data='正在排队')]
    with pytest.raises(Blocked, match='manual_confirmation_required'):
        vision.read(frame)
    monkeypatch.setattr(vision, '_words', Mock(return_value=[Mock(data='点击进入游戏')]))
    full.return_value = [Mock(data='登录成功'), Mock(data='点击进入游戏')]
    assert vision.read(frame).page == 'loading'
    monkeypatch.setattr(vision.ocr_service, 'get_ocr_result_list', Mock(return_value=[Mock(data='确认')]))
    with pytest.raises(Blocked, match='manual_confirmation_required'):
        vision._entry(frame, False)


def test_monthly_overlay_takes_precedence_over_world(vision: BackgroundVision, monkeypatch: pytest.MonkeyPatch) -> None:
    from zzz_od.macos import background_vision

    monkeypatch.setattr(
        background_vision.screen_utils, 'is_target_screen',
        lambda _ctx, _im, page: page in ('打开游戏-月卡到账', '大世界-普通'),
    )
    rect = Rect(0, 0, 1920, 1080)
    with pytest.raises(Blocked, match='reward_overlay'):
        vision.read(Frame(np.zeros((5, 5, 3), np.uint8), Viewport(1, rect, rect, 1920, 1080, 1), 0))


def test_payment_prompt_cannot_expose_underlying_world(
    vision: BackgroundVision, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import background_vision

    monkeypatch.setattr(background_vision.screen_utils, 'is_target_screen', lambda _, _im, p: p == '大世界-普通')
    monkeypatch.setattr(vision, '_words', Mock(return_value=[]))
    monkeypatch.setattr(vision.ocr_service, 'get_ocr_result_list', Mock(return_value=[Mock(data='支付')]))
    rect = Rect(0, 0, 1920, 1080)
    with pytest.raises(Blocked, match='manual_confirmation_required'):
        vision.read(Frame(np.zeros((5, 5, 3), np.uint8), Viewport(1, rect, rect, 1920, 1080, 1), 0))
