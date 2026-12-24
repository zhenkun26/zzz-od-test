"""录像店离线验收。以配套画面为输入，校验动作落点和回放与实机的边界。"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from test.conftest import TestContext

from zzz_od.macos.background import Action, Blocked, Frame
from zzz_od.macos.background_vision import BackgroundVision

if TYPE_CHECKING:
    from cv2.typing import MatLike

if sys.platform != 'darwin':
    pytest.skip('Mac 后台回放', allow_module_level=True)

from zzz_od.macos import background_input
from zzz_od.macos.background_replay import StoreReplay, replay_random_play


def test_replay_uses_only_the_expected_controls_and_local_images(
    test_context: TestContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = Mock(side_effect=AssertionError('replay must be local'))
    for name in ('CloudWindow', 'BackgroundInput', 'run_background', 'CloudAccess'):
        monkeypatch.setattr(background_input, name, forbidden)
    monkeypatch.setattr(background_input.cg, 'CGEventPostToPid', forbidden)
    monkeypatch.setattr(background_input.ax, 'AXUIElementPerformAction', forbidden)
    monkeypatch.setattr(test_context.ocr, 'cleanup', Mock())
    load = Mock(wraps=test_context.load_screen)
    hits: dict[Action, tuple[int, int] | None] = {}
    send = StoreReplay.send

    def record(device: StoreReplay, frame: Frame, action: Action, point: tuple[int, int] | None) -> None:
        send(device, frame, action, point)
        hits[action] = point

    monkeypatch.setattr(StoreReplay, 'send', record)
    result = replay_random_play(load, lambda: BackgroundVision(test_context.ocr))
    assert result['mode'] == 'replay' and result['status'] == 'replayed'
    assert result['input_pairs'] == 0 and 'business' not in result and 'game_activation_observed' not in result
    simulation = result['simulation']
    assert simulation['business'] == 'already_open' and simulation['screen'] == 'world'
    assert 'store_arrival' in simulation['simulated'] and 'world_return' in simulation['simulated']
    assert simulation['actions'] == [
        'open_map', 'select_district', 'select_video_store', 'confirm_teleport',
        'interact_video_clerk', 'view_business', 'leave_video_store',
    ]
    assert hits[Action.MAP] is None and hits[Action.TALK_TO_CLERK] is None
    # 用存档中各控件的独立范围反查，不能点入同名异区、下一行选项或经营设置。
    for action, x1, y1, x2, y2 in (
        (Action.DISTRICT, 20, 390, 630, 640),
        (Action.VIDEO_STORE, 970, 945, 1240, 1055),
        (Action.TELEPORT, 1024, 602, 1212, 650),
        (Action.VIEW_BUSINESS, 1480, 640, 1620, 696),
        (Action.LEAVE_STORE, 82, 22, 150, 78),
    ):
        x, y = hits[action]
        assert x1 <= x < x2 and y1 <= y < y2
    assert len({call.args for call in load.call_args_list}) == load.call_count
    forbidden.assert_not_called()


@pytest.mark.parametrize('failure', ['missing_model', 'lost_model', 'missing_file', 'closed'])
def test_replay_stops_without_live_recovery(
    test_context: TestContext, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from one_dragon.base.web.common_downloader import CommonDownloader
    from one_dragon.base.web.zip_downloader import ZipDownloader

    forbidden = Mock(side_effect=AssertionError('no download or fallback'))
    monkeypatch.setattr(CommonDownloader, 'download', forbidden)
    monkeypatch.setattr(ZipDownloader, 'download', forbidden)
    monkeypatch.setattr(background_input, 'run_background', forbidden)
    monkeypatch.setattr(test_context.ocr, 'cleanup', Mock())
    if failure in ('missing_model', 'lost_model'):
        checks = iter([True, False] if failure == 'lost_model' else [False])
        monkeypatch.setattr(CommonDownloader, 'is_file_existed', lambda _: next(checks))
        result = replay_random_play(forbidden, BackgroundVision.local)
        reason = 'ocr_unavailable'
    else:
        def load(screen: str, state: str) -> MatLike | None:
            if failure == 'missing_file':
                return None
            if state == '经营状况':
                state = '经营状况-未营业'
            return test_context.load_screen(screen, state)

        result = replay_random_play(load, lambda: BackgroundVision(test_context.ocr))
        reason = 'replay_fixture_unavailable' if failure == 'missing_file' else 'business_intervention_required'
    assert result['mode'] == 'replay' and result['status'] == 'blocked'
    assert result['reason'] == reason and result['input_pairs'] == 0
    simulation = result['simulation']
    assert 'business' not in simulation and 'leave_video_store' not in simulation['actions']
    if failure == 'closed':
        assert simulation['actions'][-1] == 'view_business'
    else:
        assert not simulation['actions']
    forbidden.assert_not_called()


def test_repeated_observation_and_wrong_action_do_not_advance_replay(test_context: TestContext) -> None:
    device = StoreReplay(test_context.load_screen, test_context.screen_loader.get_area)
    old, current = device.capture(), device.capture()
    with pytest.raises(Blocked, match='stale_frame'):
        device.send(old, Action.MAP, None)
    with pytest.raises(Blocked, match='replay_unexpected_action'):
        device.send(current, Action.TALK_TO_CLERK, None)
    assert not device.at_store(current)
    device.send(current, Action.MAP, None)
    with pytest.raises(Blocked, match='stale_frame'):
        device.send(current, Action.MAP, None)


def test_expected_action_over_decline_does_not_open_business_tab(test_context: TestContext) -> None:
    device = StoreReplay(test_context.load_screen, test_context.screen_loader.get_area)
    for action, point in (
        (Action.MAP, None), (Action.DISTRICT, (320, 510)), (Action.VIDEO_STORE, (1112, 1000)),
        (Action.TELEPORT, (1129, 626)), (Action.TALK_TO_CLERK, None),
    ):
        device.send(device.capture(), action, point)
    dialog = device.capture()
    with pytest.raises(Blocked, match='replay_unexpected_target'):
        device.send(dialog, Action.VIEW_BUSINESS, (1527, 744))
    device.send(dialog, Action.VIEW_BUSINESS, (1549, 665))
