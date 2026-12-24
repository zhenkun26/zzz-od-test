"""后台只读流程的输入边界。用连续 sRGB 帧和可观测动作替换设备。"""

import itertools
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from zzz_od.macos.background import (
    Action,
    BackgroundRun,
    Blocked,
    Frame,
    Observation,
    Task,
)

WORLD = Observation('world', can_open_book=True, can_open_map=True)
DAILY = Observation('daily', resources=(0, 123, 4), final_mark=True)
MAP = Observation('map', regions=3, point=(95, 50))


def _driver(steps: list[Observation], *, frozen: bool = False) -> tuple[BackgroundRun, Mock]:
    frame_numbers = itertools.count()
    view = SimpleNamespace(window_id=41)

    def capture() -> Frame:
        n = next(frame_numbers)
        return Frame(np.full((80, 90, 3), 0 if frozen else n * 20, np.uint8), view, float(n))

    send = Mock()
    run = BackgroundRun(capture, Mock(side_effect=steps), send, Mock(), Mock())
    return run, send


def test_daily_switch_reads_twice_and_returns_to_world() -> None:
    book = Observation('handbook', point=(220, 80))
    run, send = _driver([WORLD, WORLD, Observation('unknown'), book, DAILY, DAILY, WORLD])
    result = run.execute(Task.DAILY)
    assert result == {
        'screen': 'world', 'charge': 0, 'reserve_charge': 123, 'ether_batteries': 4,
        'last_activity_mark': 'observed',
    }
    assert [call.args[1:] for call in send.call_args_list] == [
        (Action.BOOK, None), (Action.DAILY, book.point), (Action.BOOK, None),
    ]


def test_map_requires_verified_return_and_never_replays_click() -> None:
    run, send = _driver([WORLD, WORLD, MAP, *([MAP] * 6)])
    with pytest.raises(Blocked, match='transition_unconfirmed'):
        run.execute(Task.MAP)
    assert [c.args[1:] for c in send.call_args_list] == [(Action.MAP, None), (Action.BACK, MAP.point)]


def test_frozen_world_does_not_authorize_first_input() -> None:
    run, send = _driver([WORLD] * 6, frozen=True)
    with pytest.raises(Blocked, match='no_visual_change'):
        run.execute(Task.DAILY)
    send.assert_not_called()


@pytest.mark.parametrize('page', ['idle', 'lobby', 'login', 'unknown', 'map'])
def test_status_and_ordinary_commands_leave_unready_session_untouched(page: str) -> None:
    run, send = _driver([Observation(page)] * 2)
    assert run.execute(Task.STATUS)['screen'] == page
    with pytest.raises(Blocked, match='world_required'):
        run.execute(Task.DAILY)
    send.assert_not_called()


@pytest.mark.parametrize('changed', [Observation('idle'), Observation('daily', resources=(1, 123, 4))])
def test_session_or_readout_change_stops_without_guessing(changed: Observation) -> None:
    run, send = _driver([WORLD, WORLD, DAILY, changed])
    with pytest.raises(Blocked):
        run.execute(Task.DAILY)
    send.assert_called_once()


def test_opt_in_recovers_once_before_the_map_check() -> None:
    idle, home = Observation('idle'), Observation('lobby')
    title = Observation('login', point=(250, 610))
    run, send = _driver([idle, idle, home, home, Observation('unknown'), title, title, WORLD, WORLD, MAP, WORLD])
    assert run.execute(Task.MAP, reconnect=True) == {'visible_regions': 3, 'screen': 'world'}
    assert [call.args[1] for call in send.call_args_list] == [
        Action.DISMISS_IDLE, Action.START, Action.ENTER, Action.MAP, Action.BACK,
    ]
    assert run.reconnected


def test_opt_in_never_restarts_after_task_input() -> None:
    run, send = _driver([WORLD, WORLD, Observation('idle')])
    with pytest.raises(Blocked, match='session_unavailable'):
        run.execute(Task.DAILY, reconnect=True)
    send.assert_called_once()
    assert send.call_args.args[1] == Action.BOOK


def test_stuck_title_cannot_resubmit_enter_or_start() -> None:
    title = Observation('login', point=(250, 610))
    run, send = _driver([Observation('lobby')] * 2 + [title] * 3 + [Observation('idle')])
    with pytest.raises(Blocked, match='unexpected_session'):
        run.execute(Task.MAP, reconnect=True)
    assert [call.args[1] for call in send.call_args_list] == [Action.START, Action.ENTER]


TELEPORT = Observation('teleport', point=(504, 330))
BAKER = Observation('baker')
CLAIMED = Observation('already_claimed', point=(60, 40))


def _signin(steps: list[Observation], *, returns: bool = True) -> tuple[BackgroundRun, Mock]:
    counter = itertools.count()
    view = SimpleNamespace(window_id=9)

    def capture() -> Frame:
        n = next(counter)
        return Frame(np.full((90, 100, 3), (n * 21) % 256, np.uint8), view, float(n))

    idle, lobby = Observation('idle'), Observation('lobby')
    end = [WORLD] if returns else [Observation('unknown')] * 6
    read = Mock(side_effect=[idle, idle, lobby, lobby, WORLD, WORLD, *end])
    send = Mock()
    run = BackgroundRun(capture, read, send, Mock(), Mock(), read_signin=Mock(side_effect=steps))
    return run, send


def test_signin_has_one_reconnect_and_uses_latest_confirmed_click_target() -> None:
    shifted = Observation('teleport', point=(510, 324))
    run, send = _signin([MAP, MAP, MAP, MAP, TELEPORT, shifted, Observation('loading'), BAKER, BAKER, CLAIMED, CLAIMED])
    assert run.execute(Task.SIGNIN, reconnect=True) == {
        'signin': 'already_claimed', 'screen': 'world', 'reward_claimed': False,
    }
    assert run.reconnected
    assert [c.args[1:] for c in send.call_args_list] == [
        (Action.DISMISS_IDLE, None), (Action.START, None), (Action.MAP, None),
        (Action.DISTRICT, MAP.point), (Action.BAKERY, MAP.point), (Action.TELEPORT, shifted.point),
        (Action.INTERACT, None), (Action.LEAVE, CLAIMED.point),
    ]


@pytest.mark.parametrize('unexpected', [
    MAP, Observation('unknown'), Observation('idle'), Observation('teleport'),
    Observation('teleport', point=(511, 330)),
])
def test_teleport_cannot_recover_after_conflicting_evidence(unexpected: Observation) -> None:
    run, send = _signin([MAP, MAP, MAP, MAP, TELEPORT, unexpected, TELEPORT, TELEPORT])
    with pytest.raises(Blocked):
        run.execute(Task.SIGNIN, reconnect=True)
    assert [c.args[1] for c in send.call_args_list] == [
        Action.DISMISS_IDLE, Action.START, Action.MAP, Action.DISTRICT, Action.BAKERY,
    ]


@pytest.mark.parametrize('fault', ['timestamp', 'same_image', 'view'])
def test_cannot_authorize_teleport_with_reused_or_changed_frame(fault: str) -> None:
    views = [SimpleNamespace(window_id=i) for i in (1, 2)]
    frames = [Frame(np.full((60, 60, 3), n * 18, np.uint8), views[0], n) for n in range(8)]
    prev, last = frames[-2:]
    frames[-1] = Frame(
        prev.image if fault == 'same_image' else last.image,
        views[1] if fault == 'view' else last.view,
        prev.started if fault == 'timestamp' else last.started,
    )
    send = Mock()
    run = BackgroundRun(
        Mock(side_effect=frames), Mock(return_value=WORLD), send, Mock(), Mock(),
        read_signin=Mock(side_effect=[MAP, MAP, MAP, MAP, TELEPORT, TELEPORT]),
    )
    with pytest.raises(Blocked, match='source_changed'):
        run.execute(Task.SIGNIN)
    assert [c.args[1] for c in send.call_args_list] == [Action.MAP, Action.DISTRICT, Action.BAKERY]


def test_signin_needs_the_baker_and_a_verified_return() -> None:
    route = [MAP, MAP, MAP, MAP, TELEPORT, TELEPORT]
    run, send = _signin([*route, WORLD])
    with pytest.raises(Blocked, match='interact_baker_unconfirmed'):
        run.execute(Task.SIGNIN, reconnect=True)
    assert send.call_args.args[1] == Action.TELEPORT
    run, send = _signin([*route, BAKER, BAKER, CLAIMED, CLAIMED], returns=False)
    with pytest.raises(Blocked, match='transition_unconfirmed'):
        run.execute(Task.SIGNIN, reconnect=True)
    assert [c.args[1] for c in send.call_args_list].count(Action.LEAVE) == 1


def test_unconfigured_signin_cannot_even_reconnect() -> None:
    run, send = _driver([Observation('idle')])
    with pytest.raises(Blocked, match='signin_unavailable'):
        run.execute(Task.SIGNIN, reconnect=True)
    send.assert_not_called()


def test_store_cannot_fall_back_to_another_route_or_reconnect() -> None:
    unused = Mock(side_effect=AssertionError('must stop before the first capture'))
    run = BackgroundRun(unused, unused, unused, unused, unused, read_signin=unused)
    with pytest.raises(Blocked, match='random_play_unavailable'):
        run.execute(Task.RANDOM_PLAY)
    replay = BackgroundRun(unused, unused, unused, unused, unused, read_random_play=unused)
    with pytest.raises(Blocked, match='replay_no_reconnect'):
        replay.execute(Task.RANDOM_PLAY, reconnect=True)
    unused.assert_not_called()


def test_store_rejects_out_of_order_world_before_opening_map() -> None:
    view = SimpleNamespace(window_id=9)
    capture = Mock(side_effect=[
        Frame(np.zeros((80, 90, 3), np.uint8), view, 1.0),
        Frame(np.full((80, 90, 3), 80, np.uint8), view, 0.9),
    ])
    send = Mock()
    run = BackgroundRun(capture, Mock(return_value=WORLD), send, Mock(), Mock(), read_random_play=Mock())
    with pytest.raises(Blocked, match='source_changed'):
        run.execute(Task.RANDOM_PLAY)
    send.assert_not_called()


@pytest.mark.parametrize(('fault', 'expected_last'), [
    ('wrong_district', Action.DISTRICT),
    ('lost_arrival', Action.TELEPORT),
    ('business_changed', Action.VIEW_BUSINESS),
    ('no_return', Action.LEAVE_STORE),
])
def test_store_stops_at_the_last_confirmed_step(fault: str, expected_last: Action) -> None:
    clerk = Observation('video_store')
    dialog = Observation('business_dialog', point=(120, 70))
    business = Observation('already_open', point=(30, 25))
    steps = [MAP, MAP, MAP, MAP, TELEPORT, TELEPORT, clerk, clerk, dialog, dialog, business, business]
    if fault == 'wrong_district':
        steps[3] = Observation('map', point=(310, 125), regions=4)
    elif fault == 'lost_arrival':
        steps[7] = WORLD
    elif fault == 'business_changed':
        steps[11] = Observation('unknown')
    frames = itertools.count()

    def capture() -> Frame:
        n = next(frames)
        return Frame(np.full((80, 90, 3), n * 10, np.uint8), SimpleNamespace(window_id=4), float(n))

    send = Mock()
    run = BackgroundRun(
        capture, Mock(side_effect=[WORLD, WORLD, *([Observation('unknown')] * 6)]),
        send, Mock(), Mock(), read_random_play=Mock(side_effect=steps),
    )
    with pytest.raises(Blocked):
        run.execute(Task.RANDOM_PLAY)
    posted = [call.args[1] for call in send.call_args_list]
    assert posted[-1] == expected_last and len(set(posted)) == len(posted)
