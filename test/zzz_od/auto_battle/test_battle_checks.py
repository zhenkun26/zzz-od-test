"""以事件固定线程交错，既不连接游戏也不使用真实模型。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.conditional_operation.state_recorder import StateRecord
from zzz_od.auto_battle.auto_battle_context import AutoBattleContext
from zzz_od.auto_battle.auto_battle_state import BattleStateEnum
from zzz_od.auto_battle.battle_checks import BattleChecks


def test_each_channel_keeps_only_the_newest_waiting_frame() -> None:
    started, resume, other = Event(), Event(), Event()
    times: list[int] = []

    def check(frame: int) -> None:
        times.append(frame)
        started.set()
        assert resume.wait(2)

    with ThreadPoolExecutor(2) as pool:
        checks = BattleChecks(pool)
        checks.enter('combat')
        checks.post('agents', check, 1)
        try:
            assert started.wait(1)
            for frame in range(2, 101):
                checks.post('agents', check, frame)
            checks.post('targets', other.set)
            assert other.wait(1)
            with pytest.raises(TimeoutError):
                checks.wait(0)
        finally:
            resume.set()
        checks.wait(1)
        assert times == [1, 100]


def _context() -> AutoBattleContext:
    ctx = SimpleNamespace(mac_native_battle=True, controller=None)
    battle = AutoBattleContext(ctx)
    ctx.auto_battle_context = battle
    battle.area_btn_normal = battle.area_btn_ultimate = Mock()
    battle.dodge_context = Mock()
    battle.agent_context = Mock()
    battle.target_context = Mock()
    battle.check_quick_assist = Mock()
    battle.check_switch_backup = Mock()
    battle.check_btn_ban = Mock(return_value={})
    return battle


def test_outdated_chain_and_end_results_cannot_survive_return_to_combat() -> None:
    battle = _context()
    started, release = Event(), Event()
    screen = np.zeros((1, 1, 3), np.uint8)
    state = BattleStateEnum.STATUS_CHAIN_READY.value

    def slow_chain(_rgb: np.ndarray, timestamp: float) -> None:
        started.set()
        assert release.wait(2)
        battle.state_record_service.update_state(StateRecord(state, timestamp))
        battle._publish_battle_end('过期结算')

    battle.check_chain_attack = slow_chain
    battle.is_normal_attack_btn_available = Mock(side_effect=[False, True])
    try:
        assert not battle.check_battle_state(screen, 10)
        assert started.wait(1)
        assert battle.check_battle_state(screen, 11)
    finally:
        release.set()
    battle._checks.wait()
    assert battle.state_record_service.get_state_recorder(state).last_record_time == -1
    assert battle.last_check_end_result is None
    battle.dodge_context.check_dodge_flash.assert_called_once()


@pytest.mark.parametrize('phase', ['sealed', 'cancel'])
def test_inflight_inference_cannot_publish_after_revocation(phase: str) -> None:
    battle = _context()
    state = '自定义-旧闪避'
    screen = np.zeros((1, 1, 3), np.uint8)
    started, release = Event(), Event()

    def delayed(_rgb: np.ndarray, stamp: float, _audio: object) -> None:
        started.set()
        assert release.wait(2)
        battle.state_record_service.update_state(StateRecord(state, stamp))

    battle.is_normal_attack_btn_available = Mock(return_value=True)
    battle.dodge_context.check_dodge_flash.side_effect = delayed
    try:
        assert battle.check_battle_state(screen, 10)
        assert started.wait(1)
        assert battle.check_battle_state(screen, 11)
        if phase == 'sealed':
            battle.check_btn_ban.return_value = {BattleStateEnum.STATUS_ULTIMATE_BAN.value: True}
            assert battle.check_battle_state(screen, 12)
        else:
            battle._checks.cancel()
    finally:
        release.set()
    battle._checks.wait()
    assert battle.state_record_service.get_state_recorder(state).last_record_time == -1
    battle.dodge_context.check_dodge_flash.assert_called_once()


def test_sync_waits_for_chain_bar_and_target_cannot_outlive_parent() -> None:
    ctx = SimpleNamespace(mac_native_battle=True)
    battle = AutoBattleContext(ctx)
    ctx.auto_battle_context = battle
    frame = np.zeros((1, 1, 3), np.uint8)
    rect = SimpleNamespace(x1=0, x2=1, y1=0, y2=1)
    battle.area_chain_1 = battle.area_chain_2 = SimpleNamespace(rect=rect)
    battle.area_btn_normal = battle.area_btn_ultimate = Mock()
    battle.check_btn_ban = Mock(return_value={})
    battle.is_normal_attack_btn_available = Mock(return_value=False)
    battle._match_chain_agent_in = Mock(return_value=None)
    started, release = Event(), Event()

    def slow(*_args: object) -> tuple[None, list[object]]:
        started.set()
        assert release.wait(2)
        return None, []

    battle._check_chain_bar = Mock(side_effect=slow)
    with ThreadPoolExecutor(1) as pool:
        check = pool.submit(battle.check_battle_state, frame, 10, sync=True)
        try:
            assert started.wait(1)
            assert not check.done()
        finally:
            release.set()
        assert not check.result(1)
    started.clear()
    release.clear()
    targets = battle.target_context
    targets.tasks = [SimpleNamespace(task_id='boss', is_async=True)]
    targets._current_intervals = {'boss': 1}
    targets._last_check_times = {'boss': 0}
    targets.checker.run_task = slow
    battle._checks.enter('combat')
    battle._checks.post('target', targets.run_all_checks, frame, 10)
    try:
        assert started.wait(1)
        battle._checks.cancel()
        with pytest.raises(TimeoutError):
            battle._checks.wait(0)
    finally:
        release.set()
    battle._checks.wait(1)


def test_late_distance_and_target_timing_are_not_committed_to_new_phase() -> None:
    ctx = SimpleNamespace(mac_native_battle=True, project_config=SimpleNamespace(screen_standard_width=1920))
    battle = AutoBattleContext(ctx)
    ctx.auto_battle_context = battle
    battle._check_distance_area = Mock()
    battle.with_distance_times = 4
    battle.last_check_distance = 15
    targets = battle.target_context
    targets.tasks = [SimpleNamespace(
        task_id='boss', is_async=True, interval=1,
        dynamic_interval_config={'state_to_watch': 'marked', 'interval_if_state': 90},
    )]
    targets.reset_checks()
    reading, matching, finish = Event(), Event(), Event()

    def distance(**_kwargs: object) -> list[SimpleNamespace]:
        reading.set()
        assert finish.wait(2)
        return [SimpleNamespace(data='20m', confidence=1.0, x=0, y=0, w=30, h=8)]

    def target(*_args: object) -> tuple[None, list[tuple[str, bool]]]:
        matching.set()
        assert finish.wait(2)
        return None, [('marked', True)]

    targets.checker.run_task = target
    ctx.ocr_service = SimpleNamespace(get_ocr_result_list=distance)
    checks = battle._checks
    checks.enter('combat')
    rgb = np.ones((1, 1, 3), np.uint8)
    checks.post('distance', battle.check_battle_distance, rgb, inference=True)
    checks.post('target', targets.run_all_checks, rgb, 33)
    try:
        assert reading.wait(1) and matching.wait(1)
        checks.enter('sealed')
    finally:
        finish.set()
    checks.wait()
    assert battle.with_distance_times == 4 and battle.last_check_distance == 15
    assert targets._current_intervals['boss'] == 1


def test_new_battle_resets_target_cooldown_and_records_outside_strategy() -> None:
    battle = AutoBattleContext(SimpleNamespace(mac_native_battle=True))
    battle.dodge_context = Mock()
    battle.auto_op = Mock(usage_states=set())
    target = battle.target_context
    task = target.tasks[0]
    target._current_intervals[task.task_id] = 999
    target._last_check_times[task.task_id] = 321
    target.checker._preferred_state[task.task_id] = 'old'
    battle.agent_context._last_ultimate_time = 320
    record = battle.state_record_service.get_state_recorder('连携技-1-安比')
    record.update_state_record(StateRecord('连携技-1-安比', 320))
    battle.init_battle_context()
    battle.clear_all_states()
    assert target._current_intervals[task.task_id] == task.interval
    assert target._last_check_times[task.task_id] == 0
    assert not target.checker._preferred_state
    assert battle.agent_context._last_ultimate_time == 0
    assert record.last_record_time == -1
