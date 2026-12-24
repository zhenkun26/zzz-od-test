"""用替身设备贯穿 Mac 运行代次、画面确认、条件执行、按键所有权与暂停。"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread, current_thread, local
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.conditional_operation.execution_info import ExecutionInfo
from one_dragon.base.conditional_operation.loader import ConditionalOperatorLoader
from one_dragon.base.conditional_operation.operation_def import OperationDef
from one_dragon.base.controller.controller_base import ControllerBase
from zzz_od.auto_battle.atomic_op.btn_common import AtomicBtnCommon
from zzz_od.auto_battle.auto_battle_context import AutoBattleContext
from zzz_od.auto_battle.auto_battle_operator import AutoBattleOperator
from zzz_od.auto_battle.auto_battle_state import BattleStateEnum
from zzz_od.auto_battle.battle_checks import BattleChecks

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

if sys.platform != 'darwin':
    pytest.skip('需要 Mac 原生控制器类型，设备均使用替身', allow_module_level=True)

from zzz_od.controller.zzz_pc_controller import ZPcController
from zzz_od.macos.battle_input import BattleLane
from zzz_od.macos.controller import MacButtons
from zzz_od.macos.input_gate import InputGate, InputUnavailable, ReleaseUnconfirmed
from zzz_od.macos.window import Viewport


class _Device:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.workers: set[Thread] = set()
        self.down: Event = Event()
        self.up: Event = Event()

    def press(self, key: str) -> None:
        self.events.append(('down', key))
        self.workers.add(current_thread())
        self.down.set()

    def release(self, key: str) -> None:
        self.events.append(('up', key))
        self.workers.add(current_thread())
        self.up.set()


@pytest.fixture
def driver(viewport: Viewport) -> Iterator[ZPcController]:
    # 绕过 pynput 的构造，不读取任何真实键鼠状态。
    ctrl = object.__new__(ZPcController)
    ControllerBase.__init__(ctrl)
    buttons = object.__new__(MacButtons)
    buttons.gate = InputGate()
    buttons._owners = {}
    buttons._explicit = local()
    buttons._on_reset = ctrl._on_input_reset
    buttons._code = lambda key: (False, key)
    buttons.keyboard = _Device()
    buttons.mouse = Mock()
    buttons.key_press_time = 0
    buttons.window = Mock()
    buttons.window.layout.return_value = viewport
    buttons.window.capture.side_effect = lambda: np.full((1080, 1920, 3), 86, np.uint8)
    buttons.window.published_frame.return_value = (9, viewport, viewport, monotonic() + 60)
    ctrl.btn_controller = buttons
    ctrl.action_keys = {'normal_attack': 'a', 'lock': 'l', 'switch_next': 'n'}
    ctrl.game_win = buttons.window
    buttons.gate.worker = current_thread()
    buttons.resume()
    try:
        yield ctrl
    finally:
        if not buttons.gate.faulted:
            buttons.shutdown()
        buttons.window.active.assert_not_called()
        buttons.window.input_view.assert_not_called()
        assert not buttons.mouse.mock_calls


@pytest.fixture
def lane(driver: ZPcController) -> Iterator[BattleLane]:
    _, frame = driver.screenshot()
    with ThreadPoolExecutor(1) as pool:
        checks = BattleChecks(pool)
        checks.enter('combat')
        instance = BattleLane(driver.btn_controller, driver.battle_target(frame), checks.current, 1)
        try:
            yield instance
        finally:
            instance.close()


def test_only_authentic_worker_frame_can_transfer_device(driver: ZPcController) -> None:
    _, frame = driver.screenshot()
    with pytest.raises(InputUnavailable):
        driver.battle_target(frame.copy())
    with ThreadPoolExecutor(1) as pool, pytest.raises(InputUnavailable):
        pool.submit(driver.battle_target, frame).result(1)
    driver.btn_controller.suspend()
    driver.btn_controller.resume()
    with pytest.raises(InputUnavailable):
        driver.battle_target(frame)
    _, current = driver.screenshot()
    driver.game_win.layout.return_value = None
    with pytest.raises(InputUnavailable):
        driver.battle_target(current)


def test_same_key_interrupt_cannot_release_new_owner(driver: ZPcController, lane: BattleLane) -> None:
    buttons = driver.btn_controller
    device = buttons.keyboard
    with pytest.raises(InputUnavailable):
        buttons.tap('a')
    old, new = Event(), Event()
    assert lane.execute(lambda: buttons.press('a'), old)
    lane.interrupt(old)
    assert lane.execute(lambda: buttons.press('a'), new)
    lane.interrupt(old)
    assert not lane.execute(lambda: buttons.release('a'), old)
    assert lane.execute(lambda: buttons.release('a'), new)
    assert device.events == [('down', 'a'), ('up', 'a')] * 2
    assert len(device.workers) == 1 and current_thread() not in device.workers


def test_interrupted_timed_action_skips_the_rest_and_can_be_reused(driver: ZPcController, lane: BattleLane) -> None:
    device = driver.btn_controller.keyboard
    op = AtomicBtnCommon(driver, OperationDef({'op_name': '按键-普通攻击', 'way': '按下', 'press': 60}))
    executor = lane.executor([op, op], 1)
    result = executor.run_async()
    assert device.down.wait(1)
    assert not executor.stop()
    assert not result.result(1)
    assert device.events == [('down', 'a'), ('up', 'a')]
    op.press_time = 0
    assert lane.executor([op], 2).run_async().result(1)
    assert device.events == [('down', 'a'), ('up', 'a')] * 2


def test_focus_loss_revokes_every_pending_action(driver: ZPcController, lane: BattleLane) -> None:
    buttons = driver.btn_controller
    assert lane.execute(lambda: buttons.press('a'))
    driver.game_win.layout.return_value = None
    assert not lane.execute(lambda: buttons.tap('l'), periodic=True)
    assert not lane.execute(lambda: buttons.tap('a'))
    assert buttons.keyboard.events == [('down', 'a'), ('up', 'a')]
    assert not buttons.has_held_inputs


def test_release_failure_latches_fault(driver: ZPcController, lane: BattleLane) -> None:
    buttons = driver.btn_controller
    buttons.keyboard.release = Mock(side_effect=[OSError(), None])
    with pytest.raises(ReleaseUnconfirmed):
        lane.execute(lambda: buttons.tap('a'))
    assert buttons.faulted and not lane.ready()
    with pytest.raises(ReleaseUnconfirmed):
        buttons.resume()


@pytest.fixture
def scripted(
    driver: ZPcController, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[AutoBattleContext]:
    monkeypatch.setattr(ConditionalOperatorLoader, 'get_yaml_file_path', lambda **_kw: str(tmp_path))
    ctx = SimpleNamespace(controller=driver, mac_native_battle=True, debug_trace_bus=Mock(enabled=False))
    battle = AutoBattleContext(ctx)
    ctx.auto_battle_context = battle
    battle.dodge_context = Mock()
    battle.agent_context = Mock()
    battle.target_context = Mock()
    battle.check_quick_assist = battle.check_switch_backup = Mock()
    battle.area_btn_normal = battle.area_btn_ultimate = Mock()
    battle.check_btn_ban = Mock(return_value={})
    battle.is_normal_attack_btn_available = Mock(return_value=True)
    operator = AutoBattleOperator(battle, 'test', 'test')
    operator._inited = True
    operator.auto_lock_interval = operator.auto_turn_interval = 0
    button = AtomicBtnCommon(battle, OperationDef({'op_name': '按键-普通攻击'}))
    scene = Mock(interval_seconds=0, priority=1, usage_states=set())
    scene.match_execution.side_effect = lambda _stamp: ExecutionInfo([button])
    operator.trigger_2_scene[BattleStateEnum.STATUS_NORMAL_ATTACK_READY.value] = scene
    battle.state_record_service.register_operator(operator)
    battle.auto_op = operator
    try:
        yield battle
    finally:
        battle.stop_auto_battle()
        operator.dispose()
    assert driver.gate.battle is None


def test_automatic_scene_runs_only_after_fresh_frame_and_rearms_after_resume(
    driver: ZPcController, scripted: AutoBattleContext,
) -> None:
    battle = scripted
    operator = battle.auto_op
    buttons = driver.btn_controller
    device = buttons.keyboard
    battle.start_auto_battle()
    assert not device.events and not operator.is_running
    stamp, rgb = driver.screenshot()
    assert battle.check_battle_state(rgb, stamp, sync=True)
    assert device.up.wait(1)
    device.up.clear()
    buttons.suspend()
    assert not battle.check_battle_state(rgb, stamp)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(battle.stop_auto_battle).result(2)
        buttons.resume()
        pool.submit(battle.resume_auto_battle).result(2)
        pool.submit(battle.start_auto_battle).result(2)
    assert not operator.is_running
    assert not battle.check_battle_state(rgb, stamp)
    stamp, rgb = driver.screenshot()
    assert battle.check_battle_state(rgb, stamp, sync=True)
    assert device.up.wait(1)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(battle.start_auto_battle).result(2)
        assert not pool.submit(battle.check_battle_state, rgb, stamp).result(2)
        assert not pool.submit(battle.check_battle_state, None, stamp).result(2)
    assert operator.is_running and battle.mac_battle.lane.ready()
    assert device.events == [('down', 'a'), ('up', 'a')] * 2
    assert current_thread() not in device.workers


def test_sealed_and_noncombat_frames_revoke_commands_and_limit_chain_to_confirmed_frame(
    driver: ZPcController, lane: BattleLane,
) -> None:
    checks = lane._evidence.checks
    buttons = driver.btn_controller
    assert lane.execute(lambda: buttons.press('a'))
    old = lane.executor([AtomicBtnCommon(driver, OperationDef({'op_name': '按键-普通攻击'}))], 1)
    checks.enter('sealed')
    _, frame = driver.screenshot()
    assert lane.observe(driver.battle_target(frame), checks.current, 2)
    assert not lane.execute(lambda: buttons.tap('l'), periodic=True)
    old.run_async().result(1)
    # 切入封招时清理前一分支持键，旧任务即使此时才开始，也不应落到本分支。
    assert buttons.keyboard.up.wait(1)
    assert buttons.keyboard.events == [('down', 'a'), ('up', 'a')]
    checks.enter('other')
    _, frame = driver.screenshot()
    lane.observe(driver.battle_target(frame), checks.current, 3)
    assert not lane.confirm_chain(2)
    assert not lane.execute(lambda: buttons.tap('a'))
    assert lane.confirm_chain(3)
    assert lane.execute(lambda: buttons.tap('n'), chain_stamp=3)
    _, frame = driver.screenshot()
    lane.observe(driver.battle_target(frame), checks.current, 4)
    assert not lane.execute(lambda: buttons.tap('n'), chain_stamp=3)
    assert buttons.keyboard.events[-2:] == [('down', 'n'), ('up', 'n')]


def test_suspending_mid_press_cleans_pointer_and_cannot_rearm_old_lane(
    driver: ZPcController, lane: BattleLane, viewport: Viewport,
) -> None:
    buttons = driver.btn_controller
    buttons._code = lambda key: (True, key)
    original, buttons.mouse = buttons.mouse, Mock()
    buttons.mouse.position = (viewport.content.x1 + 1, viewport.content.y1 + 1)
    entered = Event()
    buttons.mouse.press.side_effect = lambda _key: entered.set()
    try:
        with ThreadPoolExecutor(1) as pool:
            old = pool.submit(lane.execute, lambda: buttons.press('mouse_left', 60))
            try:
                assert entered.wait(1)
            finally:
                buttons.suspend()
            buttons.resume()
            assert not old.result(1)
        assert driver.gate.pointer is None and not buttons.has_held_inputs
        assert not lane.execute(lambda: buttons.tap('mouse_left'))
        buttons.mouse.press.assert_called_once()
        buttons.mouse.release.assert_called_once()
        assert buttons.mouse.position == (viewport.content.x1 + 1, viewport.content.y1 + 1)
    finally:
        buttons.mouse = original


def test_matching_scene_cannot_borrow_sealed_phase(
    driver: ZPcController, scripted: AutoBattleContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from one_dragon.base.conditional_operation.atomic_op import AtomicOp

    battle = scripted
    operator = battle.auto_op
    label = '自定义-上个分支'
    scene = operator.trigger_2_scene.pop(BattleStateEnum.STATUS_NORMAL_ATTACK_READY.value)
    operator.trigger_2_scene[label] = scene
    matched, switched = Event(), Event()
    checking, cancelled = Event(), Event()
    original = driver.game_win.layout.return_value
    owner = current_thread()

    def check_focus(*, foreground: bool) -> Viewport:
        if current_thread() is not owner:
            checking.set()
            assert switched.wait(2)
        assert foreground
        return original

    issued_in: list[str] = []

    def delayed(_stamp: float) -> ExecutionInfo:
        matched.set()
        assert switched.wait(2)
        assert cancelled.wait(2)
        return ExecutionInfo([AtomicBtnCommon(battle, OperationDef({'op_name': '按键-普通攻击'}))])

    scene.match_execution.side_effect = delayed
    battle.start_auto_battle()
    stamp, rgb = driver.screenshot()
    assert battle.check_battle_state(rgb, stamp, sync=True)
    lane = battle.mac_battle.lane
    create = lane.executor
    enter = battle._checks.enter

    def record_executor(ops: list[AtomicOp], trigger_time: float) -> object:
        issued_in.append(lane._evidence.phase)
        return create(ops, trigger_time)

    def switch(phase: str) -> bool:
        changed = enter(phase)
        switched.set()
        return changed

    monkeypatch.setattr(lane, 'executor', record_executor)
    monkeypatch.setattr(battle._checks, 'enter', switch)
    driver.game_win.layout.side_effect = check_focus
    generation = driver.gate.generation
    battle.check_btn_ban.return_value = {BattleStateEnum.STATUS_ULTIMATE_BAN.value: True}
    with ThreadPoolExecutor(2) as pool:
        old = pool.submit(lane.execute, lambda: driver.btn_controller.tap('a'))
        old.add_done_callback(lambda _future: cancelled.set())
        assert checking.wait(1)
        pending = pool.submit(operator._trigger_scene, label, operator.state_epoch)
        assert matched.wait(1)
        stamp, rgb = driver.screenshot()
        assert battle.check_battle_state(rgb, stamp, sync=True)
        pending.result(1)
        assert not old.result(1)
    assert 'sealed' not in issued_in
    assert not driver.btn_controller.keyboard.events
    assert driver.gate.generation == generation
    assert lane.execute(lambda: driver.btn_controller.tap('n'))
    assert driver.btn_controller.keyboard.events == [('down', 'n'), ('up', 'n')]


@pytest.mark.parametrize('named', [False, True])
def test_targeted_switch_is_read_only_until_confirmed_by_the_device(
    driver: ZPcController, scripted: AutoBattleContext, lane: BattleLane, named: bool,
) -> None:
    from one_dragon.base.conditional_operation.state_recorder import StateRecord
    from zzz_od.auto_battle.auto_battle_agent_context import (
        AutoBattleAgentContext,
        TeamInfo,
    )

    agents = scripted.agent_context = AutoBattleAgentContext(scripted.ctx)
    team = agents.team_info = TeamInfo(['比利', '安比', '本'])
    agents._last_check_agent_time = 91
    scripted.state_record_service.update_state(StateRecord('快速支援-安比', 100))
    checked, resume = Event(), Event()
    view = driver.game_win.layout.return_value

    def blocked(*, foreground: bool) -> Viewport:
        checked.set()
        assert foreground and resume.wait(2)
        return view

    def switch() -> None:
        if named:
            scripted.switch_by_name('安比')
        else:
            scripted.quick_assist()

    driver.game_win.layout.side_effect = blocked
    with ThreadPoolExecutor(1) as pool:
        command = Event()
        pending = pool.submit(lane.execute, switch, command)
        try:
            assert checked.wait(1)
            assert team.get_agent_pos_by_name('安比') == 2
            lane.interrupt(command)
        finally:
            resume.set()
        assert not pending.result(1)
    assert not driver.btn_controller.keyboard.events
    assert team.get_agent_pos_by_name('安比') == 2
    assert team.agent_update_time == agents._last_switch_agent_time == 0
    assert agents._last_check_agent_time == 91
    assert lane.execute(switch)
    assert driver.btn_controller.keyboard.events == [('down', 'n'), ('up', 'n')]
    assert team.get_agent_pos_by_name('安比') == 1
    assert team.agent_update_time == agents._last_switch_agent_time > 0
    assert agents._last_check_agent_time == (0 if named else 91)


@pytest.mark.parametrize('method', ['switch_next', 'switch_prev', 'chain_left', 'chain_right'])
def test_switch_result_from_interrupted_command_does_not_reorder_team(
    scripted: AutoBattleContext, lane: BattleLane, method: str,
) -> None:
    scripted._release_keys = Mock()
    token = Event()
    device = Mock()
    scripted.ctx.controller = device
    getattr(device, method).side_effect = lambda **_kwargs: lane.interrupt(token)
    assert not lane.execute(getattr(scripted, method), token)
    assert not scripted.agent_context.method_calls


def test_interrupt_during_roster_update_cannot_split_committed_state(
    scripted: AutoBattleContext, lane: BattleLane,
) -> None:
    from zzz_od.auto_battle.auto_battle_agent_context import (
        AutoBattleAgentContext,
        TeamInfo,
    )

    agents = scripted.agent_context = AutoBattleAgentContext(scripted.ctx)
    agents.team_info = TeamInfo(['比利', '安比', '本'])
    command = Event()
    original = agents.switch_next_agent

    def switch_and_interrupt(*args: object, **kwargs: object) -> list:
        records = original(*args, **kwargs)
        lane.interrupt(command)
        return records

    agents.switch_next_agent = switch_and_interrupt
    assert not lane.execute(lambda: scripted.switch_by_name('安比'), command)
    assert agents.team_info.get_agent_pos_by_name('安比') == 1
    record = scripted.state_record_service.get_state_recorder('前台-安比')
    assert record.last_record_time == agents.team_info.agent_update_time > 0
    assert not lane.execute(lambda: scripted.switch_by_name('本'), command)


def test_recognition_and_switch_commit_in_one_order(scripted: AutoBattleContext, lane: BattleLane) -> None:
    from one_dragon.base.conditional_operation.state_recorder import StateRecord
    from zzz_od.auto_battle.auto_battle_agent_context import (
        AutoBattleAgentContext,
        TeamInfo,
    )

    agents = scripted.agent_context = AutoBattleAgentContext(scripted.ctx)
    team = agents.team_info = TeamInfo(['比利', '安比', '本'])
    agents._check_agent_in_parallel = Mock(return_value=[(entry.agent, None) for entry in team.agent_list])
    agents._check_all_agent_state = Mock(return_value=([None] * 3, [None] * 3, [None] * 3, []))
    service = scripted.state_record_service
    store = service.batch_update_states
    writing, proceed = Event(), Event()
    evidence = lane._evidence

    def hold_first_report(records: list[StateRecord]) -> None:
        if not writing.is_set():
            writing.set()
            assert proceed.wait(2)
        store(records)

    def recognize() -> None:
        with evidence.bind():
            agents.check_agent_related(np.ones((1, 1, 3), np.uint8), 10)

    service.batch_update_states = hold_first_report
    with ThreadPoolExecutor(1) as pool:
        initial = pool.submit(recognize)
        try:
            assert writing.wait(1)
            # 如果识别只写完名单就提前放锁，立刻插入切人，再放行旧记录，复现覆盖。
            if evidence.checks.condition.acquire(blocking=False):
                evidence.checks.condition.release()
            else:
                proceed.set()
            assert lane.execute(lambda: scripted.switch_by_name('安比'))
        finally:
            proceed.set()
        initial.result(1)
    assert team.get_agent_pos_by_name('安比') == 1
    assert service.get_state_recorder('前台-安比').last_record_time == team.agent_update_time > 10
    assert service.get_state_recorder('前台-比利').last_record_time <= 0
