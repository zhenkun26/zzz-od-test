"""Operation 的截图契约与节点时长上限，在各平台执行。"""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from one_dragon.base.controller.controller_base import ControllerBase
from one_dragon.base.operation.context_event_bus import ContextEventBus
from one_dragon.base.operation.operation import Operation
from one_dragon.base.operation.operation_node import (
    NO_TIMEOUT,
    OperationNode,
    operation_node,
)
from one_dragon.base.operation.operation_round_result import OperationRoundResultEnum


def test_controller_without_capture_policy_still_runs_node_on_empty_frame():
    controller = object.__new__(ControllerBase)
    controller.screenshot = Mock(return_value=(1.0, None))
    op = Operation(SimpleNamespace(controller=controller))
    handle = Mock(return_value=op.round_success())
    op._current_node = OperationNode('检查', handle)

    assert op._execute_one_round().is_success
    handle.assert_called_once_with(op)
    controller.screenshot.assert_called_once()


def test_default_controller_exposes_optional_frame_on_nested_read():
    controller = ControllerBase()
    first = np.zeros((2, 3, 3), dtype=np.uint8)
    controller.get_screenshot = Mock(side_effect=[first, None])
    op = Operation(SimpleNamespace(controller=controller))

    def read_again(current):
        assert current.last_screenshot is first
        _, nested = controller.screenshot()
        assert nested is None
        return current.round_success()

    op._current_node = OperationNode('节点内再次截图', read_again)
    assert op._execute_one_round().is_success
    assert controller.get_screenshot.call_count == 2


def test_entry_can_probe_without_frame_inside_a_game_node(monkeypatch):
    controller = ControllerBase()
    controller.retry_on_missing_frame = True
    other = ControllerBase()
    other.retry_on_missing_frame = True
    ctx = SimpleNamespace(controller=controller)
    entry = Operation(ctx, need_check_game_win=False)
    entry._current_node = OperationNode('等待入场', lambda step: step.round_success())
    outer = Operation(ctx)
    monkeypatch.setattr(outer, '_after_round_wait', lambda **_: None)

    def recheck_frame(step):
        assert entry._execute_one_round().is_success
        assert entry.last_screenshot is None
        assert other.screenshot()[1] is None
        controller.screenshot()  # 离开入场节点，外层的有效帧要求恢复。
        return step.round_success()

    outer._current_node = OperationNode('游戏中', recheck_frame, screenshot_before_round=False)
    assert outer._execute_one_round().result == OperationRoundResultEnum.RETRY
    assert controller.screenshot()[1] is None


def _waiting_op(timeout_seconds: float | None, elapsed: float, child_seconds: float = 0) -> Operation:
    op = Operation(SimpleNamespace(controller=None))
    op._current_node = OperationNode('等待画面变化', timeout_seconds=timeout_seconds)
    op._current_node_start_time = time.time() - elapsed
    op._child_seconds_in_node = child_seconds
    return op


def test_node_without_declared_limit_times_out_on_its_own_time_only():
    limit = Operation.DEFAULT_NODE_TIMEOUT_SECONDS
    assert _waiting_op(None, limit + 20)._is_node_timeout()
    # 节点里跑完整子流程的时间不算卡住
    assert not _waiting_op(None, limit + 20, child_seconds=60)._is_node_timeout()


def test_declared_limit_overrides_default():
    elapsed = Operation.DEFAULT_NODE_TIMEOUT_SECONDS + 20
    assert not _waiting_op(600, elapsed)._is_node_timeout()
    assert _waiting_op(10, elapsed)._is_node_timeout()
    assert not _waiting_op(NO_TIMEOUT, 10 ** 6)._is_node_timeout()


def test_child_operation_time_is_charged_to_parent_node():
    run_context = SimpleNamespace(
        event_bus=ContextEventBus(), is_context_stop=False, is_context_pause=False, notify_pool=Mock(),
    )
    ctx = SimpleNamespace(
        controller=None, run_context=run_context, notify_config=SimpleNamespace(enable_notify=False),
    )

    class Quiet(Operation):
        def after_operation_done(self, result):
            pass  # 收尾回调依赖完整上下文，与耗时归属无关

    class Child(Quiet):
        operation_usage_time = 150

        @operation_node(name='子节点', is_start_node=True, screenshot_before_round=False)
        def step(self):
            return self.round_success()

    class Parent(Quiet):
        @operation_node(name='父节点', is_start_node=True, screenshot_before_round=False)
        def step(self):
            Child(ctx, need_check_game_win=False).execute()
            return self.round_success()

    parent = Parent(ctx, need_check_game_win=False)
    assert parent.execute().success
    assert parent._child_seconds_in_node == 150
