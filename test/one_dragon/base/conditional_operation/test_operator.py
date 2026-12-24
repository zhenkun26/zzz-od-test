"""覆盖状态通知、触发、执行和暂停重启的跨线程交错。"""

from __future__ import annotations

from concurrent.futures import Future
from unittest.mock import Mock

import pytest

from one_dragon.base.conditional_operation import operator, state_record_service
from one_dragon.base.conditional_operation.execution_info import ExecutionInfo
from one_dragon.base.conditional_operation.operator import ConditionalOperator
from one_dragon.base.conditional_operation.state_record_service import (
    StateRecordService,
)
from one_dragon.base.conditional_operation.state_recorder import (
    StateRecord,
    StateRecorder,
)


class _States(StateRecordService):
    def __init__(self) -> None:
        super().__init__()
        self.recorder = StateRecorder('ready')

    def get_state_recorder(self, state_name: str) -> StateRecorder:
        return self.recorder


def _operator() -> ConditionalOperator:
    states = _States()
    op = ConditionalOperator([], 'test', [], [], states)
    op._inited = True
    states.register_operator(op)
    scene = Mock(interval_seconds=0, priority=2)
    scene.match_execution.return_value = ExecutionInfo([])
    op.trigger_2_scene['ready'] = scene
    return op


def test_dispatch_and_trigger_carry_the_epoch_at_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    op = _operator()
    states, triggers = Mock(), Mock()
    monkeypatch.setattr(state_record_service, '_state_record_service_executor', states)
    monkeypatch.setattr(operator, '_od_conditional_op_executor', triggers)
    assert op.start_running_async()
    op.state_record_service.update_state(StateRecord('ready', 1))
    deliver = states.submit.call_args
    op.invalidate_executions()
    deliver.args[0](*deliver.args[1:], **deliver.kwargs)
    triggers.submit.assert_not_called()

    op.batch_update_states([StateRecord('ready', 2)])
    before = triggers.submit.call_args
    op.stop_running()
    assert op.start_running_async()
    before.args[0](*before.args[1:], **before.kwargs)
    op.trigger_2_scene['ready'].match_execution.assert_not_called()


def test_late_completion_does_not_advance_new_run_and_immediate_completion_is_safe() -> None:
    op = _operator()
    deferred, immediate = Future(), Future()
    immediate.set_result(True)
    make = Mock()
    first, second, third = Mock(), Mock(), Mock()
    first.run_async.return_value = deferred
    first.stop.return_value = False
    second.run_async.return_value = immediate
    third.run_async.return_value = Future()
    make.side_effect = [first, second, third]
    op._make_executor = make
    assert op.start_running_async()
    op._trigger_scene('ready', op.state_epoch)
    op.stop_running()
    assert op.start_running_async()
    op._trigger_scene('ready', op.state_epoch)
    assert op.running_executor_cnt.get() == 0
    op.invalidate_executions()
    op._trigger_scene('ready', op.state_epoch)
    deferred.set_result(True)
    assert op.running_executor_cnt.get() == 1
    op.stop_running()
