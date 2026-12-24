"""应用组：应用失败后先恢复画面，恢复不了就停止整组。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.operation.application.group_application import GroupApplication
from one_dragon.base.operation.operation_base import OperationResult


def _group(app_success: bool, recover_success: bool | None, stopped: bool = False):
    app = SimpleNamespace(
        app_id='scratch_card', op_name='刮刮卡',
        execute=Mock(return_value=OperationResult(success=app_success, status='')),
    )
    run_context = SimpleNamespace(
        is_context_stop=stopped, current_group_id=None, current_app_id=None,
        get_application=lambda **_: app, get_run_record=lambda **_: None,
    )
    config = SimpleNamespace(app_list=[SimpleNamespace(app_id='scratch_card', enabled=True)])
    ctx = SimpleNamespace(
        run_context=run_context, current_instance_idx=0,
        app_group_manager=SimpleNamespace(get_group_config=lambda **_: config),
    )
    recover = None
    if recover_success is not None:
        recover = SimpleNamespace(execute=Mock(return_value=OperationResult(success=recover_success, status='')))
    group = GroupApplication(ctx, 'one_dragon', op_to_recover=recover)
    group._group_config = config
    group._current_app_idx = 0
    return group, recover


@pytest.mark.parametrize(
    ('app_success', 'recover_success', 'stopped', 'next_app', 'recovered'),
    [
        (False, True, False, True, True),
        (False, False, False, False, True),
        (False, True, True, True, False),  # 手动停止交给执行循环收尾
        (True, True, False, True, False),
        (False, None, False, True, False),  # 未提供恢复指令时保持原行为
    ],
)
def test_recover_after_failed_app(app_success, recover_success, stopped, next_app, recovered):
    group, recover = _group(app_success, recover_success, stopped)
    result = group.run_app()
    assert result.is_success is next_app
    if recover is not None:
        assert recover.execute.called is recovered
