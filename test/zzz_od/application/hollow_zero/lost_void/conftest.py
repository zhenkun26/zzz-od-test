"""迷失之地的挑战配置按名称跨实例共享，测试实例号不能隔离优先级和编队的写入。"""

from functools import partial

import pytest

from zzz_od.application.hollow_zero.lost_void.context import lost_void_context


@pytest.fixture(autouse=True)
def _isolate_challenge_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # 逻辑测试自行设置配置值，保留真实属性和默认值，阻止读取或改写玩家配置与样例。
    monkeypatch.setattr(
        lost_void_context,
        'LostVoidChallengeConfig',
        partial(lost_void_context.LostVoidChallengeConfig, is_mock=True),
    )
