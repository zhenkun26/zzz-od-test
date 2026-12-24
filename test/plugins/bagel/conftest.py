"""只读插件素材。隔离应用注册、设备、运行槽、事件、配置和账号记录。"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from threading import current_thread
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from test.harness.fixture_controller import (
    FixtureController,
    enter_running_state,
    reset_running_state,
)
from test.plugins.bagel.samples import frame

from one_dragon.base.debug.debug_trace_bus import DebugTraceBus
from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.operation.application.application_factory_manager import (
    ApplicationFactoryManager,
)
from one_dragon.base.operation.application.application_run_context import (
    ApplicationRunContext,
)
from one_dragon.base.operation.application.plugin_info import PluginSource
from one_dragon.utils import os_utils
from zzz_od.cloud.screens import CloudScreenContext
from zzz_od.macos.context import MacCloudContext
from zzz_od.macos.input_gate import InputGate

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np
    from test.conftest import TestContext

    from one_dragon.base.geometry.point import Point

ROOT = Path(__file__).resolve().parents[4]
PLUGIN = ROOT / 'plugins' / '.dev' / 'zzz-bagel-mac'


class OfflineController(FixtureController):
    """由用例指定换帧与动作回执。屏幕和设备对象不含任何系统调用。"""

    def __init__(self, ctx: TestContext) -> None:
        super().__init__(ctx)
        self.gate = InputGate()
        self.gate.worker = current_thread()
        self.action_keys: dict[str, str] = {'move_w': 'w', 'interact': 'f'}
        self.btn_controller = SimpleNamespace(has_held_inputs=False)
        self.background_mode = False
        self.events: list[tuple[str, object]] = []
        self.view = SimpleNamespace(row_map=(), clipped_bottom=0, window_id=1, content=Rect(0, 0, 1920, 1080))
        self.game_win = SimpleNamespace(layout=lambda **_kw: self.view, published_frame=lambda: self.ticket)
        self.ticket = None
        self.count = 0
        self.read = lambda: frame('hub_main')
        self.on_action = lambda *_: None

    def screenshot(self, independent: bool = False) -> tuple[float, np.ndarray]:
        """每次读取一张标准 RGB 样本，模拟独立的发布时间，限制最长回放。"""
        self.count += 1
        if self.count > 360:
            raise AssertionError('离线剧本未收敛')
        image = self.read()
        self.ticket = (self.count, self.view, self.view, time.monotonic() + 30)
        return self.count + 100.0, image

    def record(self, action: str, detail: object) -> None:
        self.events.append((action, detail))
        self.on_action(action, detail)

    def click(self, pos: Point, press_time: float = 0.1, pc_alt: bool = False, gamepad_key: str | None = None) -> bool:
        assert gamepad_key != 'menu'
        self.record('click', (pos.x, pos.y, pc_alt))
        return super().click(pos, press_time, pc_alt, gamepad_key)

    def drag_to(self, end: Point, start: Point, **_kwargs: object) -> None:
        self.record('drag', (start.tuple(), end.tuple()))

    def btn_press(self, key: str, press_time: float) -> None:
        assert key in ('f', 'w') and press_time > 0
        self.record('interact' if key == 'f' else 'walk', press_time)

    def turn_by_angle_diff(self, delta: float) -> None:
        self.record('turn', delta)


@pytest.fixture
def host(test_context: TestContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MacCloudContext]:
    # Mac 真实插件目录发现。跳过控制器构造、注册全局监听、访问云应用和真实通知。
    from one_dragon.base.operation.operation import Operation
    monkeypatch.setattr(Operation, '_after_round_wait', lambda self, wait=None, wait_round_time=None: None)
    ctx = object.__new__(MacCloudContext)
    ctx.__dict__.update(vars(test_context))
    ctx.__dict__.pop('application_plugin_dirs', None)
    ctx.debug_trace_bus = DebugTraceBus()
    ctx.dispatch_event = Mock()
    ctx.run_context = ApplicationRunContext(ctx)
    ctx.controller = OfflineController(test_context)
    ctx.current_instance_idx = 99
    dirs = [(p, source) for p, source in ctx.application_plugin_dirs if source == PluginSource.DEV and p == PLUGIN]
    assert dirs == [(PLUGIN, PluginSource.DEV)]
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    ctx.factory_manager = ApplicationFactoryManager(ctx, dirs)
    factories = ctx.factory_manager.discover_factories()
    assert [factory.app_id for factory in factories] == ['bagel'], ctx.factory_manager.scan_failures
    ctx.run_context.registry_application(factories)
    ctx.screen_loader = CloudScreenContext(ctx.iter_plugin_screen_dirs)
    ctx.screen_loader.reload()
    ctx.run_context.current_app_id = 'bagel'
    ctx.run_context.current_instance_idx = 99
    ctx.run_context.current_group_id = 'one_dragon'
    original = os_utils.get_path_under_work_dir

    def isolated(*parts: str) -> str:
        if parts and parts[0] in ('config', 'plugin_data'):
            location = tmp_path.joinpath(*parts)
            location.mkdir(parents=True, exist_ok=True)
            return str(location)
        return original(*parts)

    monkeypatch.setattr(os_utils, 'get_path_under_work_dir', isolated)
    enter_running_state(ctx)
    try:
        yield ctx
    finally:
        reset_running_state(ctx, ctx)
        ctx.run_context._executor.shutdown(wait=True, cancel_futures=True)
