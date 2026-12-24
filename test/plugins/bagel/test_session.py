"""Mac 真实点击分派只向自造设备记录动作，不初始化任何系统键鼠。"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread, local
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import frame

from one_dragon.base.geometry.rectangle import Rect
from zzz_od.macos.input_gate import InputGate

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


def _recording_controller(host: MacCloudContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """跳过构造，只让宿主的实际组合动作接触内存替身。"""
    from zzz_od.controller.zzz_pc_controller import ZPcController
    from zzz_od.macos import controller
    from zzz_od.macos.controller import MacButtons
    from zzz_od.macos.window import Viewport

    ctrl = object.__new__(ZPcController)
    buttons = object.__new__(MacButtons)
    buttons.gate = InputGate()
    buttons.gate.worker = current_thread()
    buttons._explicit = local()
    buttons._owners = {}
    buttons._code = lambda key: (key == 'mouse_left', key)
    buttons._on_reset = Mock()
    buttons.keyboard = Mock()
    buttons.mouse = Mock()
    buttons.mouse.position = (300, 300)
    ctrl.btn_controller = buttons
    ctrl.action_keys = {'move_w': 'w', 'interact': 'f'}
    ctrl._last_shortcut = None
    ctrl.game_config = SimpleNamespace(turn_dx=-5.5)
    ctrl.standard_width, ctrl.standard_height = 1920, 1080
    frame_rect = Rect(0, 0, 1659, 1041)
    view = Viewport(111, frame_rect, frame_rect, 1920, 1080, 91)
    ctrl.game_win = buttons.window = Mock()
    buttons.window.input_view.return_value = buttons.window.layout.return_value = view
    buttons.window.published_frame.return_value = (1, view, view, monotonic() + 20)
    ctrl.screenshot = lambda: (1, frame('video_store_hud'))
    monkeypatch.setattr(controller, 'time', SimpleNamespace(sleep=lambda *_: None, monotonic=monotonic))
    # 即使转向分支误入原生鼠标分派，也只能到替身。
    monkeypatch.setattr(controller, 'cg', Mock())
    host.controller = ctrl


@pytest.mark.skipif(sys.platform != 'darwin', reason='使用真实 Mac 控制器类型，外设为替身')
@pytest.mark.parametrize('page', ['pause', 'compendium'])
def test_visible_control_only_without_shortcut(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch, page: str,
) -> None:
    from bagel.operation.exit import BagelExit
    from bagel.operation.open_compendium import BagelOpenCompendium
    from bagel.route.catalog import Catalog
    from bagel.route.route_walker import ExitLocation
    from bagel.session import ForegroundSession, SessionContext

    from one_dragon.base.screen.screen_utils import find_template_coord_in_area

    _recording_controller(host, monkeypatch)
    ctrl = host.controller
    buttons = ctrl.btn_controller
    view = buttons.window.layout.return_value
    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered, ctx.stored = True, 1
    layer = next(layer for layer in Catalog.load('雅努斯幻境').layers if layer.name == '雅努斯幻境/Custom')
    ctx.finish = ExitLocation(layer, 822, 348)
    if page == 'pause':
        op = BagelExit(ctx)
        center = host.screen_loader.get_area('战斗画面', '菜单').center
    else:
        world = frame('../大世界/普通')
        ctrl.screenshot = lambda: (1, world)
        op = BagelOpenCompendium(ctx)
        center = find_template_coord_in_area(ctx, world, '大世界-普通', '快捷手册').center
    with fast_sleep(op):
        result = op.execute()
    # 第二张帧的代次没有推进。必须拒绝继续，不能因点击过暂停按钮就退出。
    assert not result.success
    assert buttons.keyboard.method_calls == [call.press('alt'), call.release('alt')]
    assert buttons.mouse.method_calls == [call.press('mouse_left'), call.release('mouse_left')]
    assert buttons.mouse.position == view.point(center)
    assert not buttons.has_held_inputs and buttons.gate.pointer is None


@pytest.mark.parametrize('fault', ['thread', 'pause', 'focus', 'replaced', 'expired', 'preview', 'missing', 'account', 'group'])
def test_no_action_after_authority_loss(host: MacCloudContext, fault: str) -> None:
    from bagel.session import Blocked, ForegroundSession

    ctrl = host.controller
    session = ForegroundSession(host)
    if fault == 'missing':
        ctrl.read = lambda: None
        with pytest.raises(Blocked):
            session.screenshot()
        assert not ctrl.events
        return
    session.screenshot()
    if fault == 'pause':
        ctrl.gate.generation += 2
    elif fault == 'account':
        host.current_instance_idx = 98
    elif fault == 'group':
        host.run_context.current_group_id = 'other'
    elif fault == 'focus':
        ctrl.view = None
    elif fault == 'replaced':
        ctrl.view = SimpleNamespace(clipped_bottom=0, window_id=999)
    elif fault == 'expired':
        ctrl.ticket = (*ctrl.ticket[:3], monotonic() - 1)
    elif fault == 'preview':
        ctrl.screenshot()
    with pytest.raises(Blocked):
        if fault == 'thread':
            with ThreadPoolExecutor(1) as pool:
                pool.submit(session.walk, 0.2).result(1)
        else:
            session.walk(0.2)
    assert not ctrl.events


def test_no_second_input_on_same_frame(host: MacCloudContext) -> None:
    from bagel.session import Blocked, ForegroundSession

    session = ForegroundSession(host)
    session.screenshot()
    session.walk(0.1)
    with pytest.raises(Blocked):
        session.walk(0.1)
    assert host.controller.events == [('walk', 0.1)]


@pytest.mark.parametrize('bad', ['esc', 'vk_53', 'mouse_left', 'w', None])
def test_unverified_key_bindings_are_rejected_before_and_during_play(
    host: MacCloudContext, bad: str | None,
) -> None:
    from bagel.session import Blocked, ForegroundSession

    driver = host.controller
    session = ForegroundSession(host)
    session.screenshot()
    driver.action_keys['interact'] = bad
    with pytest.raises(Blocked):
        session.interact(press=True, press_time=5, release=True)
    with pytest.raises(Blocked):
        ForegroundSession(host)
    assert not driver.events


@pytest.mark.skipif(sys.platform != 'darwin', reason='使用 Mac 按键账本和替身外设')
def test_turn_walk_and_cancelled_hold_release_only_owned_inputs(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bagel.session import Blocked, ForegroundSession

    from zzz_od.macos import controller
    from zzz_od.macos.input_gate import InputUnavailable

    _recording_controller(host, monkeypatch)
    ctrl = host.controller
    buttons = ctrl.btn_controller
    view = buttons.window.layout.return_value
    session = ForegroundSession(host)

    def fresh(stamp: int) -> None:
        buttons.window.published_frame.return_value = (stamp, view, view, monotonic() + 20)
        ctrl.screenshot = lambda: (stamp, frame('video_store_hud'))
        session.screenshot()

    fresh(1)
    session.turn(25.0)
    assert controller.cg.CGEventPost.called
    fresh(2)
    session.walk(0.2)
    fresh(3)
    monkeypatch.setattr(controller.time, 'sleep', lambda _seconds: buttons.suspend())
    with pytest.raises(InputUnavailable):
        session.interact(press=True, press_time=5, release=True)
    buttons.resume()
    with pytest.raises(Blocked):
        session.walk(0.2)
    session.close()
    assert buttons.keyboard.method_calls == [call.press('w'), call.release('w'), call.press('f'), call.release('f')]
    assert not buttons.has_held_inputs and not buttons.mouse.method_calls and buttons.gate.pointer is None


@pytest.mark.skipif(sys.platform != 'darwin', reason='使用 Mac 任务线程与替身外设')
def test_mac_run_slot_and_queued_resume_do_not_leak_across_launches(
    host: MacCloudContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from one_dragon.base.operation.application.application_run_context import (
        ApplicationRunContextStateEventEnum,
    )
    from one_dragon.base.operation.application_run_record import AppRunRecord
    from zzz_od.macos.run_context import MacRunContext

    _recording_controller(host, monkeypatch)
    ctrl = host.controller
    buttons = ctrl.btn_controller
    # 跳过 macOS 权限、窗口激活与云客户端初始化，只测任务线程、回调和按键生命周期。
    ctrl.init_before_context_run = lambda: True
    host.ready_for_application = True
    previous = host.run_context
    run = MacRunContext(host)
    host.run_context = run
    try:
        run.registry_application(host.factory_manager.discover_factories())
        app = run.get_application('bagel', 99, 'one_dragon')
        # 刻意重用同一应用，首次运行捕获的通知若未失效就能修改第二次运行。
        monkeypatch.setattr(run, 'get_application', lambda *_args, **_kwargs: app)
        queued = []

        def initial() -> tuple[float, object]:
            for event in (ApplicationRunContextStateEventEnum.PAUSE, ApplicationRunContextStateEventEnum.RESUME):
                queued.extend(run.event_bus.callbacks[event])
            return 1, frame('prepare_carried')

        ctrl.screenshot = initial
        with fast_sleep(app):
            run.run_application('bagel', 99, 'one_dragon', init_timeout=1)
        assert run.is_context_stop and buttons.gate.suspended and len(queued) == 2
        assert not buttons.mouse.method_calls
        original = buttons.gate.run_id

        ticks = iter((2, 3, 3))

        def second() -> tuple[float, object]:
            for callback in queued:
                callback(None)
            stamp = next(ticks)
            view = buttons.window.layout.return_value
            buttons.window.published_frame.return_value = (stamp, view, view, monotonic() + 20)
            return stamp, frame('hub_main')

        ctrl.screenshot = second
        with fast_sleep(app):
            run.run_application('bagel', 99, 'one_dragon', init_timeout=1)
        # 当前账号第一次点击来自第二次有效启动，下一帧没有递增而停止。
        assert buttons.gate.run_id is not original
        assert buttons.mouse.method_calls == [call.press('mouse_left'), call.release('mouse_left')]
        assert '新画面' in run.last_application_result.status
        assert run.is_context_stop and not buttons.has_held_inputs
        assert app.run_record.run_status == AppRunRecord.STATUS_FAIL
    finally:
        run._executor.shutdown(wait=True, cancel_futures=True)
        run.event_bus.close()
        host.run_context = previous
