"""隔离加载实际的运行槽和线程池，只把设备、应用和非必要依赖换成替身。"""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from threading import Event, RLock, Thread
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[4] / 'src'
OP = 'one_dragon.base.operation.'


def _source(name: str) -> Path:
    return SRC.joinpath(*name.split('.')).with_suffix('.py')


def _load(name: str) -> ModuleType:
    module = ModuleType(name)
    sys.modules[name] = module
    path = _source(name)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(module))
    return module


def _device_fakes() -> ModuleType:
    path = Path(__file__).with_name('test_input_interleavings.py')
    spec = importlib.util.spec_from_file_location('device_fakes', path)
    assert spec is not None and spec.loader is not None
    fakes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fakes)
    return fakes


def _factory(parent: type) -> type:
    # 仅运行工厂与 __init__ 中对应的调用，避免构造 OCR、系统监听器和网络对象。
    path = _source(OP + 'one_dragon_context')
    cls = next(n for n in ast.parse(path.read_bytes()).body
               if isinstance(n, ast.ClassDef) and n.name == 'OneDragonContext')
    init = next(n for n in cls.body if getattr(n, 'name', '') == '__init__')
    init.body = [n for n in init.body if isinstance(n, ast.AnnAssign)
                 and getattr(n.target, 'attr', '') == 'run_context']
    cls.body = [init] + [n for n in cls.body if getattr(n, 'name', '') == '_create_run_context']
    cls.bases = []
    namespace = {'ApplicationRunContext': parent}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['OneDragonContext']


def _isolated() -> SimpleNamespace:
    thread_utils = Mock()
    with patch.dict(sys.modules, {
        'one_dragon.utils': SimpleNamespace(thread_utils=thread_utils),
        'one_dragon.utils.log_utils': SimpleNamespace(log=Mock()),
        'one_dragon.utils.i18_utils': SimpleNamespace(gt=str),
        OP + 'notify_pool': SimpleNamespace(NotifyPool=Mock),
        OP + 'operation_base': SimpleNamespace(OperationResult=SimpleNamespace),
    }):
        bus = _load(OP + 'context_event_bus')
        base = _load(OP + 'application.application_run_context')
        default = _factory(base.ApplicationRunContext)
        sys.modules['zzz_od.context.zzz_context'] = SimpleNamespace(ZContext=default)
        _load('zzz_od.macos.run_context')
        mac = _load('zzz_od.macos.context')
        return SimpleNamespace(
            done=thread_utils.handle_future_result,
            events=base.ApplicationRunContextStateEventEnum,
            reason=base.RunFinishReason,
            base=base.ApplicationRunContext,
            factory=default,
            bus=bus,
            context=mac.MacCloudContext,
        )


class RunLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.source = _isolated()
        self.ctx = self.source.context()
        self.ctx.ready_for_application = True
        self.ctx.controller = Mock()
        self.buttons = self.ctx.controller.btn_controller
        self.buttons.faulted = False
        self.buttons.gate = SimpleNamespace(lock=RLock(), generation=0)
        self.run = self.ctx.run_context
        self.run.is_app_registered = lambda _name: True
        self.addCleanup(self.source.bus._od_event_bus_executor.shutdown, wait=True)
        self.addCleanup(self.run._executor.shutdown, wait=True)

    def test_default_factory_still_uses_original_context(self) -> None:
        shared = self.source.factory().run_context
        self.addCleanup(shared.after_app_shutdown)
        self.assertIs(type(shared), self.source.base)
        self.assertIsInstance(self.run, self.source.base)
        self.assertIsNot(type(self.run), self.source.base)

    def test_no_ambient_global_input(self) -> None:
        self.ctx.btn_listener = Mock()
        self.ctx.init_others()
        self.ctx._start_btn_listener()
        self.ctx.btn_listener.start.assert_not_called()
        self.assertEqual((self.ctx.key_start_running, self.ctx.key_stop_running), ('', ''))

    def test_unavailable_running_client_stops_before_creating_any_task(self) -> None:
        # 误把不可见窗口当成未启动时，任务的入场节点会尝试打开客户端。
        mac = _device_fakes()._load_controller()
        mac.ax.AXIsProcessTrusted = lambda: True
        mac.cg.CGPreflightPostEventAccess = lambda: True
        mac.cg.CGPreflightScreenCaptureAccess = lambda: True
        ctrl = mac.MacController('screencapture', 1920, 1080)
        self.ctx.controller = ctrl
        ctrl.btn_controller.suspend()
        ctrl.game_win.is_win_valid = False
        ctrl.game_win.is_client_absent = False
        self.run.get_application = Mock()
        for app_id in ('daily_signin', 'random_play', 'coffee', 'email', 'engagement_reward', 'charge_plan'):
            with self.subTest(app_id=app_id):
                result = self.run.run_application(app_id, 99, 'default')
                self.assertIs(result.finish_reason, self.source.reason.NOT_STARTED)
                self.assertEqual(result.app_id, app_id)
                self.assertIn('最小化', ctrl.run_start_error)
                self.assertTrue(ctrl.gate.suspended)
        self.run.get_application.assert_not_called()
        ctrl.game_win.active.assert_not_called()
        ctrl.game_win.open.assert_not_called()
        self.assertEqual(ctrl.btn_controller.keyboard.events, [])
        self.assertEqual(ctrl.btn_controller.mouse.events, [])

        # 未启动的客户端仍允许由入场节点冷启动。
        ctrl.game_win.is_client_absent = True
        self.assertTrue(self.run.start_running())
        self.run.stop_running()

    def test_late_pause_cannot_release_new_input(self) -> None:
        delayed, release, done = Event(), Event(), Event()
        self.addCleanup(release.set)
        # 真正走控制器、按键账本和线程池。仅窗口、真实键鼠和授权查询使用替身。
        fakes = _device_fakes()
        mac = fakes._load_controller()
        ctrl = mac.MacController('screencapture', 100, 100)
        ctrl.init_before_context_run = Mock(return_value=True)
        self.ctx.controller = ctrl
        buttons = ctrl.btn_controller
        buttons.suspend()

        def old_callback(item: object) -> None:
            delayed.set()
            if release.wait(3):
                self.ctx._release_inputs(item)
                done.set()

        self.ctx.init_others()
        self.run.event_bus.listen_event(self.source.events.PAUSE, old_callback)
        self.assertTrue(self.run.start_running())
        buttons.press('w')
        generation = buttons.gate.generation
        ctrl.game_win.invalidate_capture.reset_mock()
        self.assertTrue(self.run.pause_if_running(ctrl, generation))
        ctrl.game_win.invalidate_capture.assert_called_once_with()
        self.assertTrue(delayed.wait(3))
        self.run.switch_context_pause_and_run()
        self.assertTrue(self.run.is_context_running)
        buttons.press('w')
        release.set()
        self.assertTrue(done.wait(3))
        self.assertFalse(self.run.pause_if_running(ctrl, generation))
        self.assertTrue(fakes.valid_history(buttons.keyboard.events))
        self.assertTrue(buttons.is_held('w'))
        self.ctx.controller.init_before_context_run.assert_called_once()
        buttons.release('w')
        self.run.stop_running()
        with self.assertRaises(RuntimeError):
            buttons.press('a')

    def test_old_child_first_input_after_next_start(self) -> None:
        """旧子线程从未碰过输入通道，故只检查“动作开始时的代次”挡不住它。"""
        from concurrent.futures import ThreadPoolExecutor

        mac = _device_fakes()._load_controller()
        ctrl = mac.MacController('screencapture', 100, 100)
        ctrl.init_before_context_run = Mock(return_value=True)
        self.ctx.controller = ctrl
        buttons = ctrl.btn_controller
        buttons.suspend()
        ready, resume = Event(), Event()

        def deferred():
            ready.set()
            if not resume.wait(3):
                raise TimeoutError()
            buttons.press('a')

        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertTrue(self.run.start_running())
            task = pool.submit(deferred)
            try:
                self.assertTrue(ready.wait(2))
                self.run.stop_running()
                self.assertTrue(self.run.start_running())
                buttons.press('w')
            finally:
                resume.set()
            with self.assertRaises(mac.InputUnavailable):
                task.result(timeout=3)
        self.assertEqual(buttons.keyboard.events, [('down', 119)])
        self.run.stop_running()
        self.assertFalse(buttons.is_held('w'))

    def test_fault_latches_and_refuses_takeover(self) -> None:
        self.assertTrue(self.run.start_running())
        self.buttons.suspend.side_effect = RuntimeError('设备未确认')
        self.run.switch_context_pause_and_run()
        self.assertTrue(self.run.is_context_stop)
        self.assertIs(self.run.last_run_result.finish_reason, self.source.reason.FAILED)
        self.assertFalse(self.run.start_running())
        with self.assertRaises(RuntimeError), self.run.controller_change():
            self.fail('故障控制器不应被替换')

    def test_resume_revalidates_window_before_opening(self) -> None:
        self.assertTrue(self.run.start_running())
        self.run.switch_context_pause_and_run()
        self.ctx.controller.game_win.input_view.return_value = None
        self.run.switch_context_pause_and_run()
        self.assertTrue(self.run.is_context_pause)
        self.buttons.resume.assert_called_once()
        self.ctx.controller.game_win.input_view.return_value = object()
        self.assertTrue(self.run.resume_if_requested())
        self.assertTrue(self.run.is_context_running)
        self.assertEqual(self.buttons.resume.call_count, 2)

    def test_activation_alone_cannot_resume_or_replay_old_focus_loss(self) -> None:
        self.assertTrue(self.run.start_running())
        ctrl = self.ctx.controller
        self.buttons.suspend_if_generation.side_effect = lambda g: g == 0
        self.assertFalse(self.run.pause_if_running(object(), 0))
        self.assertFalse(self.run.pause_if_running(ctrl, 9))
        self.assertTrue(self.run.pause_if_running(ctrl, 0))
        self.assertFalse(self.run.pause_if_running(ctrl, 0))
        self.assertFalse(self.run.resume_if_requested())
        self.assertTrue(self.run.is_context_pause)
        ctrl.game_win.input_view.return_value = None
        self.run.switch_context_pause_and_run()
        self.run.switch_context_pause_and_run()
        ctrl.game_win.input_view.return_value = object()
        self.assertFalse(self.run.resume_if_requested())

    def test_second_focus_loss_revokes_inflight_resume(self) -> None:
        self.assertTrue(self.run.start_running())
        self.run.switch_context_pause_and_run()
        ctrl = self.ctx.controller
        ctrl.game_win.input_view.return_value = None
        self.run.switch_context_pause_and_run()
        checked, go = Event(), Event()

        def delayed_view():
            checked.set()
            if not go.wait(3):
                raise TimeoutError()
            return object()

        ctrl.game_win.input_view.side_effect = delayed_view
        pending = Thread(target=self.run.resume_if_requested)
        pending.start()
        try:
            self.assertTrue(checked.wait(2))
            self.run.pause_if_running(ctrl, self.buttons.gate.generation)
        finally:
            go.set()
            pending.join(3)
        self.assertFalse(pending.is_alive())
        self.assertTrue(self.run.is_context_pause)
        self.buttons.resume.assert_called_once()
        self.assertFalse(self.run.resume_if_requested())

    def test_stop_during_window_check_cancels_resume_request(self) -> None:
        self.assertTrue(self.run.start_running())
        self.run.switch_context_pause_and_run()
        entered, drain = Event(), Event()
        self.addCleanup(drain.set)

        def inspect_window() -> object:
            entered.set()
            drain.wait(3)
            return object()

        self.ctx.controller.game_win.input_view.side_effect = inspect_window
        worker = Thread(target=self.run.switch_context_pause_and_run)
        worker.start()
        self.assertTrue(entered.wait(3))
        self.run.stop_running()
        drain.set()
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(self.run.is_context_stop)
        self.buttons.resume.assert_called_once()

    def test_new_generation_invalidates_pending_resume(self) -> None:
        self.assertTrue(self.run.start_running())
        self.run.switch_context_pause_and_run()
        self.ctx.controller.game_win.input_view.return_value = None
        self.run.switch_context_pause_and_run()
        self.buttons.gate.generation += 1
        self.ctx.controller.game_win.input_view.return_value = object()
        self.assertFalse(self.run.resume_if_requested())
        self.assertTrue(self.run.is_context_pause)

    def test_open_before_dispatch_and_no_notification_on_failed_resume(self) -> None:
        trace = []
        self.buttons.resume.side_effect = lambda: trace.append('open')
        bus = self.source.bus.ContextEventBus
        with patch.object(bus, 'dispatch_event', lambda _, action, data: trace.append(action)):
            self.assertTrue(self.run.start_running())
            self.run.switch_context_pause_and_run()
            self.run.switch_context_pause_and_run()
            self.run.switch_context_pause_and_run()
            self.buttons.resume.side_effect = RuntimeError('无法恢复')
            self.run.switch_context_pause_and_run()
        self.assertEqual(trace, ['open', 'start', 'pause', 'open', 'resume', 'pause', 'pause', 'stop'])

    def test_cancel_queued_before_worker_starts(self) -> None:
        wait = Event()
        self.addCleanup(wait.set)
        self.run._executor.submit(wait.wait, 3)
        self.assertTrue(self.run.run_application_async('a', 1, 'default'))
        self.run.stop_running()
        wait.set()
        self.run._executor.submit(lambda: None).result(timeout=3)
        self.ctx.controller.init_before_context_run.assert_not_called()
        self.assertTrue(self.run.start_running())

    def test_duplicate_submit_during_init_and_until_worker_exit(self) -> None:
        initializing, go, entered, drain = Event(), Event(), Event(), Event()
        self.addCleanup(go.set)
        self.addCleanup(drain.set)

        def initialize() -> bool:
            initializing.set()
            return go.wait(3)

        def execute() -> SimpleNamespace:
            entered.set()
            return SimpleNamespace(success=drain.wait(3))

        self.ctx.controller.init_before_context_run.side_effect = initialize
        self.run.get_application = Mock(return_value=SimpleNamespace(execute=execute))
        self.assertTrue(self.run.run_application_async('a', 1, 'default'))
        self.assertTrue(initializing.wait(3))
        self.assertFalse(self.run.run_application_async('b', 1, 'default'))
        go.set()
        self.assertTrue(entered.wait(3))
        self.run.stop_running()
        self.assertFalse(self.run.run_application_async('b', 1, 'default'))
        self.assertFalse(self.run.start_running())
        drain.set()
        self.run._executor.submit(lambda: None).result(timeout=3)
        self.run.get_application.assert_called_once_with('a', 1, 'default')
        self.assertTrue(self.run.start_running())

    def test_controller_construction_does_not_block_shutdown(self) -> None:
        entered, drain = Event(), Event()
        self.addCleanup(drain.set)
        new_controller = Mock()

        def replace_controller() -> None:
            with self.run.controller_change():
                entered.set()
                if drain.wait(3):
                    self.ctx.controller = new_controller

        worker = Thread(target=replace_controller)
        worker.start()
        self.assertTrue(entered.wait(3))
        self.assertFalse(self.run.start_running())
        self.run.after_app_shutdown()
        drain.set()
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        new_controller.btn_controller.shutdown.assert_called_once()

    def test_recovery_failure_stops_and_refuses_new_work(self) -> None:
        self.assertTrue(self.run.start_running())
        self.run.switch_context_pause_and_run()
        self.buttons.resume.side_effect = RuntimeError('状态未知')
        self.run.switch_context_pause_and_run()
        self.assertTrue(self.run.is_context_stop)
        self.assertFalse(self.run.run_application_async('a', 1, 'default'))

    def test_unconfirmed_prior_release_cannot_be_reported_complete(self) -> None:
        self.assertTrue(self.run.start_running())
        self.buttons.faulted = True
        result = self.run._finish_running(self.run._create_run_result(self.source.reason.COMPLETED))
        self.assertIs(result.finish_reason, self.source.reason.FAILED)
        self.assertFalse(self.run.start_running())

    def test_timeout_does_not_occupy_slot(self) -> None:
        self.ctx.ready_for_application = False
        result = self.run.run_application('a', 1, 'default', init_timeout=0)
        self.assertIs(result.finish_reason, self.source.reason.NOT_STARTED)
        self.ctx.ready_for_application = True
        self.assertTrue(self.run.start_running())

    def test_shared_pool_closed_before_start_disables_input(self) -> None:
        self.run.event_bus.listen_event(self.source.events.START, Mock())
        self.run.event_bus.after_app_shutdown()
        self.assertFalse(self.run.start_running())
        self.buttons.suspend.assert_called_once()
        self.assertTrue(self.run.is_context_stop)
        self.assertIs(self.run.last_run_result.finish_reason, self.source.reason.FAILED)
        self.assertFalse(self.run.start_running())

    def test_shutdown_before_worker_finishes(self) -> None:
        entered, drain = Event(), Event()
        self.addCleanup(drain.set)
        events = self.source.events
        late = Mock()
        self.run.event_bus.listen_event(events.FINISHED, late)

        def execute() -> SimpleNamespace:
            entered.set()
            return SimpleNamespace(success=drain.wait(3))

        self.run.get_application = Mock(return_value=SimpleNamespace(execute=execute))
        self.assertTrue(self.run.run_application_async('a', 1, 'default'))
        self.assertTrue(entered.wait(3))
        self.run.after_app_shutdown()
        self.run.event_bus.after_app_shutdown()
        self.buttons.shutdown.assert_called_once()
        self.assertFalse(self.run.start_running())
        drain.set()
        self.run._executor.shutdown(wait=True)
        self.assertIsNone(self.source.done.call_args.args[0].exception())
        late.assert_not_called()
        self.run.after_app_shutdown()
        self.assertTrue(self.run.is_context_stop)


if __name__ == '__main__':
    unittest.main(verbosity=2)
