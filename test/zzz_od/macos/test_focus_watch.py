"""只用通知中心替身，不能在测试进程实际订阅桌面通知。"""

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[4] / 'src/zzz_od/macos/focus_watch.py'
spec = importlib.util.spec_from_file_location('focus_watch', SOURCE)
focus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(focus)


class FocusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.center = Mock()
        self.kit = SimpleNamespace(
            NSWorkspace=Mock(), NSWorkspaceDidDeactivateApplicationNotification='lost',
            NSWorkspaceDidActivateApplicationNotification='returned',
            NSWorkspaceSessionDidResignActiveNotification='session',
            NSWorkspaceWillSleepNotification='sleep', NSWorkspaceApplicationKey='app',
        )
        self.kit.NSWorkspace.sharedWorkspace().notificationCenter.return_value = self.center
        self.callbacks = {}

        def attach(name, sender, queue, callback):
            self.assertIsNone(sender)
            self.callbacks[name] = callback
            return name

        self.center.addObserverForName_object_queue_usingBlock_.side_effect = attach
        self.run = Mock()
        self.controller = self.run.ctx.controller
        self.controller.btn_controller.gate.generation = 8
        self.watch = focus.FocusWatch(self.kit, self.run, 'target')
        self.addCleanup(self.watch.close)

    def emit(self, event: str, bundle: str = 'target') -> None:
        app = SimpleNamespace(bundleIdentifier=lambda: bundle)
        self.callbacks[event](SimpleNamespace(name=lambda: event, userInfo=lambda: {'app': app}))

    def test_only_target_can_request_transition(self) -> None:
        self.emit('lost', 'editor')
        self.emit('returned', 'editor')
        self.run.pause_if_running.assert_not_called()
        self.run.resume_if_requested.assert_not_called()
        self.emit('lost')
        self.run.pause_if_running.assert_called_once_with(self.controller, 8)
        self.emit('returned')
        self.run.resume_if_requested.assert_called_once_with()
        self.run.switch_context_pause_and_run.assert_not_called()

    def test_session_end_and_sleep_stop(self) -> None:
        self.emit('session')
        self.emit('sleep')
        self.assertEqual(self.run.stop_running.call_count, 2)

    def test_unregister_and_ignore_late_callback(self) -> None:
        self.watch.close()
        self.watch.close()
        self.assertEqual(self.center.removeObserver_.call_count, 4)
        for name in self.callbacks:
            self.emit(name)
        self.run.pause_if_running.assert_not_called()
        self.run.stop_running.assert_not_called()
        self.run.resume_if_requested.assert_not_called()

    def test_registration_failure_prevents_controller_publication(self) -> None:
        # 只加载桌面装配中的注册路径，跳过 Qt、真实窗口与键鼠构造。
        from threading import Lock

        tree = ast.parse(SOURCE.with_name('desktop.py').read_bytes())
        cls = next(c for c in tree.body if getattr(c, 'name', '') == 'MacDesktopContext')
        cls.body = [f for f in cls.body if getattr(f, 'name', '') in
                    ('init_controller', '_ensure_focus_watch')]
        publish = Mock()
        parent = type('Parent', (), {'init_controller': publish})
        env = dict(MacCloudContext=parent, FocusWatch=focus.FocusWatch, AppKit=self.kit,
                   BUNDLE_ID='target')
        exec(compile(ast.Module([cls], []), 'desktop.py', 'exec'), env)
        ctx = env['MacDesktopContext']()
        ctx._listener_lock = Lock()
        ctx._btn_listener_closed = False
        ctx.run_context = self.run
        ctx._focus_watch = None
        self.center.addObserverForName_object_queue_usingBlock_.side_effect = [1, None]
        with self.assertRaises(RuntimeError):
            ctx.init_controller()
        publish.assert_not_called()
        self.center.removeObserver_.assert_called_once_with(1)

    def test_init_failure_cleans_previous_observers(self) -> None:
        self.center.addObserverForName_object_queue_usingBlock_.side_effect = [1, RuntimeError()]
        with self.assertRaises(RuntimeError):
            focus.FocusWatch(self.kit, self.run, 'target')
        self.center.removeObserver_.assert_called_once_with(1)


if __name__ == '__main__':
    unittest.main()
