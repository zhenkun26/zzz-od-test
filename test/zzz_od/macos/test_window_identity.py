"""仅加载窗口模块。系统窗口列表和采集器都由测试提供，任何平台都不接触设备。"""

import sys
import unittest
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

Rect = namedtuple('Rect', 'x1 y1 x2 y2')


def _load_window() -> ModuleType:
    root = Path(__file__).resolve().parents[4]
    spec = spec_from_file_location('_window_identity', root / 'src/zzz_od/macos/window.py')
    assert spec is not None and spec.loader is not None
    window = module_from_spec(spec)
    fakes = {
        'AppKit': SimpleNamespace(),
        'ApplicationServices': SimpleNamespace(),
        'Quartz': SimpleNamespace(
            kCGWindowListOptionOnScreenOnly=1, kCGWindowListExcludeDesktopElements=2,
        ),
        'cv2': SimpleNamespace(),
        'numpy': SimpleNamespace(),
        'objc': SimpleNamespace(autorelease_pool=nullcontext),
        'PIL': SimpleNamespace(Image=None, ImageCms=None),
        'one_dragon.base.geometry.point': SimpleNamespace(Point=tuple),
        'one_dragon.base.geometry.rectangle': SimpleNamespace(Rect=Rect),
        spec.name: window,
    }
    with patch.dict(sys.modules, fakes):
        spec.loader.exec_module(window)
    return window


class TestWindowIdentity(unittest.TestCase):
    def setUp(self) -> None:
        window = _load_window()
        self.module = window
        window.time = SimpleNamespace(monotonic=lambda: 1.0)
        self.clock = window.time
        self.win = window.CloudWindow(160, 90)
        frame = Rect(0, 0, 960, 540)
        self.view = window.Viewport(11, frame, frame, 160, 90)
        self.windows = [{
            'kCGWindowOwnerPID': 11, 'kCGWindowLayer': 0, 'kCGWindowNumber': 37,
            'kCGWindowBounds': {'X': 0, 'Y': 0, 'Width': 960, 'Height': 540},
        }]
        window.cg.CGWindowListCopyWindowInfo = lambda *_: self.windows
        self.win._layout = Mock(return_value=self.view)
        self.win._capture_png = Mock(side_effect=lambda view, _: (view, object()))

    def test_unconfirmed_window_never_activates_an_existing_client(self) -> None:
        window = self.module
        app = Mock()
        app.processIdentifier.return_value = self.view.pid
        apps = window.AppKit.NSRunningApplication = Mock()
        running = apps.runningApplicationsWithBundleIdentifier_
        window.AppKit.NSApplicationActivateIgnoringOtherApps = 1
        window.cloud_client_url = Mock(return_value='installed')
        window.ax = Mock()
        attributes = {'AXMainWindow': 'main', 'AXMinimized': False}
        window._attr = lambda _, name: attributes.get(name)
        window._frame = lambda _: self.view.frame
        window.subprocess = Mock()
        self.win.layout = Mock(return_value=None)
        visible = self.windows.copy()
        for clients, layout, windows, minimized in (
            ([app], None, visible, False),
            ([app, app], self.view, visible, False),
            ([app], self.view, [], False),
            ([app], self.view, visible, True),
            ([app], self.view, visible, None),
        ):
            with self.subTest(clients=len(clients), visible=bool(windows), minimized=minimized):
                running.return_value = clients
                self.win._layout.return_value = layout
                attributes['AXMinimized'] = minimized
                self.windows[:] = windows
                with self.assertRaises(RuntimeError):
                    self.win.open()
                window.subprocess.run.assert_not_called()
                app.unhide.assert_not_called()
                app.activateWithOptions_.assert_not_called()
                window.ax.AXUIElementPerformAction.assert_not_called()
        attributes['AXMinimized'] = False
        with patch.object(window, '_window_id', side_effect=[37, 38]), self.assertRaises(RuntimeError):
            self.win.open()
        self.win.layout.side_effect = [None, window.replace(self.view, window_id=37)]
        self.win.open()
        app.activateWithOptions_.assert_called_once_with(1)
        window.ax.AXUIElementPerformAction.assert_called_once_with('main', 'AXRaise')
        window.subprocess.run.assert_not_called()
        self.win.layout.side_effect = [None, window.replace(self.view, window_id=38)]
        self.assertFalse(self.win.active())
        running.return_value = []
        self.win.layout.side_effect = None
        self.assertFalse(self.win.active())
        self.win.open()
        window.subprocess.run.assert_called_once_with(
            ['/usr/bin/open', '-b', window.BUNDLE_ID], check=True, timeout=10,
        )

    def test_unknown_minimized_state_cannot_supply_a_frame(self) -> None:
        window = self.module
        del self.win._layout
        app = Mock()
        app.processIdentifier.return_value = self.view.pid
        window._application = lambda: app
        window.ax = Mock()
        root = {'AXWindows': [{'AXChildren': [{'AXRole': 'AXGroup'}]}]}
        window.ax.AXUIElementCreateApplication.return_value = root
        window._attr = dict.get
        window._frame = lambda _: SimpleNamespace(
            x1=0, y1=0, x2=960, y2=540, width=960, height=540,
        )
        self.assertIsNone(self.win.layout())
        root['AXWindows'][0]['AXMinimized'] = True
        self.assertIsNone(self.win.layout())
        root['AXWindows'][0]['AXMinimized'] = False
        self.assertIsNotNone(self.win.layout())

    def test_native_button_requires_exact_action_in_the_focused_window(self) -> None:
        window = self.module
        view = self.win.layout(foreground=True)
        self.assertEqual(view.window_id, 37)
        point = (480, 360)
        label = '开始游戏'
        focused = {'frame': view.frame, 'id': 1}
        root = {'AXFocusedWindow': focused}
        button = {
            'AXRole': 'AXButton', 'AXDescription': label, 'AXEnabled': True,
            'AXWindow': focused, 'frame': Rect(400, 320, 560, 400),
        }
        window.ax = Mock()
        window.ax.AXUIElementCreateApplication.return_value = root
        hit = window.ax.AXUIElementCopyElementAtPosition
        hit.return_value = (0, button)
        actions = window.ax.AXUIElementCopyActionNames
        actions.return_value = (0, ['AXPress'])
        window._attr = dict.get
        window._frame = lambda element: element['frame']

        self.assertIs(self.win.native_button(view, point, label), button)
        window.ax.AXUIElementCreateApplication.assert_called_with(view.pid)
        hit.assert_called_with(root, *point, None)
        actions.assert_called_with(button, None)

        # 同一位置可能换成付费入口，文字包含目标名或外框相同也不能代替身份核验。
        for change in (
            {'AXDescription': '充值'},
            {'AXDescription': '充值并开始游戏'},
            {'AXRole': 'AXStaticText'},
            {'AXEnabled': False},
            {'AXWindow': {'frame': view.frame, 'id': 2}},
            {'frame': Rect(100, 100, 260, 180)},
        ):
            with self.subTest(change=change), patch.dict(button, change):
                self.assertIsNone(self.win.native_button(view, point, label))
        with patch.dict(root, AXFocusedWindow=None), patch.dict(button, AXWindow=None):
            self.assertIsNone(self.win.native_button(view, point, label))
        with patch.dict(focused, frame=Rect(0, 1, 960, 541)):
            self.assertIsNone(self.win.native_button(view, point, label))
        actions.return_value = (0, ['AXShowMenu'])
        self.assertIsNone(self.win.native_button(view, point, label))
        actions.return_value = (0, ['AXPress'])
        with patch.dict(self.windows[0], kCGWindowNumber=38):
            self.assertIsNone(self.win.native_button(view, point, label))
        self.win._layout.return_value = None
        self.assertIsNone(self.win.native_button(view, point, label))
        window.ax.AXUIElementPerformAction.assert_not_called()

    def test_reset_requires_new_frame_even_on_immediate_return(self) -> None:
        self.assertIsNotNone(self.win.input_view())
        self.win.invalidate_capture()
        self.win._capture_png.side_effect = None
        self.win._capture_png.return_value = None
        self.assertIsNone(self.win.input_view())

    def test_explicit_restore_waits_for_same_client_in_foreground(self) -> None:
        window = self.module
        client = Mock()
        client.processIdentifier.return_value = self.view.pid
        window._application = Mock(return_value=client)
        window.subprocess = Mock()
        window.time.sleep = Mock()
        view = window.replace(self.view, window_id=37)
        self.win.layout = Mock(side_effect=[None, None, view])
        self.assertTrue(self.win.restore_foreground())
        window.subprocess.run.assert_called_once_with(
            ['/usr/bin/open', '-b', window.BUNDLE_ID], check=True, timeout=10,
        )
        self.assertTrue(all(c.kwargs == {'foreground': True} for c in self.win.layout.call_args_list))
        self.win.layout.side_effect = [None, window.replace(view, pid=12)]
        self.assertFalse(self.win.restore_foreground())
        window._application.return_value = None
        window.subprocess.run.reset_mock()
        self.assertFalse(self.win.restore_foreground())
        window.subprocess.run.assert_not_called()

    def test_swap_during_capture_discards_frame(self) -> None:
        def swap(*_args: object) -> object:
            self.windows[0]['kCGWindowNumber'] = 42
            return object()

        self.win._capture_png.side_effect = swap
        self.assertIsNone(self.win.capture())

    def test_swap_after_capture_requires_new_observation(self) -> None:
        original = self.win.input_view()
        self.assertIsNotNone(original)
        self.windows[0]['kCGWindowNumber'] = 42
        self.assertIsNone(self.win.input_view())
        self.win._capture_png.assert_called_once()
        self.assertIsNotNone(self.win.capture())
        replacement = self.win.input_view()
        self.assertIsNotNone(replacement)
        self.assertNotEqual(original, replacement)

    def test_collision_and_null_id_refuse_capture(self) -> None:
        game = self.windows[0]
        self.windows.append({**game, 'kCGWindowNumber': 42})
        self.assertIsNone(self.win.input_view())
        self.assertIsNone(self.win.capture())
        self.windows[:] = [{**game, 'kCGWindowNumber': 0}]
        self.assertIsNone(self.win.capture())
        self.win._capture_png.assert_not_called()

    def test_focused_window_must_be_the_window_captured(self) -> None:
        # AXWindows 顺序与 AXFocusedWindow 可能不同。
        other = Rect(0, 0, 1200, 675)
        second = type(self.view)(11, other, other, 160, 90)
        self.windows.append({
            **self.windows[0], 'kCGWindowNumber': 42,
            'kCGWindowBounds': {'X': 0, 'Y': 0, 'Width': 1200, 'Height': 675},
        })
        self.win._layout.side_effect = lambda *, foreground=False: (
            self.view if foreground else second
        )
        self.assertIsNone(self.win.input_view())

    def test_late_capture_cannot_undo_focus_loss(self) -> None:
        entered, resume = Event(), Event()

        def delayed(view: object, _wid: int) -> tuple[object, object]:
            entered.set()
            self.assertTrue(resume.wait(3))
            return view, object()

        self.win._capture_png.side_effect = delayed
        with ThreadPoolExecutor(max_workers=1) as worker:
            old = worker.submit(self.win.capture)
            try:
                self.assertTrue(entered.wait(3))
                self.win._layout.return_value = None
                self.assertIsNone(self.win.input_view())
                self.win._layout.return_value = self.view
            finally:
                resume.set()
            self.assertIsNone(old.result(timeout=3))
        self.win._capture_png.side_effect = None
        self.win._capture_png.return_value = None
        self.assertIsNone(self.win.input_view())

    def test_superseded_refresh_never_erases_a_newer_frame(self) -> None:
        entered, resume = Event(), Event()

        def first_frame(view: object, _wid: int) -> tuple[object, object]:
            entered.set()
            self.assertTrue(resume.wait(3))
            return view, object()

        self.win._capture_png.side_effect = first_frame
        with ThreadPoolExecutor(max_workers=1) as worker:
            old = worker.submit(self.win.input_view)
            try:
                self.assertTrue(entered.wait(3))
                self.win._capture_png.side_effect = None
                self.win._capture_png.return_value = (self.win.layout(foreground=True), object())
                self.assertIsNotNone(self.win.capture())
            finally:
                resume.set()
            self.assertIsNone(old.result(timeout=3))
        self.win._capture_png.return_value = None
        self.assertIsNotNone(self.win.input_view())
        self.assertEqual(self.win._capture_png.call_count, 2)

    def test_inflight_capture_preserves_last_confirmed_identity(self) -> None:
        self.assertIsNotNone(self.win.capture())
        entered, resume = Event(), Event()

        def delayed(view: object, wid: int) -> tuple[object, object]:
            if wid == 37:
                entered.set()
                self.assertTrue(resume.wait(3))
            return view, object()

        self.win._capture_png.side_effect = delayed
        with ThreadPoolExecutor(max_workers=1) as worker:
            old = worker.submit(self.win.capture)
            try:
                self.assertTrue(entered.wait(3))
                self.windows[0]['kCGWindowNumber'] = 42
                self.assertIsNone(self.win.input_view())
                self.windows[0]['kCGWindowNumber'] = 37
            finally:
                resume.set()
            self.assertIsNone(old.result(timeout=3))
        self.assertIsNone(self.win.input_view())
        self.windows[0]['kCGWindowNumber'] = 42
        self.assertIsNotNone(self.win.capture())
        self.assertIsNotNone(self.win.input_view())

    def test_implicit_refresh_cannot_adopt_another_window(self) -> None:
        self.assertIsNotNone(self.win.capture())
        self.win._layout.return_value = None
        self.assertIsNone(self.win.input_view())

        def swap_on_capture(*, foreground: bool = False) -> object:
            if not foreground:
                self.windows[0]['kCGWindowNumber'] = 42
            return self.view

        self.win._layout.side_effect = swap_on_capture
        self.assertIsNone(self.win.input_view())
        self.assertIsNone(self.win.input_view())
        self.win._capture_png.assert_called_once()

    def test_slow_foreground_recheck_rejects_expired_frame(self) -> None:
        def delayed(*, foreground: bool = False) -> object:
            if foreground and self.win._capture_png.called:
                self.clock.monotonic = lambda: 2.0
            return self.view

        self.win._layout.side_effect = delayed
        self.assertIsNone(self.win.input_view())


if __name__ == '__main__':
    unittest.main()
