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
        self.win._capture_png = Mock(return_value=object())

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

        def delayed(*_args: object) -> object:
            entered.set()
            self.assertTrue(resume.wait(3))
            return object()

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

        def first_frame(*_args: object) -> object:
            entered.set()
            self.assertTrue(resume.wait(3))
            return object()

        self.win._capture_png.side_effect = first_frame
        with ThreadPoolExecutor(max_workers=1) as worker:
            old = worker.submit(self.win.input_view)
            try:
                self.assertTrue(entered.wait(3))
                self.win._capture_png.side_effect = None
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

        def delayed(_view: object, wid: int) -> object:
            if wid == 37:
                entered.set()
                self.assertTrue(resume.wait(3))
            return object()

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
