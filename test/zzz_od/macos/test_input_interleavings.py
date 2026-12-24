"""直接加载生产控制器，只用替身设备和显式同步点，无须 PyObjC 或 pytest。"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[4] / 'src'


class Device:
    def __init__(self) -> None:
        self.position = (1, 1)
        self.events = []
        self.fail = set()

    def press(self, key) -> None:
        self.events.append(('down', key))

    def release(self, key) -> None:
        if key in self.fail:
            self.events.append(('unknown', key))
            raise OSError('设备拒绝松开')
        self.events.append(('up', key))

    def type(self, text: str) -> None:
        self.events.append(('text', text))

    def tap(self, key) -> None:
        self.events.append(('tap', key))


def _load_controller():
    """用临时模块表替代框架外围和系统库，不改控制器方法或测试进程的搜索路径。"""
    def stub(name: str, **members) -> ModuleType:
        if '.' in name:
            parent, _, attr = name.rpartition('.')
            package = sys.modules.get(parent) or stub(parent)
        module = ModuleType(name)
        module.__dict__.update(members)
        sys.modules[name] = module
        if '.' in name:
            setattr(package, attr, module)
        return module

    def load(name: str) -> ModuleType:
        path = SRC / (name.replace('.', '/') + '.py')
        module = stub(name)
        importlib.util.spec_from_file_location(name, path).loader.exec_module(module)
        return module

    with patch.dict(sys.modules):
        for package in ('one_dragon', 'zzz_od'):
            for key in tuple(sys.modules):
                if key == package or key.startswith(package + '.'):
                    del sys.modules[key]
        stub('ApplicationServices')
        stub('Quartz', CGEventPost=Mock(), kCGHIDEventTap=1, CGEventCreateMouseEvent=Mock(),
             kCGEventMouseMoved=2, CGEventSetIntegerValueField=Mock(),
             kCGMouseEventDeltaX=3, kCGMouseEventDeltaY=4,
             CGEventCreateScrollWheelEvent=Mock(), kCGScrollEventUnitLine=5,
             CGEventSetLocation=Mock())
        stub('pynput', keyboard=SimpleNamespace(Controller=Device, Listener=Mock,
             Key=Enum('Key', 'enter alt cmd'),
             KeyCode=type('Code', (), {'from_vk': int, 'from_char': ord})),
             mouse=SimpleNamespace(Controller=Device, Button=Enum('Button', 'left')))
        stub('one_dragon.utils.log_utils', log=Mock())
        stub('one_dragon.utils', log_utils=sys.modules['one_dragon.utils.log_utils'])
        stub('one_dragon.base.controller.controller_base', ControllerBase=object)
        stub('one_dragon.base.geometry.point', Point=lambda x, y: (x, y))
        stub('zzz_od.macos.window', CloudWindow=Mock(), Viewport=object,
             cloud_text_editor=Mock(return_value=None))
        load('one_dragon.base.controller.drag_timing')
        root = 'one_dragon.base.controller.pc_button.'
        stub(root + 'macos_keyboard', NUMPAD_NAMES={}, KeyboardListener=Mock, shortcut_key_names=Mock())
        for name in ('pc_button_utils', 'pc_button_controller', 'keyboard_mouse_controller'):
            load(root + name)
        if (SRC / 'zzz_od/macos/input_gate.py').exists():
            load('zzz_od.macos.input_gate')
        controller = load('zzz_od.macos.controller')
        # 冻结版的组合键循环在父类。两层共用同一个替身时钟，不改进程的 time.sleep。
        controller.time = SimpleNamespace()
        sys.modules[root + 'pc_button_controller'].time = controller.time
        return controller


def valid_history(events: list) -> bool:
    return events == [('down', 119), ('up', 119), ('down', 119)]


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mac = _load_controller()

    def setUp(self) -> None:
        self.view = SimpleNamespace(content=SimpleNamespace(x1=0, y1=0, x2=100, y2=100),
                                    point=lambda pos: pos)
        self.mac.CloudWindow.return_value = Mock()
        self.mac.cloud_text_editor = Mock(return_value=None)
        self.mac.cg.CGEventPost.reset_mock()
        self.mac.time.sleep = lambda _: None
        self.mac.time.monotonic = time.monotonic
        self.ctrl = self.mac.MacController('screencapture', 100, 100)
        self.b = self.ctrl.btn_controller
        self.b.window.input_view.return_value = self.view
        self.keys = self.b.keyboard

    @contextmanager
    def parked(self, fn, *args, check=False, pause_at=0.125):
        entered, unblock = threading.Event(), threading.Event()

        def park(delay=0.125):
            if delay == pause_at and not entered.is_set():
                entered.set()
                if not unblock.wait(4):
                    raise TimeoutError('测试同步点未放行')
            return self.view

        if check:
            self.b.window.input_view.side_effect = park
        else:
            self.mac.time.sleep = park
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fn, *args)
            try:
                if not entered.wait(2):
                    future.result(timeout=1)
                    self.fail('操作跳过了测试同步点')
                yield future
            finally:
                unblock.set()
            with suppress(self.mac.InputUnavailable):
                future.result(timeout=3)

    def test_oracle_rejects_missing_and_extra_up(self):
        ok = [('down', 119), ('up', 119), ('down', 119)]
        self.assertTrue(valid_history(ok))
        self.assertFalse(valid_history(ok[::2]))
        self.assertFalse(valid_history(ok + [ok[1]]))

    def test_old_timer(self) -> None:
        with self.parked(self.b.press, 'w', .125) as pending:
            self.b.reset()
            self.b.press('w')
        self.assertTrue(valid_history(self.keys.events), self.keys.events)
        self.assertIsInstance(pending.exception(), self.mac.InputUnavailable)
        self.assertTrue(self.b.is_held('w'))
        self.b.release('w')
        self.assertFalse(self.b.is_held('w'))

    def test_cursor_drift_during_final_window_check_cancels_click(self) -> None:
        target = (3, 4)
        drifted = (80, 90)

        def verify_window() -> SimpleNamespace:
            # 窗口复核可能等待新帧，期间用户可以把指针移到同一窗口的另一个按钮。
            if press.called and self.b.mouse.position == target:
                self.b.mouse.position = drifted
            return self.view

        with patch.object(self.b, 'press', wraps=self.b.press) as press:
            self.b.window.input_view.side_effect = verify_window
            clicked = self.ctrl.click(target)
        self.assertEqual(self.b.mouse.position, drifted)
        self.assertEqual(self.b.mouse.events, [])
        self.assertFalse(clicked)

    def test_cloud_start_uses_native_button_without_moving_the_pointer(self) -> None:
        area = SimpleNamespace(text='开始游戏', rect=SimpleNamespace(x1=10, y1=20, x2=50, y2=60))
        loader = SimpleNamespace(current_screen_name='云绝区零-首页', get_area=Mock(return_value=area))
        self.ctrl.cloud_session = SimpleNamespace(ctx=SimpleNamespace(screen_loader=loader))
        pos = SimpleNamespace(x=30, y=40)
        self.view.point = lambda point: (point.x, point.y)
        pointer = self.b.mouse.position
        resolve = self.ctrl.game_win.native_button
        button = object()
        resolve.side_effect = [None, button, button]
        with patch.object(self.mac.ax, 'AXUIElementPerformAction', create=True) as press:
            press.side_effect = [0, -25204]
            self.assertFalse(self.ctrl.click(pos))
            press.assert_not_called()
            self.assertTrue(self.ctrl.click(pos))
            resolve.assert_called_with(self.view, (30, 40), area.text)
            press.assert_called_once_with(button, 'AXPress')
            # 超时后重试节点不能再次提交，尤其不能改发物理点击。
            self.assertFalse(self.ctrl.click(pos))
            self.assertFalse(self.ctrl.click(pos))
            self.assertEqual(press.call_count, 2)
            self.assertEqual(self.b.mouse.events, [])
            self.assertEqual(self.b.mouse.position, pointer)
            loader.current_screen_name = '大世界-普通'
            self.assertTrue(self.ctrl.click(pos))
            self.assertEqual([event for event, _ in self.b.mouse.events], ['down', 'up'])

    def test_mouse_and_alt_held_by_new_action(self):
        for alt in (False, True):
            with self.subTest(alt=alt):
                with self.parked(self.ctrl.click, (3, 4), .125, alt):
                    self.b.reset()
                    if alt:
                        self.b.press('alt')
                    self.b.press('mouse_left')
                self.assertTrue(self.b.is_held('mouse_left'))
                self.assertEqual(self.b.is_held('alt'), alt)
                self.b.reset()

    def test_old_drag(self):
        timing = self.mac.DragTiming(.125, .1, 0)
        def drag():
            self.ctrl.drag_to((90, 91), (3, 4), timing=timing)
        with self.parked(drag):
            self.b.reset()
            self.b.press('mouse_left')
        self.assertEqual(self.b.mouse.position, (3, 4))
        self.assertTrue(self.b.is_held('mouse_left'))

    def test_check_then_reset(self):
        with self.parked(self.b.press, 'w', check=True):
            self.b.reset()
        self.assertEqual(self.keys.events, [])

    def test_release_failure(self):
        self.b.press('w')
        self.b.press('a')
        self.keys.fail.add(119)
        with self.assertRaises(RuntimeError):
            self.b.reset()
        self.assertTrue(self.b.is_held('w'))
        self.assertFalse(self.b.is_held('a'))
        self.assertIn(('up', 97), self.keys.events)
        with self.assertRaises(RuntimeError):
            self.b.press('z')
        with self.assertRaises(RuntimeError):
            self.b.resume()
        self.keys.fail.clear()
        self.b.shutdown()
        self.assertFalse(self.b.is_held('w'))
        self.assertEqual(self.keys.events[-1], ('up', 119))

    def test_alias_conflict(self):
        with self.parked(self.b.press, 'vk_6', .125), self.assertRaises(RuntimeError):
            self.b.press('vk_06')
        self.assertEqual(self.keys.events, [('down', 6), ('up', 6)])

    def test_editor_changed_from_none(self):
        with self.parked(self.keys.type, 'AB', .125):
            self.mac.cloud_text_editor.return_value = object()
        self.assertEqual(self.keys.events, [('text', 'A')])

    def test_pause_before_return(self):
        self.mac.cloud_text_editor.return_value = object()
        with self.parked(self.keys.type, 'A', .125):
            self.b.reset()
        self.assertEqual(self.keys.events, [('text', 'A')])

    def test_combo_aborted(self):
        self.b.combo_press_time = .125
        with self.parked(self.b.tap_combo, ['w', 'a']):
            self.b.reset()
            self.b.press('w')
        self.assertTrue(valid_history(self.keys.events), self.keys.events)

    def test_stop_and_reopen(self):
        self.b.press('w')
        self.b.suspend()
        with self.assertRaises(RuntimeError):
            self.b.press('a')
        self.b.resume()
        self.b.press('w')
        self.assertTrue(valid_history(self.keys.events))
        self.b.shutdown()
        with self.assertRaises(RuntimeError):
            self.b.resume()

    def test_cross_thread_cleanup_after_stop_does_not_release_twice(self) -> None:
        # 运行槽先同步松键，战斗上下文随后会在另一个线程逐个清理动作键。
        self.b.gate.worker = threading.current_thread()
        self.b.press('w')
        with ThreadPoolExecutor(max_workers=1) as cleanup:
            with self.assertRaises(self.mac.InputUnavailable):
                cleanup.submit(self.b.release, 'w').result(timeout=3)
            self.assertTrue(self.b.is_held('w'))
            self.b.suspend()
            cleanup.submit(self.b.release, 'w').result(timeout=3)
            self.b.shutdown()
            cleanup.submit(self.b.release, 'mouse_left').result(timeout=3)
        self.assertEqual(self.keys.events, [('down', 119), ('up', 119)])
        self.assertEqual(self.b.mouse.events, [])
        self.assertFalse(self.b.faulted)

    def test_late_activation_request_cannot_raise_a_background_window(self) -> None:
        self.ctrl.game_win.layout.return_value = None
        with self.assertRaises(self.mac.InputUnavailable):
            self.ctrl.active_window()
        self.ctrl.game_win.layout.assert_called_once_with(foreground=True)
        self.ctrl.game_win.active.assert_not_called()
        self.ctrl.game_win.open.assert_not_called()

    def test_old_explicit_release_after_new_owner(self) -> None:
        def first_owner() -> None:
            self.b.press('w')
            self.mac.time.sleep(0.125)
            self.b.release('w')

        with self.parked(first_owner):
            self.b.suspend()
            self.b.resume()
            self.b.press('w')
        self.assertTrue(valid_history(self.keys.events), self.keys.events)
        self.assertFalse(self.b.faulted)
        self.b.release('w')
        self.assertFalse(self.b.is_held('w'))

    def test_late_capture_must_not_drain_new_owner(self) -> None:
        def capture() -> None:
            self.mac.time.sleep(0.125)
            return None

        self.ctrl.game_win.capture.side_effect = capture
        self.ctrl.game_win.is_win_valid = False
        self.b.press('w')
        with self.parked(self.ctrl.get_screenshot) as future:
            self.b.suspend()
            self.b.resume()
            self.b.press('w')
        self.assertIsNone(future.result())
        self.assertTrue(valid_history(self.keys.events), self.keys.events)
        self.b.release('w')

    def test_preview_started_during_pause_is_stale_after_resume(self) -> None:
        def capture() -> None:
            self.mac.time.sleep(0.125)
            return None

        self.ctrl.game_win.capture.side_effect = capture
        self.ctrl.game_win.is_win_valid = False
        self.b.press('w')
        self.b.suspend()
        with self.parked(self.ctrl.get_screenshot, True) as future:
            self.b.resume()
            self.b.press('w')
        self.assertIsNone(future.result())
        self.assertTrue(valid_history(self.keys.events), self.keys.events)
        self.b.release('w')

    def test_alt_focus_loss_before_cursor_move(self) -> None:
        original = self.b.mouse.position
        with self.parked(self.ctrl.click, (33, 45), 0.1, True, pause_at=0.2) as future:
            self.b.window.input_view.return_value = None
        self.assertFalse(future.result())
        self.assertEqual(self.b.mouse.position, original)
        self.assertEqual(self.b.mouse.events, [])
        self.assertFalse(self.b.is_held('alt'))

    def test_drag_reacquire_in_release_wait(self) -> None:
        def drag() -> None:
            self.ctrl.drag_to((74, 12), (22, 12), timing=self.mac.DragTiming(0, 0.1, 0.125))

        self.mac.time.monotonic = Mock(side_effect=[0.0, 0.2])
        with self.parked(drag) as future:
            self.b.suspend()
            self.b.resume()
            self.b.press('mouse_left')
        self.assertIsInstance(future.exception(), self.mac.InputUnavailable)
        self.assertTrue(self.b.is_held('mouse_left'))
        self.assertEqual([ev for ev, _ in self.b.mouse.events], ['down', 'up', 'down'])
        self.b.release('mouse_left')

    def test_failed_explicit_release_drains_peers(self) -> None:
        self.b.press('a')
        self.b.press('w')
        self.keys.fail.add(119)
        with self.assertRaises(self.mac.ReleaseUnconfirmed):
            self.b.release('w')
        self.assertTrue(self.b.is_held('w'))
        self.assertFalse(self.b.is_held('a'))
        self.assertIn(('up', 97), self.keys.events)
        self.assertTrue(self.b.faulted)
        self.keys.fail.clear()
        self.b.shutdown()
        self.assertEqual(self.keys.events[-1], ('up', 119))

    def test_text_release_failure_latches(self) -> None:
        # 仅在本例把字符发送拆为按下和松开，模拟设备在按下后才抛错。
        def write(device: Device, char: str) -> None:
            device.press(ord(char))
            device.release(ord(char))

        self.keys.fail.add(97)
        with patch.object(Device, 'type', write), self.assertRaises(self.mac.ReleaseUnconfirmed):
            self.keys.type('a')
        self.assertTrue(self.b.faulted)
        self.assertTrue(self.b.is_held('a'))
        self.keys.fail.clear()
        with self.assertRaises(self.mac.ReleaseUnconfirmed):
            self.b.press('z')
        self.b.shutdown()
        self.assertNotIn(('down', 122), self.keys.events)
        self.assertEqual(self.keys.events[-1], ('up', 97))

    def test_cancelled_shortcut_does_not_claim_success(self) -> None:
        with self.parked(self.ctrl.click, (33, 45), 0.1, True, 'map', pause_at=0.1) as future:
            self.b.suspend()
            self.b.resume()
            self.b.press('w')
        self.assertFalse(future.result())
        self.assertIsNone(self.ctrl._last_shortcut)
        self.assertTrue(self.b.is_held('w'))
        self.b.release('w')

    def test_competing_pointer_actions_cannot_turn_click_into_drag(self) -> None:
        actions = {
            'click': lambda: self.ctrl.click((44, 33)),
            'scroll': lambda: self.ctrl.scroll(2, (44, 33)),
            'move': lambda: self.ctrl.mouse_move((44, 33)),
            'relative': lambda: self.ctrl.move_mouse_relative(24, 14),
        }
        for name, action in actions.items():
            with self.subTest(action=name):
                self.mac.cg.CGEventPost.reset_mock()
                with self.parked(self.ctrl.click, (4, 4), 0.125) as owner:
                    self.assertTrue(self.b.is_held('mouse_left'))
                    if name == 'click':
                        self.assertFalse(action())
                    else:
                        with self.assertRaises(RuntimeError):
                            action()
                    self.assertEqual(self.b.mouse.position, (4, 4))
                    self.mac.cg.CGEventPost.assert_not_called()
                self.assertTrue(owner.result())
                self.assertFalse(self.b.is_held('mouse_left'))

    def test_reset_callback_cannot_clobber_new_movement(self) -> None:
        reset = self.b._on_reset

        def delayed_reset() -> None:
            self.mac.time.sleep(0.125)
            reset()

        self.b.press('w')
        self.ctrl.is_moving = True
        with patch.object(self.b, '_on_reset', delayed_reset), self.parked(self.b.reset):
            with self.assertRaises(self.mac.InputUnavailable):
                self.b.press('w')
            self.assertFalse(self.b.is_held('w'))
        self.assertFalse(self.ctrl.is_moving)
        self.b.press('w')
        self.assertTrue(valid_history(self.keys.events), self.keys.events)
        self.b.release('w')

    def test_unpaired_release_does_not_silently_transfer_ownership(self) -> None:
        self.b.press('w')
        with ThreadPoolExecutor(max_workers=1) as executor:
            unexpected = executor.submit(self.b.release, 'w')
            with self.assertRaises(self.mac.ReleaseUnconfirmed):
                unexpected.result(timeout=3)
        self.assertTrue(self.b.faulted)
        self.assertFalse(self.b.is_held('w'))
        self.assertEqual(self.keys.events, [('down', 119), ('up', 119)])
        with self.assertRaises(self.mac.ReleaseUnconfirmed):
            self.b.resume()

    def test_partial_motion_does_not_resume_after_reset(self) -> None:
        for name, fn, args, delay in (
            ('转向', self.ctrl.move_mouse_relative, (80, 20), 1 / 60),
            ('滚轮', self.ctrl.scroll, (3, (44, 33)), 0.05),
        ):
            with self.subTest(action=name):
                self.mac.cg.CGEventPost.reset_mock()
                with self.parked(fn, *args, pause_at=delay):
                    self.assertEqual(self.mac.cg.CGEventPost.call_count, 1)
                    self.b.reset()
                    self.ctrl.mouse_move((35, 24))
                self.assertEqual(self.mac.cg.CGEventPost.call_count, 1)
                self.assertEqual(self.b.mouse.position, (35, 24))

    def test_timers_crossing_preview_and_pause(self) -> None:
        """两个真实线程，遍历 T(旧计时结束)、B<C(预览开始/失败)、P<R<N 的全部交错。"""
        searched = 0
        self.ctrl.game_win.is_win_valid = False
        for order in itertools.permutations('TBCPRN'):
            if not (order.index('B') < order.index('C') and
                    order.index('P') < order.index('R') < order.index('N')):
                continue
            searched += 1
            with self.subTest(trace=''.join(order)):
                self.b.reset()
                self.keys.events.clear()
                begun, finish = threading.Event(), threading.Event()

                def preview(start=begun, end=finish):
                    start.set()
                    if not end.wait(4):
                        raise TimeoutError()
                    return None

                self.ctrl.game_win.capture.side_effect = preview
                with ThreadPoolExecutor(max_workers=1) as worker, ExitStack() as timer:
                    timer.enter_context(self.parked(self.b.press, 'w', .125))
                    try:
                        for step in order:
                            if step == 'T':
                                timer.close()
                            elif step == 'B':
                                pending = worker.submit(self.ctrl.get_screenshot)
                                self.assertTrue(begun.wait(2))
                            elif step == 'C':
                                finish.set()
                                self.assertIsNone(pending.result(timeout=3))
                            elif step == 'P':
                                self.b.suspend()
                            elif step == 'R':
                                self.b.resume()
                            else:
                                self.b.press('w')
                    finally:
                        finish.set()
                # 只有在恢复后才发起、并在新键按下后才失败的预览能清理新键。
                must_clear = order.index('B') > order.index('R') and order.index('C') > order.index('N')
                expected = [('down', 119), ('up', 119), ('down', 119)]
                if must_clear:
                    expected.append(('up', 119))
                self.assertEqual(self.keys.events, expected)
                self.assertEqual(self.b.is_held('w'), not must_clear)
        self.assertEqual(searched, 60)

    def test_bounded_orders(self):
        # 穷举一个旧定时器 T 与 P(暂停)、R(恢复)、N(新按下)的四种相对次序。
        for order in itertools.permutations('TPRN'):
            if not order.index('P') < order.index('R') < order.index('N'):
                continue
            with self.subTest(order=''.join(order)):
                self.keys.events.clear()
                actions = {'P': self.b.suspend, 'R': self.b.resume, 'N': lambda: self.b.press('w')}
                with self.parked(self.b.press, 'w', .125):
                    for action in order[:order.index('T')]:
                        actions[action]()
                for action in order[order.index('T') + 1:]:
                    actions[action]()
                self.assertTrue(valid_history(self.keys.events), self.keys.events)
                self.b.release('w')


if __name__ == '__main__':
    unittest.main()
