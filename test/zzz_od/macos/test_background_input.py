"""定向输入的取消与焦点安全测试。系统调用、通知和事件发送均用替身。"""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test.conftest import TestContext

from one_dragon.base.geometry.rectangle import Rect
from zzz_od.macos.background import Action, Blocked, Observation, Task
from zzz_od.macos.background_display import Display, DisplayBinding, Edges

if sys.platform != 'darwin':
    pytest.skip('需要 macOS 系统库', allow_module_level=True)

from zzz_od.macos import background_input as native
from zzz_od.macos.window import Viewport


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    screen = Rect(30, 60, 990, 600)
    view = Viewport(23, screen, screen, 1920, 1080, 91, False)
    main = {'AXSubrole': 'AXStandardWindow', 'AXMinimized': False}
    root = {'AXWindows': [main], 'AXFrontmost': False}
    app = Mock()
    app.isTerminated.return_value = app.isHidden.return_value = False
    app.processIdentifier.return_value = view.pid
    system = Mock()
    system.AXUIElementSetMessagingTimeout.return_value = 0
    system.AXUIElementCreateApplication.return_value = root
    kit = Mock()
    kit.NSRunningApplication.runningApplicationsWithBundleIdentifier_.return_value = []
    kit.NSRunningApplication.runningApplicationWithProcessIdentifier_.return_value = app
    kit.NSWorkspaceDidActivateApplicationNotification = 'activate'
    kit.NSWorkspaceApplicationKey = 'app'
    center = kit.NSWorkspace.sharedWorkspace.return_value.notificationCenter.return_value
    center.addObserverForName_object_queue_usingBlock_.side_effect = ['activate', 'sleep', 'lock']
    quartz = Mock(kCGEventMouseMoved=5, kCGEventLeftMouseDown=1, kCGEventLeftMouseUp=2,
                  kCGMouseButtonLeft=0, kCGMouseEventWindowUnderMousePointer=91,
                  kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent=92)
    quartz.CGEventCreateKeyboardEvent.side_effect = lambda _, code, down: (code, down)
    quartz.CGEventCreateMouseEvent.side_effect = lambda _, kind, pt, _button: (kind, pt)
    monkeypatch.setattr(native, 'AppKit', kit)
    monkeypatch.setattr(native, 'ax', system)
    monkeypatch.setattr(native, 'cg', quartz)
    monkeypatch.setattr(native, '_session_ready', lambda: True)
    monkeypatch.setattr(native, '_application', lambda: app)
    monkeypatch.setattr(native, '_frame', lambda _: screen)
    monkeypatch.setattr(native, '_attr', dict.get)
    monkeypatch.setattr(native, '_identified', lambda v: v)
    monkeypatch.setattr(native, '_pump', lambda: None)
    monkeypatch.setattr(native, '_front_pid', lambda: 42)
    monkeypatch.setattr(native, '_cursor', lambda: (0, 0))
    monkeypatch.setattr(native, 'signal', Mock())
    win = Mock()
    win.layout.return_value = view
    win.capture_pinned.return_value = view, np.ones((4, 4, 3), np.uint8)
    driver = native.BackgroundInput(win, Mock(return_value=False), Mock(), Mock(return_value=10.0), Mock())
    return SimpleNamespace(driver=driver, app=app, center=center, quartz=quartz, root=root, main=main, kit=kit)


def test_mouse_targets_only_bound_pid_and_window(session: SimpleNamespace) -> None:
    device = session.driver
    with device.watch():
        frame = device.capture()
        device.send(frame, Action.BACK, (120, 190))
        with pytest.raises(Blocked, match='stale_frame'):
            device.send(frame, Action.BACK, (120, 190))
    assert [c.args for c in device.post.call_args_list] == [
        (23, (5, (120, 190))), (23, (1, (120, 190))), (23, (2, (120, 190))),
    ]
    for event in (5, 1, 2):
        for field in (91, 92):
            session.quartz.CGEventSetIntegerValueField.assert_any_call((event, (120, 190)), field, 91)
    session.quartz.CGEventPost.assert_not_called()
    session.quartz.CGWarpMouseCursorPosition.assert_not_called()
    assert session.center.removeObserver_.call_count == 3


@pytest.fixture
def extended(session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    primary = Display(7, Edges(0, 0, 1920, 1080), True, False, True, False, (1920, 1080), 0, 1)
    second = replace(primary, display_id=42, primary=False, bounds=Edges(1920, 0, 3840, 1080))
    area = Rect(1920, 60, 2880, 600)
    view = Viewport(23, area, area, 1920, 1080, 91, False)
    old = session.driver
    old.window.layout.return_value = view
    old.window.capture_pinned.return_value = view, np.ones((6, 10, 3), np.uint8)
    monkeypatch.setattr(native, '_frame', lambda _: old.window.layout.return_value.frame)
    session.kit.NSApplicationDidChangeScreenParametersNotification = 'display change'
    center = session.kit.NSNotificationCenter.defaultCenter.return_value
    center.addObserverForName_object_queue_usingBlock_.return_value = 'registered'
    load = Mock(return_value=(primary, second))
    edges = Mock(return_value=(Edges(1920, 60, 2880, 600),) * 2)
    driver = native.BackgroundInput(
        old.window, old.busy, old.post, old.clock, old.sleep, task=Task.SIGNIN,
        bind_display=lambda: DisplayBinding('secondary', load, edges),
    )
    return SimpleNamespace(driver=driver, session=session, center=center, load=load, edges=edges, view=view)


def test_default_mode_does_not_request_screen_metadata(session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    forbidden = Mock(side_effect=AssertionError('default mode must not enumerate displays'))
    monkeypatch.setattr(native, 'read_displays', forbidden)
    monkeypatch.setattr(native, 'read_window_edges', forbidden)
    with session.driver.watch():
        session.driver.capture()
    session.kit.NSNotificationCenter.defaultCenter.assert_not_called()
    forbidden.assert_not_called()


@pytest.mark.parametrize(('ax_left', 'cg_left'), [(1920.5, 1920), (1920, 1920.5), (1920.5, 1920.5)])
def test_raw_edges_guard_both_mouse_and_native_controls(
    extended: SimpleNamespace, ax_left: float, cg_left: float,
) -> None:
    driver = extended.driver
    extended.edges.return_value = (Edges(ax_left, 60, 2880, 600), Edges(cg_left, 60, 2880, 600))
    with driver.watch():
        shot = driver.capture()
        with pytest.raises(Blocked, match='invalid_point'):
            driver.send(shot, Action.BACK, (1920, 150))
        driver.post.assert_not_called()
        driver.send(shot, Action.BACK, (1921, 150))
        assert [c.args[1][0] for c in driver.post.call_args_list] == [5, 1, 2]
        driver.access = Mock()
        driver.send(driver.capture(), Action.DISMISS_IDLE, None)
        safe = driver.access.press.call_args.args[0]
        assert safe.content == extended.view.content
        assert not safe.contains(1920, 150) and safe.contains(1921, 150)
    assert driver.metrics['display_id'] == 42


@pytest.mark.parametrize(('fault', 'reason'), [
    ('unplug', 'display_changed'), ('mirror', 'display_changed'), ('fraction', 'display_window_changed'),
    ('move', 'ambiguous_window'), ('reconfigure', 'display_changed'),
])
def test_change_after_cursor_event_forbids_button_down(extended: SimpleNamespace, fault: str, reason: str) -> None:
    driver = extended.driver
    primary, second = extended.load.return_value

    def interrupt(_seconds: float) -> None:
        if fault == 'unplug':
            extended.load.return_value = (primary,)
        elif fault == 'mirror':
            extended.load.return_value = (primary, replace(second, mirrored=True))
        elif fault == 'fraction':
            extended.edges.return_value = (Edges(1920.25, 60, 2880, 600),) * 2
        elif fault == 'move':
            driver.window.layout.return_value = replace(extended.view, frame=Rect(1919, 60, 2879, 600))
        else:
            extended.center.addObserverForName_object_queue_usingBlock_.call_args.args[3](Mock())

    driver.sleep.side_effect = interrupt
    with pytest.raises(Blocked, match=f'^{reason}$'), driver.watch():
        driver.send(driver.capture(), Action.TELEPORT, (2420, 250))
    driver.post.assert_called_once_with(23, (5, (2420, 250)))
    assert driver.unconfirmed_action is None
    extended.center.removeObserver_.assert_called_once_with('registered')


@pytest.mark.parametrize('replaced', [False, True])
def test_transient_display_change_during_key_hold_only_releases_original_process(
    extended: SimpleNamespace, replaced: bool,
) -> None:
    driver = extended.driver
    original = extended.load.return_value

    def during_hold(_seconds: float) -> None:
        registration = extended.center.addObserverForName_object_queue_usingBlock_.call_args.args
        assert registration[:3] == ('display change', None, None)
        extended.load.return_value = original[:1]
        registration[3](Mock())
        extended.load.return_value = original
        extended.session.app.isTerminated.return_value = replaced

    driver.sleep.side_effect = during_hold
    with pytest.raises(Blocked, match='display_changed'), driver.watch():
        driver.send(driver.capture(), Action.MAP, None)
    expected = [(23, (0x2D, True))]
    if not replaced:
        expected.append((23, (0x2D, False)))
    assert [call.args for call in driver.post.call_args_list] == expected
    assert driver.unconfirmed_action == Action.MAP
    extended.center.removeObserver_.assert_called_once_with('registered')
    assert extended.session.center.removeObserver_.call_count == 3


@pytest.mark.parametrize('when', ['before', 'during', 'wrong_view'])
def test_display_rechecked_around_each_capture(extended: SimpleNamespace, when: str) -> None:
    driver = extended.driver

    def grab(view: Viewport) -> tuple[Viewport, np.ndarray]:
        if when == 'wrong_view':
            view = replace(view, content=Rect(1919, 60, 2860, 600))
        else:
            extended.load.return_value = extended.load.return_value[:1]
        return view, np.ones((6, 10, 3), np.uint8)

    driver.window.capture_pinned.side_effect = grab
    with pytest.raises(Blocked, match='display_changed|display_window_changed'), driver.watch():
        if when == 'before':
            extended.load.return_value = extended.load.return_value[:1]
        driver.capture()
    assert driver.window.capture_pinned.call_count == int(when != 'before')
    driver.post.assert_not_called()


@pytest.mark.parametrize('failure', ['no_screen', 'wrong_display', 'no_observer'])
def test_failed_display_binding_does_not_reach_capture(
    extended: SimpleNamespace, failure: str,
) -> None:
    driver = extended.driver
    if failure == 'no_screen':
        extended.load.return_value = extended.load.return_value[:1]
    elif failure == 'wrong_display':
        p, s = extended.load.return_value
        extended.load.return_value = p, replace(s, bounds=Edges(-1920, 0, 0, 1080))
    else:
        extended.center.addObserverForName_object_queue_usingBlock_.return_value = None
    errors = {
        'no_screen': 'no_secondary_display',
        'wrong_display': 'window_outside_display',
        'no_observer': 'display_observer_unavailable',
    }
    with pytest.raises(Blocked, match=errors[failure]), driver.watch():
        pytest.fail('不应接受不可用的副屏')
    assert extended.center.removeObserver_.call_count == int(failure != 'no_observer')
    assert extended.session.center.removeObserver_.call_count == 3
    driver.window.capture_pinned.assert_not_called()
    driver.post.assert_not_called()


def test_display_change_in_final_ax_check_cancels_native_press(extended: SimpleNamespace) -> None:
    driver = extended.driver
    perform = Mock()

    def pending(_view: Viewport, _action: Action, verify) -> None:
        extended.load.return_value = extended.load.return_value[:1]
        verify()
        perform()

    driver.access = Mock()
    driver.access.press.side_effect = pending
    with pytest.raises(Blocked, match='display_changed'), driver.watch():
        driver.send(driver.capture(), Action.START, None)
    perform.assert_not_called()
    driver.post.assert_not_called()


def test_permission_loss_during_display_check_blocks_even_mouse_move(extended: SimpleNamespace) -> None:
    driver = extended.driver
    permission = extended.session.quartz.CGPreflightPostEventAccess
    permission.return_value = True
    layout = extended.load.return_value

    def revoked() -> tuple[Display, ...]:
        permission.return_value = False
        return layout

    with driver.watch():
        frame = driver.capture()
        extended.load.side_effect = revoked
        with pytest.raises(Blocked, match='input_permission_lost'):
            driver.send(frame, Action.TELEPORT, (2420, 250))
    driver.post.assert_not_called()
    assert driver.unconfirmed_action is None


@pytest.mark.parametrize('selector', ['secondary', '42'])
def test_left_retina_monitor_through_runtime_adapter(
    session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, selector: str,
) -> None:
    # 保留装配层及实际枚举、绑定、复核与地图流程，仅替换系统调用、时钟和识别器。
    cg = session.quartz
    cg.CGGetOnlineDisplayList.return_value = 0, (9, 42), 2
    cg.CGMainDisplayID.return_value = 9
    cg.CGDisplayIsMain.side_effect = lambda n: n == 9
    cg.CGDisplayIsActive.return_value = cg.CGDisplayIsOnline.return_value = 1
    cg.CGDisplayIsAsleep.return_value = cg.CGDisplayMirrorsDisplay.return_value = 0
    cg.CGDisplayIsInMirrorSet.return_value = cg.CGDisplayIsInHWMirrorSet.return_value = 0
    cg.CGDisplayRotation.return_value = 0
    cg.CGDisplayCopyDisplayMode.side_effect = lambda n: n
    cg.CGDisplayModeGetPixelWidth.side_effect = lambda n: 3840 if n == 42 else 1920
    cg.CGDisplayModeGetPixelHeight.side_effect = lambda n: 2160 if n == 42 else 1080
    cg.CGDisplayModeGetIODisplayModeID.return_value = 3

    def rectangle(x: int, y: int, w: int, h: int) -> SimpleNamespace:
        return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))

    cg.CGDisplayBounds.side_effect = lambda n: rectangle(-1920 if n == 42 else 0, 0, 1920, 1080)
    cg.CGWindowListCopyWindowInfo.return_value = [{
        'kCGWindowNumber': 91, 'kCGWindowLayer': 0, 'kCGWindowOwnerPID': 23, 'kCGWindowIsOnscreen': True,
        'kCGWindowBounds': {'X': -1920, 'Y': 60, 'Width': 960, 'Height': 540},
    }]
    native.ax.AXUIElementGetPid.return_value = 0, 23
    native.ax.AXUIElementCopyAttributeValue.return_value = 0, object()
    native.ax.AXValueGetValue.return_value = True, rectangle(-1920, 60, 960, 540)
    area = Rect(-1920, 60, -960, 600)
    view = Viewport(23, area, area, 1920, 1080, 91, False)
    win = session.driver.window
    win.layout.return_value = view
    win.capture_pinned.side_effect = [(view, np.full((40, 60, 3), 45 * n, np.uint8)) for n in range(4)]
    monkeypatch.setattr(native, 'CloudWindow', lambda *_: win)
    monkeypatch.setattr(native, '_frame', lambda _: area)
    monkeypatch.setattr(native, 'time', SimpleNamespace(monotonic=lambda: 23.0, sleep=Mock()))
    vision = Mock()
    world = Observation('world', can_open_map=True)
    vision.read.side_effect = [world, world, Observation('map', point=(-1862, 85), regions=4), world]
    monkeypatch.setattr(native.BackgroundVision, 'local', lambda: vision)
    result = native.run_background(Task.MAP, lambda: False, display=selector)
    assert result['status'] == 'completed' and result['screen'] == 'world'
    assert result['display_id'] == 42 and result['input_pairs'] == 2
    assert [c.args for c in cg.CGEventPostToPid.call_args_list] == [
        (23, (0x2D, True)), (23, (0x2D, False)), (23, (5, (-1862, 85))),
        (23, (1, (-1862, 85))), (23, (2, (-1862, 85))),
    ]
    cg.CGEventPost.assert_not_called()
    cg.CGWarpMouseCursorPosition.assert_not_called()
    native.ax.AXUIElementSetAttributeValue.assert_not_called()
    session.kit.NSNotificationCenter.defaultCenter.return_value.removeObserver_.assert_called_once()


def test_bad_screen_query_never_opens_game_or_ocr(session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    session.quartz.CGGetOnlineDisplayList.side_effect = RuntimeError('private display details')
    unused = Mock(side_effect=AssertionError('cannot access game'))
    monkeypatch.setattr(native, '_application', unused)
    monkeypatch.setattr(native.BackgroundVision, 'local', unused)
    result = native.run_background(Task.SIGNIN, lambda: False, display='secondary', reconnect=True)
    assert result['status'] == 'blocked' and result['reason'] == 'display_query_failed'
    assert 'private display details' not in str(result)
    assert result['input_pairs'] == 0 and not result['start_attempted'] and not result['reconnected']
    unused.assert_not_called()
    session.quartz.CGEventPostToPid.assert_not_called()
    session.kit.NSNotificationCenter.defaultCenter.return_value.removeObserver_.assert_called_once()


def test_replay_has_no_native_window_or_input_path(session: SimpleNamespace) -> None:
    driver = session.driver
    driver.task = Task.RANDOM_PLAY
    with pytest.raises(Blocked, match='replay_only'), driver.watch():
        pytest.fail('回放不应获取窗口')
    with pytest.raises(Blocked, match='replay_only'):
        driver.send(Mock(), Action.MAP, None)
    driver.task = Task.SIGNIN
    for action in (Action.VIDEO_STORE, Action.TALK_TO_CLERK, Action.VIEW_BUSINESS, Action.LEAVE_STORE):
        with pytest.raises(Blocked, match='replay_only'):
            driver.send(Mock(), action, None if action == Action.TALK_TO_CLERK else (480, 380))
    driver.window.layout.assert_not_called()
    driver.window.capture_pinned.assert_not_called()
    driver.post.assert_not_called()
    session.quartz.CGPreflightPostEventAccess.assert_not_called()
    session.center.addObserverForName_object_queue_usingBlock_.assert_not_called()


@pytest.mark.parametrize('task', [Task.DAILY, Task.MAP, Task.STATUS, Task.SIGNIN])
def test_clipped_menu_requires_room_for_a_panel_and_never_targets_an_invisible_point(
    session: SimpleNamespace, task: Task,
) -> None:
    driver = session.driver
    driver.task = task
    frame = Rect(30, 60, 990, 600)
    view = Viewport(23, frame, Rect(30, 100, 990, 600), 1920, 1080, 91, False, 20)
    driver.window.layout.side_effect = lambda *, allow_clipped: view if allow_clipped else None
    driver.window.capture_pinned.return_value = view, np.ones((90, 160, 3), np.uint8)
    if task in (Task.DAILY, Task.MAP):
        with pytest.raises(Blocked, match='window_not_visible'), driver.watch():
            pytest.fail('完整内容区只有 520 点高，放不下 960×540 的菜单')
    else:
        with driver.watch():
            shot = driver.capture()
            if task == Task.SIGNIN:
                with pytest.raises(Blocked, match='invalid_point'):
                    driver.send(shot, Action.TELEPORT, (420, 600))
    driver.post.assert_not_called()


@pytest.mark.parametrize('task', [Task.MAP, Task.DAILY])
def test_clipped_menu_binds_original_window_and_rejects_shifted_panel(
    session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, task: Task,
) -> None:
    driver = session.driver
    driver.task = task
    outer = Rect(-1948, 70, -289, 1143)
    view = Viewport(23, outer, Rect(-1948, 134, -289, 1143), 1920, 1080, 91, False, 32)
    panel = replace(view, content=Rect(-1948, 188, -289, 1121), clipped_bottom=0)
    moved = replace(panel, content=Rect(-1948, 189, -289, 1122))
    monkeypatch.setattr(native, '_frame', lambda _: outer)
    driver.window.layout.side_effect = lambda *, allow_clipped: view if allow_clipped else None
    pixels = np.ones((90, 160, 3), np.uint8)
    driver.window.capture_pinned.side_effect = [(view, pixels), (panel, pixels), (moved, pixels)]
    with driver.watch():
        assert driver.capture().view == view
        shot = driver.capture()
        assert shot.view == panel
        with pytest.raises(Blocked, match='invalid_point'):
            driver.send(shot, Action.BACK if task == Task.MAP else Action.DAILY, (-1600, 1121))
        with pytest.raises(Blocked, match='target_changed'):
            driver.capture()
    driver.post.assert_not_called()


def test_clipped_map_runtime_uses_window_depth_after_letterboxing(
    session: SimpleNamespace, test_context: TestContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 地图帧本身没有缺失量。用真实识别器和命令装配确认输入仍以最初的 AX 外框校准。
    outer = Rect(-1948, 70, -289, 1143)
    view = Viewport(23, outer, Rect(-1948, 134, -289, 1143), 1920, 1080, 91, False, 32)
    panel = replace(view, content=Rect(-1948, 188, -289, 1121), clipped_bottom=0)
    world = test_context.load_screen('大世界', '普通')
    moving = world.copy()
    moving[385:475, 542:634] ^= 64
    win = session.driver.window
    win.layout.side_effect = lambda *, allow_clipped: view if allow_clipped else None
    win.capture_pinned.side_effect = [
        (view, world), (view, moving), (panel, test_context.load_screen('地图', '区域选择')), (view, world),
    ]
    monkeypatch.setattr(native, 'CloudWindow', lambda *_: win)
    monkeypatch.setattr(native, '_frame', lambda _: outer)
    monkeypatch.setattr(native, 'time', SimpleNamespace(monotonic=lambda: 12.0, sleep=Mock()))
    # 本地命令会清理自己加载的模型，测试会话共享的 OCR 不能交给它销毁。
    reader = native.BackgroundVision(test_context.ocr)
    monkeypatch.setattr(native.BackgroundVision, 'local', lambda: SimpleNamespace(read=reader.read, ocr=Mock()))
    result = native.run_background(Task.MAP, lambda: False)
    assert result['status'] == 'completed' and result['screen'] == 'world' and result['visible_regions'] >= 3
    assert [call.args for call in session.quartz.CGEventPostToPid.call_args_list] == [
        (23, (0x2D, True)), (23, (0x2D, False)), (23, (5, (-1848, 216))),
        (23, (1, (-1848, 216))), (23, (2, (-1848, 216))),
    ]


@pytest.mark.parametrize('after_down', [False, True])
def test_teleport_interruption_reports_only_an_attempted_press(
    session: SimpleNamespace, after_down: bool,
) -> None:
    driver = session.driver
    driver.task = Task.SIGNIN

    def lose_focus(_seconds: float) -> None:
        if driver.post.call_count == (2 if after_down else 1):
            session.root['AXFrontmost'] = True

    driver.sleep.side_effect = lose_focus
    with pytest.raises(Blocked, match='game_not_in_background'), driver.watch():
        driver.send(driver.capture(), Action.TELEPORT, (270, 184))
    assert driver.unconfirmed_action == (Action.TELEPORT if after_down else None)
    assert [c.args[1][0] for c in driver.post.call_args_list] == ([5, 1, 2] if after_down else [5])
    session.quartz.CGEventPost.assert_not_called()
    session.quartz.CGWarpMouseCursorPosition.assert_not_called()


def test_baker_key_needs_signin_and_releases_on_cancel(session: SimpleNamespace) -> None:
    driver = session.driver
    with pytest.raises(Blocked, match='cancelled'), driver.watch():
        with pytest.raises(Blocked, match='signin_disabled'):
            driver.send(driver.capture(), Action.INTERACT, None)
        driver.post.assert_not_called()
        driver.task = Task.SIGNIN
        driver.sleep.side_effect = lambda _: driver._cancel(2, None)
        driver.send(driver.capture(), Action.INTERACT, None)
    assert [c.args for c in driver.post.call_args_list] == [(23, (0x03, True)), (23, (0x03, False))]
    assert driver.unconfirmed_action == Action.INTERACT


@pytest.mark.parametrize('change', ['age', 'focus', 'replacement', 'modal', 'second_run', 'permission', 'stop'])
def test_interruption_before_down_only_allows_the_preceding_move(
    session: SimpleNamespace, change: str,
) -> None:
    driver = session.driver

    def interrupt(_seconds: float) -> None:
        if change == 'age':
            driver.clock.return_value += 4
        elif change == 'focus':
            session.root['AXFrontmost'] = True
        elif change == 'replacement':
            driver.window.layout.return_value = None
        elif change == 'modal':
            session.main['AXSheets'] = [object()]
        elif change == 'second_run':
            driver.busy.return_value = True
        elif change == 'permission':
            session.quartz.CGPreflightPostEventAccess.return_value = False
        else:
            driver._cancel(2, None)

    driver.sleep.side_effect = interrupt
    with pytest.raises(Blocked), driver.watch():
        driver.send(driver.capture(), Action.DAILY, (270, 184))
    driver.post.assert_called_once_with(23, (5, (270, 184)))
    assert session.center.removeObserver_.call_count == 3


def test_transient_activation_releases_original_key_without_reopening(session: SimpleNamespace) -> None:
    driver = session.driver

    def activate(_seconds: float) -> None:
        note = Mock()
        note.name.return_value = 'activate'
        session.app.bundleIdentifier.return_value = native.BUNDLE_ID
        note.userInfo.return_value = {'app': session.app}
        driver._notice(note)
        session.root['AXFrontmost'] = False

    driver.sleep.side_effect = activate
    with pytest.raises(Blocked, match='game_activated'), driver.watch():
        driver.send(driver.capture(), Action.BOOK, None)
    assert [c.args for c in driver.post.call_args_list] == [(23, (0x78, True)), (23, (0x78, False))]
    assert driver.metrics['game_activation_observed']


def test_no_release_to_reused_pid(session: SimpleNamespace) -> None:
    driver = session.driver
    driver.sleep.side_effect = lambda _: setattr(session.app.isTerminated, 'return_value', True)
    with pytest.raises(Blocked), driver.watch():
        driver.send(driver.capture(), Action.MAP, None)
    driver.post.assert_called_once_with(23, (0x2D, True))


def test_switching_between_other_apps_does_not_interrupt(session: SimpleNamespace) -> None:
    driver = session.driver
    other = Mock()
    other.bundleIdentifier.return_value = 'another.app'
    note = Mock()
    note.name.return_value = 'activate'
    note.userInfo.return_value = {'app': other}
    with driver.watch():
        driver._notice(note)
        driver.send(driver.capture(), Action.MAP, None)
    assert driver.metrics['app_activations'] == 1
    assert not driver.metrics['game_activation_observed']
    assert driver.pairs == 1


def test_signal_mid_key_releases_even_if_another_instance_appears(
    session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = session.driver

    def interrupt(_seconds: float) -> None:
        monkeypatch.setattr(native, '_application', lambda: None)
        driver._cancel(2, None)

    driver.sleep.side_effect = interrupt
    with pytest.raises(Blocked, match='cancelled'), driver.watch():
        driver.send(driver.capture(), Action.MAP, None)
    assert [call.args for call in driver.post.call_args_list] == [(23, (0x2D, True)), (23, (0x2D, False))]
    assert session.center.removeObserver_.call_count == 3


def test_separate_modal_prevents_key_delivery(session: SimpleNamespace) -> None:
    driver = session.driver
    with driver.watch():
        frame = driver.capture()
        session.root['AXWindows'].append({'AXSubrole': 'AXDialog'})
        with pytest.raises(Blocked, match='window_dialog'):
            driver.send(frame, Action.BOOK, None)
        session.root['AXWindows'].pop()
    driver.post.assert_not_called()


def test_task_deadline_also_blocks_fresh_frames(session: SimpleNamespace) -> None:
    driver = session.driver
    with pytest.raises(Blocked, match='deadline'), driver.watch():
        driver.clock.return_value = driver.deadline
        driver.send(driver.capture(), Action.BOOK, None)
    driver.post.assert_not_called()


def test_signin_deadline_includes_entry_and_stops_before_another_press(session: SimpleNamespace) -> None:
    # 普通检查的时限不足以覆盖重连加传送，但进入大世界也不能重新开始计时。
    clock = Mock(return_value=10.0)
    post = Mock()
    driver = native.BackgroundInput(session.driver.window, lambda: False, post, clock, Mock(), task=Task.SIGNIN)
    with pytest.raises(Blocked, match='deadline'), driver.watch():
        clock.return_value = 10.0 + 119.9
        fresh = driver.capture()
        clock.return_value = 10.0 + 120.0
        driver.send(fresh, Action.INTERACT, None)
    post.assert_not_called()


def test_existing_world_is_an_active_session_without_new_start(
    session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = Observation('world', can_open_map=True)
    scripted = Mock()
    scripted.read.side_effect = [world, world, Observation('map', point=(120, 190), regions=4), world]
    monkeypatch.setattr(native.BackgroundVision, 'local', lambda: scripted)
    window = session.driver.window
    window.capture_pinned.side_effect = [
        (window.layout.return_value, np.full((40, 40, 3), v, np.uint8)) for v in (30, 60, 100, 40)
    ]
    monkeypatch.setattr(native, 'CloudWindow', lambda *_: window)
    monkeypatch.setattr(native, 'time', SimpleNamespace(monotonic=lambda: 12.0, sleep=Mock()))
    result = native.run_background(Task.MAP, lambda: False, reconnect=True)
    assert result['status'] == 'completed'
    assert not result['start_attempted'] and not result['reconnected']
    assert result['session_may_be_running'] is True
    native.ax.AXUIElementPerformAction.assert_not_called()


@pytest.mark.parametrize('previous_idle', [False, True])
def test_post_access_required_before_start(session: SimpleNamespace, previous_idle: bool) -> None:
    driver = session.driver
    native_press = Mock()
    driver.access = native_press
    with driver.watch():
        if previous_idle:
            driver.send(driver.capture(), Action.DISMISS_IDLE, None)
            native_press.press.assert_called_once()
            native_press.press.reset_mock()
        session.quartz.CGPreflightPostEventAccess.return_value = False
        with pytest.raises(Blocked, match='input_permission'):
            driver.send(driver.capture(), Action.START, None)
    native_press.press.assert_not_called()


@pytest.mark.parametrize('accepted', [False, True])
def test_attempted_start_is_reported_even_if_focus_or_reply_is_lost(
    session: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, accepted: bool,
) -> None:
    scripted = Mock()
    scripted.read.return_value = Observation('lobby')
    monkeypatch.setattr(native.BackgroundVision, 'local', lambda: scripted)
    monkeypatch.setattr(native, 'CloudWindow', lambda *_: session.driver.window)
    access = Mock(attempted=set(), accepted=set())

    def start(_view, action: Action, verify) -> None:
        verify()
        access.attempted.add(action)
        if not accepted:
            raise TimeoutError('private-system-detail')
        access.accepted.add(action)
        session.root['AXFrontmost'] = True

    access.press.side_effect = start
    monkeypatch.setattr(native, 'CloudAccess', lambda *_: access)
    result = native.run_background(Task.DAILY, lambda: False, reconnect=True)
    assert result['status'] == 'blocked'
    assert result['start_attempted'] and result['session_may_be_running']
    assert result['start_acknowledged'] is accepted
    assert not result['reconnected']
    assert 'private-system-detail' not in str(result)
    access.press.assert_called_once()
