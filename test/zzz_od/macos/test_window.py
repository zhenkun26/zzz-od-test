"""云窗口可见性、实机坐标与窗口专属截图。"""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageCms

from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect

if TYPE_CHECKING:
    from test.conftest import TestContext

if sys.platform != 'darwin':
    pytest.skip('需要 macOS 云客户端适配', allow_module_level=True)

from zzz_od.macos.controller import MacButtons
from zzz_od.macos.input_gate import InputGate
from zzz_od.macos.window import CloudWindow, Viewport


@pytest.mark.parametrize('scale', [1, 2])
@pytest.mark.parametrize('tagged', [True, False])
def test_retina_title_and_coordinates(viewport, scale, tagged):
    image = np.zeros((106 * scale, 160 * scale, 3), np.uint8)
    image[: 16 * scale] = (255, 0, 0)
    image[16 * scale :] = (9, 20, 200)
    profile = (
        ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        if tagged
        else None
    )
    rgb = viewport.crop(image, profile)
    assert rgb.shape == (90, 160, 3)
    assert (rgb == [9, 20, 200]).all()
    assert viewport.point(Point(0, 0)) == (100, 56)
    assert viewport.point(Point(159, 89)) == (259, 145)
    assert viewport.point(Point(160, 89)) is None
    assert viewport.point(Point(-1, 2)) is None
    assert viewport.crop(np.zeros_like(image)) is None
    assert viewport.crop(image[:, :100]) is None


def test_no_input_after_focus_loss_or_black_frame(monkeypatch, viewport):
    win = CloudWindow(160, 90)
    layout = Mock(side_effect=[viewport, None])
    capture = Mock(return_value=None)
    monkeypatch.setattr(win, 'layout', layout)
    monkeypatch.setattr(win, 'capture', capture)
    assert win.input_view() is None
    assert win.input_view() is None
    capture.assert_called_once()
    buttons = SimpleNamespace(window=win, gate=InputGate(), _drain=Mock())
    monkeypatch.setattr(win, 'input_view', lambda: None)
    with pytest.raises(RuntimeError):
        MacButtons.require_view(buttons)
    buttons._drain.assert_called_once_with(expected=0)


@pytest.fixture
def native_window(monkeypatch):
    """仅替换系统窗口树和屏幕采集，保留内容区计算与前后台校验。"""
    from zzz_od.macos import window

    group = {'AXRole': 'AXGroup', 'frame': Rect(100, 80, 1060, 680)}
    focused = {'AXChildren': [group], 'frame': Rect(100, 40, 1060, 680), 'AXMinimized': False}
    root = {'AXFrontmost': True, 'AXFocusedWindow': focused, 'AXWindows': [focused]}
    app = SimpleNamespace(processIdentifier=lambda: 11)
    monkeypatch.setattr(window, '_application', lambda: app)
    monkeypatch.setattr(window.ax, 'AXUIElementCreateApplication', lambda _: root)
    monkeypatch.setattr(window.ax, 'AXUIElementSetMessagingTimeout', lambda *_: None)
    monkeypatch.setattr(window, '_attr', dict.get)
    monkeypatch.setattr(window, '_frame', lambda element: element['frame'])
    windows = [{
        'kCGWindowOwnerPID': 11, 'kCGWindowLayer': 0, 'kCGWindowNumber': 37,
        'kCGWindowBounds': {'X': 100, 'Y': 40, 'Width': 960, 'Height': 640},
    }]
    monkeypatch.setattr(window.cg, 'CGWindowListCopyWindowInfo', lambda *_: windows)
    win = CloudWindow(160, 90)
    image = np.full((90, 160, 3), 128, np.uint8)
    monkeypatch.setattr(win, '_capture_png', Mock(side_effect=lambda view, _: (view, image)))
    return win, focused, windows


def _sample_frame(win: CloudWindow, pixels: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    """用合成 RGB 窗口图替换系统调用和文件读取，生产采集路径负责取景并输出 sRGB。"""
    from zzz_od.macos import window

    monkeypatch.setattr(window, 'subprocess', Mock())
    monkeypatch.setattr(window, 'Image', SimpleNamespace(open=lambda _: Image.fromarray(pixels)))
    win._capture_png.side_effect = CloudWindow.capture_png


def test_only_matching_quartz_window_allows_input(native_window):
    win, _, windows = native_window
    game = windows.pop()
    # 台前调度缩略图仍可能沿用游戏窗口号，其他进程或浮层也可能与游戏同尺寸。
    windows.extend([
        {**game, 'kCGWindowBounds': {'X': 0, 'Y': 0, 'Width': 240, 'Height': 160}},
        {**game, 'kCGWindowOwnerPID': 99, 'kCGWindowNumber': 38},
        {**game, 'kCGWindowLayer': 1, 'kCGWindowNumber': 39},
    ])
    assert win.input_view() is None
    assert win.capture() is None
    win._capture_png.assert_not_called()

    windows.append(game)
    view = win.input_view()
    assert view.content == Rect(100, 110, 1060, 650)
    win._capture_png.assert_called_once_with(view, 37)


@pytest.mark.parametrize(('x', 'y'), [(-1920, 0), (0, -1080), (1920, -90), (-144, 1080)])
@pytest.mark.parametrize('density', [1, 2])
def test_secondary_capture_uses_local_pixels_but_global_input(
    native_window: tuple[CloudWindow, dict, list], monkeypatch: pytest.MonkeyPatch,
    x: int, y: int, density: int,
) -> None:
    from zzz_od.macos.window import _identified

    win, main, windows = native_window
    main['frame'] = Rect(x, y, x + 960, y + 640)
    main['AXFullScreen'] = False
    main['AXChildren'][0]['frame'] = Rect(x, y + 40, x + 960, y + 640)
    windows[0]['kCGWindowBounds'] = {'X': x, 'Y': y, 'Width': 960, 'Height': 640}
    pixels = np.full((640 * density, 960 * density, 3), 255, np.uint8)
    pixels[40 * density:] = 0
    pixels[70 * density:610 * density] = (20, 82, 113)
    _sample_frame(win, pixels, monkeypatch)
    pinned = _identified(win.layout())
    assert pinned is not None
    view, image = win.capture_pinned(pinned)
    assert view.content == Rect(x, y + 70, x + 960, y + 610)
    np.testing.assert_array_equal(image[0, 0], [20, 82, 113])
    np.testing.assert_array_equal(image[-1, -1], [20, 82, 113])
    assert view.point(Point(0, 0)) == (x, y + 70)
    assert view.point(Point(80, 45)) == (x + 480, y + 340)
    assert view.point(Point(159, 89)) == (x + 954, y + 604)


def test_capture_pinned_rejects_replacement_and_does_not_prime_input(
    native_window: tuple[CloudWindow, dict, list],
) -> None:
    win, _, windows = native_window
    view = win.layout(foreground=True)
    assert win.capture_pinned(view) is not None
    win._capture_png.side_effect = None
    win._capture_png.return_value = None
    assert win.input_view() is None

    def replace_window(target: Viewport, _wid: int) -> tuple[Viewport, np.ndarray]:
        windows[0]['kCGWindowNumber'] += 1
        return target, np.ones((90, 160, 3), dtype=np.uint8)

    win._capture_png.side_effect = replace_window
    assert win.capture_pinned(view) is None
    win._capture_png.reset_mock()
    assert win.capture_pinned(view) is None
    win._capture_png.assert_not_called()


@pytest.fixture
def clipped_client(
    native_window: tuple[CloudWindow, dict, list], monkeypatch: pytest.MonkeyPatch,
) -> tuple[CloudWindow, dict, dict, dict]:
    from zzz_od.macos.window import _attr, ax

    _, window, windows = native_window
    root = ax.AXUIElementCreateApplication(11)
    monkeypatch.setattr(ax, 'AXUIElementGetPid', lambda item, _: (0, item.get('pid', 11)))
    root['AXFrontmost'] = False
    window.update(frame=Rect(25, 39, 1684, 1112), AXSubrole='AXStandardWindow', AXFullScreen=False)
    windows[0]['kCGWindowBounds'] = {'X': 25, 'Y': 39, 'Width': 1659, 'Height': 1073}
    # 回放退出全屏后的实测几何。关闭按钮提供独立的标题栏高度证据。
    group = _attr(window, 'AXChildren')[0]
    group.update(frame=Rect(25, 103, 1684, 1144), AXWindow=window, AXParent=window)
    close = {'AXSubrole': 'AXCloseButton', 'frame': Rect(33, 47, 49, 63), 'AXWindow': window}
    window['AXCloseButton'] = close
    return CloudWindow(1920, 1080), window, group, root


@pytest.mark.parametrize('scale', [1, 2])
def test_only_visible_pixels_have_input_coordinates(
    clipped_client: tuple[CloudWindow, dict, dict, dict], scale: int,
) -> None:
    win, _, _, _ = clipped_client
    view = win.layout(allow_clipped=True)
    assert view is not None and view.clipped_bottom == 32
    panel = view.centered_panel()
    assert panel is not None and panel.content == Rect(25, 157, 1684, 1090)
    assert panel.clipped_bottom == 0 and panel.centered_panel() is None
    raw = np.full((1073 * scale, 1659 * scale, 3), 255, np.uint8)
    raw[64 * scale:] = (10, 80, 160)
    assert view.frame_view(raw) == view
    image = view.crop(raw)
    assert image is not None
    np.testing.assert_array_equal(image[0, 10], [10, 80, 160])
    np.testing.assert_array_equal(image[1044, 10], [10, 80, 160])
    assert not image[1048:].any()
    assert view.point(Point(960, 1046)) == (854, 1111)
    assert view.point(Point(960, 1047)) is None
    assert view.point(Point(960, 1079)) is None

    # 地图下侧仍有可见的真实留边，归一化时不得把缺失的底部当成黑边的证据。
    raw[64 * scale:118 * scale] = 0
    assert view.frame_view(raw) == view
    raw[1051 * scale:] = 0
    mapped = view.frame_view(raw)
    assert mapped == panel
    assert mapped.point(Point(960, 1047)) == (854, 1061)
    np.testing.assert_array_equal(mapped.crop(raw)[1079, 10], [10, 80, 160])


@pytest.mark.parametrize('fault', [
    'left', 'extra_clip', 'second_group', 'parent', 'foreign_process', 'close', 'fullscreen', 'focus',
])
def test_double_title_requires_all_window_evidence(
    clipped_client: tuple[CloudWindow, dict, dict, dict], fault: str,
) -> None:
    win, window, group, root = clipped_client
    assert win.layout() is None and win.capture() is None
    if fault == 'left':
        group['frame'] = Rect(24, 103, 1683, 1144)
    elif fault == 'extra_clip':
        group['frame'] = Rect(25, 103, 1684, 1145)
    elif fault == 'second_group':
        window['AXChildren'].append(dict(group))
    elif fault == 'parent':
        group['AXParent'] = None
    elif fault == 'foreign_process':
        group['pid'] = 99
    elif fault == 'close':
        window['AXCloseButton']['frame'] = Rect(33, 79, 49, 95)
    elif fault == 'fullscreen':
        window['AXFullScreen'] = True
    else:
        root['AXFrontmost'] = True
        assert win.layout(foreground=True, allow_clipped=True) is None
    assert win.layout(allow_clipped=True) is None


def test_recovered_window_discards_old_crop(
    clipped_client: tuple[CloudWindow, dict, dict, dict], monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, _, group, _ = clipped_client
    view = win.layout(allow_clipped=True)
    assert view is not None

    def recover(pinned: Viewport, _wid: int) -> tuple[Viewport, np.ndarray]:
        group['frame'] = Rect(25, 71, 1684, 1112)
        return pinned, np.zeros((1080, 1920, 3), np.uint8)

    monkeypatch.setattr(win, '_capture_png', recover)
    assert win.capture_pinned(replace(view, window_id=37)) is None
    assert win.layout().clipped_bottom == 0


@pytest.mark.parametrize('normal_first', [True, False])
def test_mixed_groups_cannot_select_a_target_by_enumeration_order(
    clipped_client: tuple[CloudWindow, dict, dict, dict], normal_first: bool,
) -> None:
    win, window, group, _ = clipped_client
    normal = {**group, 'frame': Rect(25, 71, 1684, 1112)}
    window['AXChildren'] = [normal, group] if normal_first else [group, normal]
    assert win.layout(allow_clipped=True) is None


@pytest.mark.parametrize(('scale', 'fullscreen'), [(1, False), (2, False), (2, True)])
def test_stream_uses_whole_ax_group_for_pixels_and_pointer(
    native_window: tuple[CloudWindow, dict, list], scale: int, fullscreen: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, focused, _ = native_window
    focused['AXFullScreen'] = fullscreen
    # 标题栏下的 16:10 内容区两端都有游戏控件，居中裁图会丢掉这两条色带。
    pixels = np.zeros((640 * scale, 960 * scale, 3), np.uint8)
    pixels[40 * scale:70 * scale] = (240, 120, 30)
    pixels[610 * scale:] = (30, 120, 240)
    _sample_frame(win, pixels, monkeypatch)
    frame = win.capture()
    assert frame is not None
    np.testing.assert_array_equal(frame[0, 0], [240, 120, 30])
    np.testing.assert_array_equal(frame[-1, -1], [30, 120, 240])
    view = win.input_view()
    assert view is not None
    assert view.point(Point(0, 0)) == (100, 80)
    assert view.point(Point(159, 89)) == (1054, 673)
    focused['AXFullScreen'] = not fullscreen
    assert win.input_view() is None


def test_map_letterbox_and_world_use_their_own_pointer_mapping(
    native_window: tuple[CloudWindow, dict, list], monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, focused, _ = native_window
    focused['AXFullScreen'] = True
    clock = SimpleNamespace(monotonic=lambda: 1.0)
    monkeypatch.setattr('zzz_od.macos.window.time', clock)
    pixels = np.full((640, 960, 3), (6, 10, 11), np.uint8)
    pixels[70:610] = (130, 65, 43)
    # 云浮标可能覆盖少量留边像素，单个亮点不能决定整帧坐标。
    pixels[52:58, 20:38] = (127, 127, 127)
    _sample_frame(win, pixels, monkeypatch)
    frame = win.capture()
    assert frame is not None
    np.testing.assert_array_equal(frame[0, 0], [130, 65, 43])
    np.testing.assert_array_equal(frame[-1, -1], [130, 65, 43])
    assert win.input_view().point(Point(0, 0)) == (100, 110)
    assert win.input_view().point(Point(159, 89)) == (1054, 644)

    # 原窗口仍在，但旧坐标对应的内容区已失效。重新观察后才可操作。
    clock.monotonic = lambda: 2.0
    pixels[40:70] = (200, 100, 50)
    assert win.input_view() is None
    assert win.input_view() is None
    assert win.capture() is not None
    assert win.input_view().point(Point(0, 0)) == (100, 80)


def test_movement_during_capture_invalidates_previous_frame(monkeypatch, native_window):
    win, focused, _ = native_window
    monkeypatch.setattr('zzz_od.macos.window.time', SimpleNamespace(monotonic=lambda: 1.0))
    assert win.capture() is not None
    original = focused['frame']

    def move_window(view, wid):
        focused['frame'] = Rect(100, 41, 1060, 681)
        return win._capture_png.return_value

    win._capture_png.side_effect = move_window
    assert win.capture() is None
    # 即使窗口立即回到原位，也不能凭移动前的缓存帧继续输入。
    focused['frame'] = original
    win._capture_png.side_effect = None
    win._capture_png.return_value = None
    assert win.input_view() is None


@pytest.mark.parametrize('needs_activation', [False, True])
def test_task_activates_only_when_game_view_needs_focus(monkeypatch, viewport, needs_activation):
    from zzz_od.macos import window

    win = CloudWindow(160, 90)
    viewport = replace(viewport, window_id=37)
    layouts = [None, None, viewport] if needs_activation else [viewport, viewport]
    layout = Mock(side_effect=layouts)
    monkeypatch.setattr(win, 'layout', layout)
    cloud_app = Mock()
    cloud_app.processIdentifier.return_value = viewport.pid
    monkeypatch.setattr(window, '_applications', lambda: (cloud_app,))
    monkeypatch.setattr(win, '_layout', lambda: viewport)
    monkeypatch.setattr(window, '_window_id', lambda _: 37)
    monkeypatch.setattr(window, '_frame', lambda _: viewport.frame)
    monkeypatch.setattr(window, 'cloud_client_url', lambda: 'installed')
    monkeypatch.setattr(window.ax, 'AXUIElementCreateApplication', lambda _: 'cloud-app')
    monkeypatch.setattr(window.ax, 'AXUIElementSetMessagingTimeout', lambda *_: 0)
    attributes = {'AXMainWindow': 'cloud-window', 'AXMinimized': False}
    monkeypatch.setattr(window, '_attr', lambda _, name: attributes.get(name))
    raise_window = Mock()
    monkeypatch.setattr(window.ax, 'AXUIElementPerformAction', raise_window)
    launch = Mock()
    monkeypatch.setattr(window.subprocess, 'run', launch)
    monkeypatch.setattr(window.time, 'sleep', lambda _: None)

    assert win.active()
    assert all(c.kwargs == {'foreground': True} for c in layout.call_args_list)
    # 已运行的客户端不能交给 Launch Services 重新打开，避免还原其他窗口。
    launch.assert_not_called()
    cloud_app.unhide.assert_not_called()
    if needs_activation:
        cloud_app.activateWithOptions_.assert_called_once_with(window.AppKit.NSApplicationActivateIgnoringOtherApps)
        raise_window.assert_called_once_with('cloud-window', 'AXRaise')
    else:
        cloud_app.activateWithOptions_.assert_not_called()
        raise_window.assert_not_called()


@pytest.mark.parametrize(
    ('launcher_in_front', 'window_exists', 'expected'),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_entry_only_restores_an_existing_window_from_its_launcher(
    monkeypatch, viewport, launcher_in_front, window_exists, expected,
):
    from zzz_od.macos import window

    win = CloudWindow(160, 90)
    launcher_refs = Mock(return_value='launcher')
    monkeypatch.setattr(window.ax, 'AXUIElementCreateApplication', launcher_refs)
    probe = Mock(return_value=launcher_in_front)
    monkeypatch.setattr(window, '_attr', probe)
    monkeypatch.setattr(win, 'layout', lambda: viewport if window_exists else None)
    activate = Mock(return_value=True)
    monkeypatch.setattr(win, 'active', activate)

    assert win.recover_entry_focus() is expected
    launcher_refs.assert_called_once_with(window.os.getpid())
    probe.assert_called_once_with('launcher', 'AXFrontmost')
    assert activate.called is expected


@pytest.mark.parametrize('focused_role', ['AXMenu', 'AXMenuItem', 'AXMenuBarItem'])
def test_game_menu_cannot_receive_character_input(monkeypatch, focused_role):
    from zzz_od.macos import window

    monkeypatch.setattr(window, '_application', lambda: SimpleNamespace(processIdentifier=lambda: 37))
    monkeypatch.setattr(window.ax, 'AXUIElementCreateApplication', lambda _: 'app')
    monkeypatch.setattr(window.ax, 'AXUIElementSetMessagingTimeout', lambda *_: None)
    attrs = {('app', 'AXFrontmost'): True, ('app', 'AXFocusedUIElement'): 'menu',
             ('menu', 'AXRole'): focused_role}
    monkeypatch.setattr(window, '_attr', lambda e, name: attrs[e, name])
    assert CloudWindow(160, 90).input_view() is None


def test_missing_application_reports_installation_before_launch(monkeypatch):
    from zzz_od.macos import window

    win = CloudWindow(160, 90)
    monkeypatch.setattr(win, 'layout', Mock(return_value=None))
    monkeypatch.setattr(window, 'cloud_client_url', lambda: None)
    launch = Mock()
    monkeypatch.setattr(window.subprocess, 'run', launch)
    with pytest.raises(FileNotFoundError, match='未找到已安装的云·绝区零客户端'):
        win.open()
    launch.assert_not_called()


def test_activation_timeout_is_a_failed_start(monkeypatch, viewport):
    from zzz_od.macos import window

    win = CloudWindow(160, 90)
    monkeypatch.setattr(win, 'layout', Mock(return_value=None))
    monkeypatch.setattr(win, '_activation_target', lambda: (Mock(), 'main', viewport))
    monkeypatch.setattr(window.ax, 'AXUIElementPerformAction', Mock())
    monkeypatch.setattr(window, 'time', Mock())
    assert not win.active()


def test_lossless_window_capture_has_bounded_wait(monkeypatch):
    view = Viewport(22, Rect(0, 0, 16, 9), Rect(0, 0, 16, 9), 16, 9)
    rgb = np.arange(16 * 9 * 3, dtype=np.uint8).reshape(9, 16, 3)

    def capture(command, **kwargs):
        assert command[command.index('-l') + 1] == '37'
        assert command[command.index('-t') + 1] == 'png'
        assert 0 < kwargs['timeout'] <= 2
        Image.fromarray(rgb).save(command[-1])

    monkeypatch.setattr('zzz_od.macos.window.subprocess.run', capture)
    captured_view, frame = CloudWindow.capture_png(view, 37)
    assert captured_view == view
    np.testing.assert_array_equal(frame, rgb)


def test_native_static_is_the_only_png_fallback(native_window: tuple[CloudWindow, dict, list]) -> None:
    from zzz_od.macos.native_capture import StaticWindow

    win, _, _ = native_window
    image = np.full((640, 960, 3), (17, 80, 143), np.uint8)
    png = win._capture_png
    source = Mock()
    source.read.side_effect = [image, StaticWindow(), None, ValueError('bad frame')]
    win.configure_capture(source, png, lambda: True)
    assert win.capture()[0, 0].tolist() == [17, 80, 143]
    png.assert_not_called()
    pinned = win.layout(foreground=True)
    assert win.capture_pinned(pinned)[1][0, 0].tolist() == [128, 128, 128]
    assert win.capture() is None
    assert win.capture() is None
    png.assert_called_once()
    source.close.assert_called()
    win.configure_capture(source, png, lambda: False)
    assert win.capture() is None
    assert source.read.call_count == 4
    png.assert_called_once()


def test_unconfigured_window_cannot_launch_screenshot(
    native_window: tuple[CloudWindow, dict, list], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import window

    win, _, _ = native_window
    monkeypatch.delattr(win, '_capture_png')
    process = Mock()
    monkeypatch.setattr(window, 'subprocess', process)
    assert win.capture() is None
    assert win.capture_pinned(win.layout(foreground=True)) is None
    process.run.assert_not_called()


def test_concurrent_input_uses_published_native_frame_or_immediately_stops(
    native_window: tuple[CloudWindow, dict, list],
) -> None:
    from collections.abc import Callable
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    win, _, windows = native_window
    entered, finish = Event(), Event()

    def blocked(_view: Viewport, valid: Callable[[], bool]) -> np.ndarray | None:
        """提供与正常窗口同形的合成 RGB 图，模拟真实取图和输入交错。"""
        entered.set()
        assert finish.wait(2)
        return np.full((640, 960, 3), 126, np.uint8) if valid() else None

    source = Mock()
    source.read.side_effect = blocked
    win.configure_capture(source, win._capture_png, lambda: True)
    with ThreadPoolExecutor(2) as pool:
        shot = pool.submit(win.capture)
        assert entered.wait(1)
        check = pool.submit(win.input_view)
        finish.set()
        assert shot.result(1) is not None
        assert check.result(1) == win.layout(foreground=True)
        source.read.assert_called_once()
        entered.clear()
        finish.clear()
        shot = pool.submit(win.capture)
        try:
            assert entered.wait(1)
            windows.clear()
            assert pool.submit(win.input_view).result(1) is None
        finally:
            finish.set()
        assert shot.result(1) is None
        win._capture_png.assert_not_called()


def test_runtime_projection_and_png_rollback_keep_input_bound_to_one_view(
    test_context: TestContext, native_window: tuple[CloudWindow, dict, list], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    from zzz_od.macos import window
    from zzz_od.macos.native_capture import install_capture

    win, focused, _ = native_window
    win.width, win.height = 1920, 1080
    focused['AXFullScreen'] = False
    battle = test_context.load_screen('战斗画面', '默认')
    raw = np.full((640, 960, 3), 96, np.uint8)
    raw[40:310] = cv2.resize(battle[:540], (960, 270))
    raw[-270:] = cv2.resize(battle[540:], (960, 270))
    source = Mock()
    source.read.return_value = raw
    factory = Mock(return_value=source)
    monkeypatch.setitem(sys.modules, 'zzz_od.macos.screen_stream', SimpleNamespace(create_capture=factory))
    monkeypatch.setattr(window.cg, 'CGPreflightScreenCaptureAccess', lambda: True)
    monkeypatch.delenv('OD_MAC_CAPTURE', raising=False)
    clock = SimpleNamespace(monotonic=lambda: 1)
    monkeypatch.setattr(window, 'time', clock)
    png = Mock(side_effect=lambda view, _: (view, view.crop(raw)))
    monkeypatch.setattr(CloudWindow, 'capture_png', png)
    ctx = SimpleNamespace(
        run_context=SimpleNamespace(is_context_running=True), auto_battle_context=SimpleNamespace(auto_op=None),
        screen_loader=test_context.screen_loader, tm=test_context.tm,
    )
    install_capture(win, ctx)
    assert win.capture() is not None
    first = win.input_view()
    assert first.row_map
    world = test_context.load_screen('大世界', '普通')
    source.read.return_value = cv2.resize(world, (960, 640))
    clock.monotonic = lambda: 2
    assert win.input_view() is None
    assert win.capture() is not None and not win.input_view().row_map
    png.assert_not_called()
    monkeypatch.setenv('OD_MAC_CAPTURE', 'png')
    install_capture(win, ctx)
    assert win.capture() is not None and win.input_view() == first
    factory.assert_called_once()
    png.assert_called_once()
    source.close.assert_called()

    monkeypatch.delenv('OD_MAC_CAPTURE')
    monkeypatch.setitem(sys.modules, 'zzz_od.macos.screen_stream', None)
    install_capture(win, ctx)
    assert win.capture() is not None and win.input_view() == first
    assert png.call_count == 2


@pytest.mark.parametrize('replacement', ['window', 'projection'])
def test_waiting_action_cannot_adopt_the_new_business_frame(
    native_window: tuple[CloudWindow, dict, list], replacement: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    win, focused, windows = native_window
    focused['AXFullScreen'] = True
    image = np.full((640, 960, 3), 113, np.uint8)
    source = Mock()
    source.read.return_value = image
    win.configure_capture(source, win._capture_png, lambda: True)
    assert win.capture() is not None
    original = win.input_view()
    reading, observed, resume = Event(), Event(), Event()
    layout = win.layout

    def inspect(*, foreground: bool) -> Viewport | None:
        view = layout(foreground=foreground)
        observed.set()
        return view

    def delayed(*_args: object) -> np.ndarray:
        """等旧动作核查前台后，再交付新窗口的合成 RGB 图。"""
        reading.set()
        assert resume.wait(2)
        return image

    monkeypatch.setattr(win, 'layout', inspect)
    source.read.side_effect = delayed
    if replacement == 'window':
        windows[0]['kCGWindowNumber'] += 1
    else:
        image[:70] = image[610:] = 0
    with ThreadPoolExecutor(2) as pool:
        fresh = pool.submit(win.capture)
        try:
            assert reading.wait(1)
            action = pool.submit(win.input_view)
            assert observed.wait(1)
        finally:
            resume.set()
        assert fresh.result(1) is not None
        assert action.result(1) is None
    assert win.input_view() not in (original, None)
    assert source.read.call_count == 2


def test_lost_permission_on_idle_blocks_fallback(native_window: tuple[CloudWindow, dict, list]) -> None:
    from zzz_od.macos.native_capture import StaticWindow

    win, _, _ = native_window
    source = Mock()
    source.read.side_effect = StaticWindow()
    win.configure_capture(source, win._capture_png, Mock(side_effect=[True, False]))
    assert win.capture() is None
    win._capture_png.assert_not_called()
