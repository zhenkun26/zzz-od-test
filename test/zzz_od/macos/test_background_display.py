"""不接入显示服务，用合成的 Quartz 和 AX 数据验证副屏归属。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.geometry.rectangle import Rect
from zzz_od.macos.background import Blocked
from zzz_od.macos.background_display import (
    Display,
    DisplayBinding,
    Edges,
    read_displays,
    read_window_edges,
    select_display,
    valid_selector,
)


def _rect(x: float, y: float, width: float, height: float) -> SimpleNamespace:
    return SimpleNamespace(
        origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=width, height=height),
    )


@pytest.fixture
def quartz() -> Mock:
    cg = Mock()
    cg.CGGetOnlineDisplayList.return_value = (0, (85, 42), 2)
    cg.CGMainDisplayID.return_value = 85
    cg.CGDisplayIsMain.side_effect = lambda n: n == 85
    cg.CGDisplayBounds.side_effect = lambda n: _rect(0 if n == 85 else -1920, 0, 1920, 1080)
    cg.CGDisplayIsActive.return_value = cg.CGDisplayIsOnline.return_value = 1
    cg.CGDisplayIsAsleep.return_value = cg.CGDisplayMirrorsDisplay.return_value = 0
    cg.CGDisplayIsInMirrorSet.return_value = cg.CGDisplayIsInHWMirrorSet.return_value = 0
    cg.CGDisplayRotation.return_value = 0
    cg.CGDisplayCopyDisplayMode.side_effect = lambda n: n
    cg.CGDisplayModeGetPixelWidth.side_effect = lambda n: 3840 if n == 42 else 1920
    cg.CGDisplayModeGetPixelHeight.side_effect = lambda n: 2160 if n == 42 else 1080
    cg.CGDisplayModeGetIODisplayModeID.return_value = 3
    return cg


def test_runtime_ids_are_not_indices_and_backing_pixels_do_not_extend_bounds(quartz: Mock) -> None:
    screens = read_displays(quartz)
    selected = select_display(screens, 'secondary')
    assert selected == select_display(screens, '42')
    assert selected.pixels == (3840, 2160)
    assert selected.describe(screens)['bounds'] == {'x': -1920, 'y': 0, 'width': 1920, 'height': 1080}
    assert selected.describe(screens)['eligible']
    quartz.CGGetOnlineDisplayList.return_value = (0, (42, 85), 2)
    assert read_displays(quartz) == screens
    with pytest.raises(Blocked, match='display_not_found'):
        select_display(screens, '1')
    with pytest.raises(Blocked, match='display_is_primary'):
        select_display(screens, '85')


def test_secondary_requires_exactly_one_independent_screen(quartz: Mock) -> None:
    left, primary = read_displays(quartz)
    top = replace(left, display_id=91, bounds=Edges(0, -1080, 1920, 0))
    with pytest.raises(Blocked, match='no_secondary_display'):
        select_display((primary,), 'secondary')
    with pytest.raises(Blocked, match='ambiguous_display'):
        select_display((primary, top, left), 'secondary')
    assert select_display((primary, top, left), '91') == top
    assert select_display((primary, top, replace(left, mirrored=True)), 'secondary') == top
    overlap = replace(left, bounds=Edges(-1919, 0, 1, 1080))
    with pytest.raises(Blocked, match='display_overlap'):
        select_display((primary, overlap), '42')


@pytest.mark.parametrize(('key', 'value', 'reason'), [
    ('CGDisplayIsInMirrorSet', True, 'display_mirrored'),
    ('CGDisplayIsInHWMirrorSet', True, 'display_mirrored'),
    ('CGDisplayMirrorsDisplay', 85, 'display_mirrored'),
    ('CGDisplayIsActive', False, 'display_inactive'),
    ('CGDisplayIsAsleep', True, 'display_inactive'),
])
def test_unavailable_displays_are_not_candidates(quartz: Mock, key: str, value: int, reason: str) -> None:
    original = getattr(quartz, key).return_value
    getattr(quartz, key).side_effect = lambda n: value if n == 42 else original
    screens = read_displays(quartz)
    with pytest.raises(Blocked, match=reason):
        select_display(screens, '42')
    with pytest.raises(Blocked, match='no_secondary_display'):
        select_display(screens, 'secondary')


@pytest.mark.parametrize('fault', [
    'failed', 'empty', 'missing_main', 'duplicate', 'truncated', 'saturated', 'bad_id', 'bad_bounds',
    'fractional_origin', 'asleep_unknown', 'missing_mode', 'zero_pixels', 'offline', 'error',
])
def test_no_selection_from_partial_or_malformed_enumeration(quartz: Mock, fault: str) -> None:
    bad = {
        'failed': (1, (85, 42), 2), 'empty': (0, (), 0), 'missing_main': (0, (42,), 1),
        'duplicate': (0, (85, 42, 42), 3), 'truncated': (0, (85, 42), 3),
        'saturated': (0, tuple(range(42, 107)), 65), 'bad_id': (0, (85, 0), 2),
    }
    if fault in bad:
        quartz.CGGetOnlineDisplayList.return_value = bad[fault]
    elif fault == 'bad_bounds':
        quartz.CGDisplayBounds.side_effect = lambda _: _rect(float('nan'), 0, 1110, 720)
    elif fault == 'fractional_origin':
        quartz.CGDisplayBounds.side_effect = lambda _: _rect(-0.5, 0, 1110, 720)
    elif fault == 'asleep_unknown':
        quartz.CGDisplayIsAsleep.return_value = None
    elif fault == 'missing_mode':
        quartz.CGDisplayCopyDisplayMode.side_effect = lambda _: None
    elif fault == 'zero_pixels':
        quartz.CGDisplayModeGetPixelHeight.side_effect = lambda _: 0
    elif fault == 'offline':
        quartz.CGDisplayIsOnline.return_value = 0
    else:
        quartz.CGGetOnlineDisplayList.side_effect = RuntimeError('sensitive system detail')
    with pytest.raises(Blocked, match='^display_query_failed$'):
        read_displays(quartz)


@pytest.mark.parametrize('value', ['', '0', '01', '-1', '+42', '42 ', '４２', '4294967296', 'Secondary', 'sec'])
def test_reject_invalid_or_ambiguous_selector(value: str) -> None:
    assert not valid_selector(value)
    assert valid_selector('4294967295')


@pytest.mark.parametrize('fault', ['wrong_id', 'other_process', 'offscreen', 'extra_surface', 'layer', 'failed_ax'])
def test_original_window_and_raw_bounds_are_required(quartz: Mock, fault: str) -> None:
    ax = Mock()
    ax.AXUIElementGetPid.return_value = (0, 20)
    ax.AXUIElementCopyAttributeValue.return_value = (0, object())
    ax.AXValueGetValue.return_value = (True, _rect(-1100, 0, 1100.5, 610))
    view = SimpleNamespace(pid=20, window_id=94)
    raw = {
        'kCGWindowNumber': 94, 'kCGWindowLayer': 0, 'kCGWindowOwnerPID': 20, 'kCGWindowIsOnscreen': True,
        'kCGWindowBounds': {'X': -1100, 'Y': 0, 'Width': 1100.5, 'Height': 610},
    }
    rows = [raw]
    quartz.CGWindowListCopyWindowInfo.return_value = rows
    assert read_window_edges(quartz, ax, view, object()) == (Edges(-1100, 0, 0.5, 610),) * 2
    quartz.CGWindowListCopyWindowInfo.assert_called_once_with(quartz.kCGWindowListOptionIncludingWindow, 94)
    if fault == 'wrong_id':
        raw['kCGWindowNumber'] = 95
    elif fault == 'other_process':
        raw['kCGWindowOwnerPID'] = 22
    elif fault == 'offscreen':
        raw['kCGWindowIsOnscreen'] = False
    elif fault == 'extra_surface':
        rows.append(dict(raw))
    elif fault == 'layer':
        raw['kCGWindowLayer'] = 1
    else:
        ax.AXUIElementGetPid.return_value = (1, 20)
    with pytest.raises(Blocked, match='display_window_unconfirmed'):
        read_window_edges(quartz, ax, view, object())


@pytest.mark.parametrize(('ax_end', 'cg_end'), [(0.5, 0), (0, 0.5), (0.5, 0.5)])
def test_fractional_spill_is_not_rounded_away(quartz: Mock, ax_end: float, cg_end: float) -> None:
    edges = Edges(-1100, 0, 0, 610)
    current = Mock(return_value=(edges, edges))
    binding = DisplayBinding('secondary', lambda: read_displays(quartz), current)
    view = SimpleNamespace(frame=Rect(*edges.values()))
    binding.check(view, object())
    current.return_value = (replace(edges, right=ax_end), replace(edges, right=cg_end))
    with pytest.raises(Blocked, match='window_outside_display'):
        binding.check(view, object())


@pytest.mark.parametrize('fault', ['mode', 'density', 'rotation', 'topology', 'replacement'])
def test_geometry_alone_cannot_reauthorize_a_changed_display(quartz: Mock, fault: str) -> None:
    left, main = read_displays(quartz)
    variants: dict[str, Display] = {
        'mode': replace(left, mode_id=4), 'density': replace(left, pixels=(1920, 1080)),
        'rotation': replace(left, rotation=180), 'topology': replace(left, bounds=Edges(-1920, -10, 0, 1070)),
        'replacement': replace(left, display_id=99),
    }
    source = Mock(side_effect=[(left, main), (variants[fault], main)])
    edge = Mock()
    binding = DisplayBinding('secondary', source, edge)
    with pytest.raises(Blocked, match='display_changed'):
        binding.check(Mock(), Mock())
    edge.assert_not_called()
