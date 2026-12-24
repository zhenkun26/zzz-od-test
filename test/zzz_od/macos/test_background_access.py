"""显式重连只信任目标按钮同组的当前权益，任何失败都不能尝试第二次。"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.geometry.rectangle import Rect
from zzz_od.macos.background import Action, Blocked

if sys.platform != 'darwin':
    pytest.skip('需要 macOS 辅助功能桥', allow_module_level=True)

from zzz_od.macos import background_access as access
from zzz_od.macos.window import Viewport


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    box = Rect(0, 0, 1600, 900)
    view = Viewport(10, box, box, 1600, 900, 6)
    root, window, group = object(), object(), object()
    children = []
    loader = Mock()
    free_rect, start_rect = Rect(400, 690, 620, 840), Rect(1200, 700, 1540, 810)
    loader.get_area.side_effect = lambda _, name: SimpleNamespace(
        rect=free_rect, center=start_rect.center,
    )

    def element(role: str, label: str, rect: Rect) -> SimpleNamespace:
        item = SimpleNamespace(
            AXRole=role, AXDescription=label, AXWindow=window, AXParent=group,
            AXVisible=True, AXHidden=False, AXEnabled=True, rect=rect,
        )
        children.append(item)
        return item

    button = element('AXButton', '开始游戏', start_rect)
    element('AXStaticText', '免费时长', Rect(420, 710, 510, 740))
    minutes = element('AXStaticText', '0 分钟', Rect(420, 750, 490, 800))
    element('AXStaticText', '畅玩卡', Rect(120, 420, 200, 450))
    state = element('AXStaticText', '已开通', Rect(120, 451, 207, 470))
    element('AXStaticText', '剩余生效时间', Rect(70, 480, 210, 510))
    duration = element('AXStaticText', '1 天 0 小时', Rect(70, 520, 260, 550))
    group_attrs = {'AXChildren': children, 'AXRole': 'AXGroup'}
    monkeypatch.setattr(access, '_attr', lambda item, name: (
        group_attrs.get(name) if item is group else getattr(item, name, None)
    ))
    monkeypatch.setattr(access, '_frame', lambda item: item.rect)
    monkeypatch.setattr(access, 'ax', Mock())
    access.ax.AXUIElementCopyActionNames.return_value = 0, ['AXPress']
    access.ax.AXUIElementCopyElementAtPosition.side_effect = lambda _, x, y, _out: (
        0, next((e for e in children if access._inside(e.rect, x, y)), None),
    )
    perform = Mock(return_value=0)
    guard = access.CloudAccess(root, window, loader, perform)
    return SimpleNamespace(
        guard=guard, view=view, button=button, state=state, duration=duration, minutes=minutes,
        perform=perform, children=children, element=element,
    )


@pytest.mark.parametrize('membership', [True, False])
def test_each_entitlement_can_independently_authorize_one_start(
    native: SimpleNamespace, membership: bool,
) -> None:
    if not membership:
        native.state.AXDescription = '未开通'
        native.minutes.AXDescription = '25 分钟'
    native.guard.press(native.view, Action.START, Mock())
    with pytest.raises(Blocked, match='not_repeatable'):
        native.guard.press(native.view, Action.START, Mock())
    native.perform.assert_called_once_with(native.button, 'AXPress')


@pytest.mark.parametrize('change', [
    'expired', 'missing', 'other_group', 'other_window', 'hidden', 'duplicate', 'wrong_column',
    'renewal', 'wrong_button', 'disabled', 'unclear_minutes',
])
def test_ambiguous_entitlement_never_presses(native: SimpleNamespace, change: str) -> None:
    native.minutes.AXDescription = '24 分钟'
    if change == 'expired':
        native.duration.AXDescription = '0 天 0 小时'
    elif change == 'missing':
        native.children.remove(native.state)
    elif change == 'other_group':
        native.state.AXParent = object()
    elif change == 'other_window':
        native.duration.AXWindow = object()
    elif change == 'hidden':
        native.state.AXHidden = True
    elif change == 'duplicate':
        native.element('AXStaticText', '已开通', Rect(120, 380, 220, 408))
    elif change == 'wrong_column':
        native.duration.rect = Rect(240, 520, 330, 550)
    elif change == 'renewal':
        native.state.AXDescription = '续费后已开通'
    elif change == 'wrong_button':
        native.button.AXDescription = '充值'
    elif change == 'disabled':
        native.button.AXEnabled = False
    else:
        native.state.AXDescription = '已过期'
        native.minutes.AXDescription = '约 50 分钟'
    with pytest.raises(Blocked):
        native.guard.press(native.view, Action.START, Mock())
    native.perform.assert_not_called()
    assert not native.guard.attempted


@pytest.mark.parametrize('error', [True, False])
def test_uncertain_press_is_never_retried(native: SimpleNamespace, error: bool) -> None:
    if error:
        native.perform.side_effect = OSError('timeout')
    else:
        native.perform.return_value = -25204
    with pytest.raises((Blocked, OSError)):
        native.guard.press(native.view, Action.START, Mock())
    assert Action.START in native.guard.attempted
    assert Action.START not in native.guard.accepted
    with pytest.raises(Blocked, match='not_repeatable'):
        native.guard.press(native.view, Action.START, Mock())
    native.perform.assert_called_once()


@pytest.mark.parametrize('case', ['member', 'free', 'hidden_minutes', 'duplicate', 'hidden_button'])
def test_clipped_free_column_uses_only_actual_visible_controls(native: SimpleNamespace, case: str) -> None:
    visible = Rect(0, 0, 1600, 820)
    view = Viewport(10, visible, visible, 1600, 900, 6, False, 80)
    if case != 'member':
        native.state.AXDescription = '已过期'
        native.minutes.AXDescription = '25分钟'
    if case == 'hidden_minutes':
        native.minutes.rect = Rect(420, 812, 490, 842)
    elif case == 'duplicate':
        native.element('AXStaticText', '28分钟', Rect(420, 802, 490, 818))
    elif case == 'hidden_button':
        # 建档命中点仍落在按钮上，实际按钮中心却已越过窗口下沿。
        native.button.rect = Rect(1200, 750, 1540, 900)
    if case in ('member', 'free'):
        native.guard.press(view, Action.START, Mock())
        native.perform.assert_called_once_with(native.button, 'AXPress')
    else:
        with pytest.raises(Blocked):
            native.guard.press(view, Action.START, Mock())
        native.perform.assert_not_called()


def test_multiple_idle_exit_buttons_cannot_be_disambiguated_by_the_first_hit(native: SimpleNamespace) -> None:
    native.button.AXDescription = '退出游戏'
    native.element('AXButton', '退出游戏', Rect(1210, 710, 1240, 738))
    with pytest.raises(Blocked, match='native_button_ambiguous'):
        native.guard.press(native.view, Action.DISMISS_IDLE, Mock())
    native.perform.assert_not_called()
