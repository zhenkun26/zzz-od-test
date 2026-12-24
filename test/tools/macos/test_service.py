"""命令行服务管理的进程所有权与失败收尾，套接字和子进程均使用替身。"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from urllib.parse import parse_qs, urlsplit

import pytest

import zzz_od

pytestmark = pytest.mark.skipif(
    sys.platform != 'darwin', reason='服务进程管理使用 macOS 文件锁'
)


@pytest.fixture
def service(tmp_path):
    script = Path(zzz_od.__file__).resolve().parents[2] / 'tools/macos/service.py'
    spec = importlib.util.spec_from_file_location('mac_service', script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.STATE = tmp_path
    mod.PID_FILE = tmp_path / 'server.json'
    mod.LOG = tmp_path / 'server.log'
    return mod


def test_duplicate_start_keeps_managed_process(service):
    service.managed_process = lambda: object()
    service.ready = lambda: True
    service.subprocess = Mock()
    service.start()
    service.subprocess.Popen.assert_not_called()


def test_focus_requires_permission_and_verified_window_without_starting_tasks(
    service, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import permissions, window

    monkeypatch.setattr(sys, 'argv', ['onedragon', 'focus'])
    authorized = {'辅助功能': False}
    monkeypatch.setattr(permissions, 'read_permissions', lambda: authorized)
    restore = Mock(side_effect=[False, True])
    monkeypatch.setattr(window.CloudWindow, 'restore_foreground', restore)
    service.api = Mock()
    with pytest.raises(SystemExit, match='辅助功能'):
        service.main()
    restore.assert_not_called()
    authorized['辅助功能'] = True
    with pytest.raises(SystemExit, match='前台窗口'):
        service.main()
    service.main()
    assert restore.call_count == 2
    service.api.assert_not_called()


def test_background_is_local_and_excludes_foreground_commands(service, monkeypatch: pytest.MonkeyPatch) -> None:
    from zzz_od.macos import background_input

    run = Mock(return_value={'status': 'completed'})
    monkeypatch.setattr(background_input, 'run_background', run)
    service.api = Mock()
    monkeypatch.setattr(sys, 'argv', ['onedragon', 'background'])
    service.main()
    assert run.call_args.args[0] == 'status'
    with service._exclusive_start():
        for command in ('background', 'gui', 'start'):
            monkeypatch.setattr(sys, 'argv', ['onedragon', command])
            with pytest.raises(SystemExit, match='正在运行'):
                service.main()
    monkeypatch.setattr(sys, 'argv', ['onedragon', 'background', 'charge_plan'])
    with pytest.raises(SystemExit, match='仅支持'):
        service.main()
    run.assert_called_once()
    service.api.assert_not_called()


def test_reconnect_requires_full_flag_and_active_task(service, monkeypatch: pytest.MonkeyPatch) -> None:
    from zzz_od.macos import background_input

    execute = Mock(return_value={'status': 'completed'})
    monkeypatch.setattr(background_input, 'run_background', execute)
    for arguments in (
        ['background', 'daily', '--rec'], ['background', 'status', '--reconnect'],
        ['background', '--reconnect'], ['run', 'coffee', '--reconnect'],
    ):
        monkeypatch.setattr(sys, 'argv', ['onedragon', *arguments])
        with pytest.raises(SystemExit):
            service.main()
    execute.assert_not_called()
    for task in ('daily', 'map', 'signin'):
        for flags in ([], ['--reconnect']):
            monkeypatch.setattr(sys, 'argv', ['onedragon', 'background', task, *flags])
            service.main()
            assert execute.call_args.args[0] == task
            assert execute.call_args.kwargs['reconnect'] is bool(flags)


def test_display_inventory_uses_no_service_or_game(
    service, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from zzz_od.macos import background_display
    from zzz_od.macos.background import Blocked
    from zzz_od.macos.background_display import Display, Edges

    unused = Mock(side_effect=AssertionError('inventory must not contact the game'))
    for name in ('api', 'managed_process', '_background', '_exclusive_start', 'start'):
        monkeypatch.setattr(service, name, unused)
    primary = Display(1, Edges(0, 0, 1920, 1080), True, False, True, False, (3840, 2160), 0, 7)
    secondary = Display(23, Edges(-1600, -20, 0, 880), False, False, True, False, (1600, 900), 0, 8)
    read = Mock(side_effect=[(primary,), (primary, secondary), Blocked('display_query_failed')])
    monkeypatch.setattr(background_display, 'read_displays', read)
    monkeypatch.setattr(sys, 'argv', ['onedragon', 'displays'])
    service.main()
    assert not json.loads(capsys.readouterr().out)['displays'][0]['eligible']
    service.main()
    candidate = json.loads(capsys.readouterr().out)['displays'][1]
    assert candidate['eligible'] and candidate['id'] == 23
    assert candidate['bounds'] == {'x': -1600, 'y': -20, 'width': 1600, 'height': 900}
    with pytest.raises(SystemExit) as failure:
        service.main()
    assert failure.value.code == 2
    assert json.loads(capsys.readouterr().out) == {'status': 'blocked', 'reason': 'display_query_failed'}
    unused.assert_not_called()


def test_display_selector_never_falls_back_to_default_device(
    service, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.macos import background_input

    forbidden = Mock(side_effect=AssertionError('forbidden dispatch'))
    for name in ('_displays', '_store_replay', 'api', 'managed_process', 'start'):
        monkeypatch.setattr(service, name, forbidden)
    run = Mock(return_value={'status': 'completed'})
    monkeypatch.setattr(background_input, 'run_background', run)
    for args in (
        ['displays', 'extra'], ['displays', '--display', '42'], ['displays', '--reconnect'],
        ['focus', '--display', '42'], ['run', 'coffee', '--display', '42'],
        ['background', 'random_play', '--replay', '--display', 'secondary'],
        ['background', 'random_play', '--display', '42'], ['background', 'daily', '--display', '0'],
        ['background', 'map', '--display', '42', '--display', '43'], ['background', '--dis', '42'],
        ['background', 'status', '--display', 'primary'], ['background', '--display', '3.4'],
        ['background', 'map', '--display', '42', '--replay'],
    ):
        monkeypatch.setattr(sys, 'argv', ['onedragon', *args])
        with pytest.raises(SystemExit) as failure:
            service.main()
        assert failure.value.code == 2
    run.assert_not_called()
    for task, flags in (('status', []), ('map', ['--reconnect']), ('daily', []), ('signin', ['--reconnect'])):
        monkeypatch.setattr(sys, 'argv', ['onedragon', 'background', task, '--display', '42', *flags])
        service.main()
        assert run.call_args.args[0] == task
        assert run.call_args.kwargs == {'display': '42', 'reconnect': bool(flags)}
    monkeypatch.setattr(sys, 'argv', ['onedragon', 'background', '--display', 'secondary'])
    service.main()
    assert run.call_args.args[0] == 'status'
    assert run.call_args.kwargs == {'display': 'secondary', 'reconnect': False}
    forbidden.assert_not_called()


def test_store_replay_is_dispatched_before_any_device_or_service_check(
    service, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from zzz_od.macos import background_input, background_replay
    from zzz_od.macos.background import Task

    unavailable = Mock(side_effect=AssertionError('offline arguments reached the live entry'))
    for name in ('api', 'managed_process', '_exclusive_start', '_background', 'start'):
        monkeypatch.setattr(service, name, unavailable)
    for name in ('CloudWindow', 'BackgroundInput', '_front_pid', '_cursor'):
        monkeypatch.setattr(background_input, name, unavailable)
    args = ['onedragon', 'background', 'random_play']
    run = Mock(return_value={'status': 'replayed', 'mode': 'replay', 'input_pairs': 0})
    monkeypatch.setattr(background_replay, 'replay_random_play', run)
    for values in (
        args, [*args, '--rep'], [*args, '--reconnect'], [*args, '--replay', '--reconnect'],
        ['onedragon', 'background', 'signin', '--replay'], ['onedragon', 'run', 'random_play', '--replay'],
        ['onedragon', 'background', '--replay'],
    ):
        monkeypatch.setattr(sys, 'argv', values)
        with pytest.raises(SystemExit) as error:
            service.main()
        assert error.value.code == 2
    run.assert_not_called()
    monkeypatch.setattr(sys, 'argv', [*args, '--replay'])
    service.main()
    assert json.loads(capsys.readouterr().out)['status'] == 'replayed'
    run.return_value = {'status': 'blocked', 'mode': 'replay', 'input_pairs': 0}
    with pytest.raises(SystemExit) as error:
        service.main()
    assert error.value.code == 2 and json.loads(capsys.readouterr().out)['status'] == 'blocked'
    for reconnect in (False, True):
        result = background_input.run_background(Task.RANDOM_PLAY, unavailable, reconnect=reconnect)
        assert result['reason'] == 'replay_only' and result['input_pairs'] == 0
    unavailable.assert_not_called()


def test_stop_ignores_reused_pid(service):
    service.PID_FILE.write_text(json.dumps({'pid': 7, 'created': 123.0}))
    process = Mock()
    process.create_time.return_value = 456.0
    service.psutil = SimpleNamespace(Process=lambda _: process)
    service.stop()
    process.terminate.assert_not_called()


@pytest.mark.parametrize('finishes', [True, False], ids=['idle', 'still_running'])
def test_stop_waits_for_active_task_before_terminating(service, finishes):
    service.PID_FILE.write_text(json.dumps({'pid': 7, 'created': 123.0}))
    process = Mock()
    process.create_time.return_value = 123.0
    process.cwd.return_value = str(service.ROOT)
    process.cmdline.return_value = ['python', '-m', service.MODULE]
    service.psutil = SimpleNamespace(Process=lambda _: process)
    service.time = Mock()
    events = []

    def request(path, *, post=False, **kwargs):
        if path == '/health':
            return {'server': 'zzz_od', 'ready': True}
        if path == '/game/stop':
            assert post
            events.append('cancel')
            return {}
        assert path == '/game/status'
        state = 'idle' if finishes and 'cancel' in events else 'running'
        events.append(state)
        return {'state': state}

    service.api = request
    process.terminate.side_effect = lambda: events.append('terminate')
    process.wait.side_effect = lambda **kwargs: events.append('wait')
    if finishes:
        service.stop()
        assert events == ['running', 'cancel', 'idle', 'terminate', 'wait']
        assert not service.PID_FILE.exists()
    else:
        with pytest.raises(SystemExit, match='任务正在收尾'):
            service.stop()
        assert events.count('cancel') == 1
        process.terminate.assert_not_called()
        assert service.PID_FILE.exists()


def test_run_requires_explicit_id_and_propagates_rejection(service, monkeypatch):
    service.managed_process = lambda: object()
    service.ready = lambda: True
    service.api = Mock(return_value={'started': False})
    monkeypatch.setattr(sys, 'argv', ['onedragon', 'run'])
    with pytest.raises(SystemExit) as error:
        service.main()
    assert error.value.code == 2
    service.api.assert_not_called()

    monkeypatch.setattr(sys, 'argv', ['onedragon', 'run', 'daily_signin'])
    with pytest.raises(SystemExit) as error:
        service.main()
    assert error.value.code == 1
    service.api.assert_called_once()
    url = urlsplit(service.api.call_args.args[0])
    assert service.api.call_args.kwargs['post']
    assert url.path == '/game/run/standalone'
    assert parse_qs(url.query) == {'app_id': ['daily_signin'], 'block': ['false']}


def test_pid_write_failure_reaps_own_child(service, tmp_path):
    service.PID_FILE = tmp_path / 'missing' / 'server.json'
    service.socket = MagicMock()
    service.psutil = MagicMock()
    service.psutil.Process.return_value.create_time.return_value = 123.0
    service.subprocess = MagicMock()
    child = service.subprocess.Popen.return_value
    child.pid = 7
    child.poll.return_value = None
    with pytest.raises(OSError):
        service.start()
    child.terminate.assert_called_once()
    child.wait.assert_called_once()
