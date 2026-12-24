"""单窗回调生命周期。只用带编号的合成 RGB，绝不导入原生采集框架。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

from zzz_od.macos.native_capture import FrameRequest, NativeCapture, StaticWindow

if TYPE_CHECKING:
    from zzz_od.macos.window import Viewport


def test_demand_only_timestamp_and_static_sample() -> None:
    request = FrameRequest()
    decode = Mock(return_value=np.array([[[1, 2, 3]]], np.uint8))
    request.deliver(1.0, decode)
    assert request.arm(2.0)
    for old in (float('nan'), float('inf'), 1.9, 2.0):
        request.deliver(old, decode)
    decode.assert_not_called()
    request.deliver(2.1, decode)
    request.deliver(2.2, decode)
    assert request.wait(0) is decode.return_value
    decode.assert_called_once()
    assert request.arm(3.0)
    request.idle(2.99)
    assert request.wait(0) is None
    assert request.arm(4.0)
    request.idle(4.1)
    with pytest.raises(StaticWindow):
        request.wait(0)
    request.close()
    assert not request.arm(5.0)


def test_inflight_decode_cannot_publish_after_revocation() -> None:
    request = FrameRequest()
    started, release = Event(), Event()

    def delayed() -> np.ndarray:
        """模拟在像素锁内复制一张 sRGB 图。"""
        started.set()
        assert release.wait(2)
        return np.ones((1, 2, 3), np.uint8)

    with ThreadPoolExecutor(2) as pool:
        assert request.arm(1)
        waiter = pool.submit(request.wait, 5)
        delivery = pool.submit(request.deliver, 2, delayed)
        try:
            assert started.wait(2)
            request.close()
            assert waiter.result(1) is None
        finally:
            release.set()
        delivery.result(1)


def test_reuse_only_identical_target_and_discard_failed_start() -> None:
    sessions: list[tuple[FrameRequest, Mock]] = []
    pixels = np.ones((1, 1, 3), np.uint8)

    def build(view: Viewport, request: FrameRequest) -> Mock:
        stream = Mock()
        sessions.append((request, stream))
        stream.start.side_effect = lambda: request.deliver(2, lambda: pixels) or view != 'failed'
        return stream

    source = NativeCapture(build, lambda: 1.0, timeout=0)
    def current() -> bool:
        return True

    assert source.read('a', lambda: False) is None
    assert not sessions
    assert source.read('a', current) is pixels
    assert source.read('b', current) is pixels
    assert sessions[0][0].closed
    sessions[0][1].close.assert_called_once()
    assert source.read('failed', current) is None
    assert all(r.closed for r, _ in sessions)
    source.close()
    sessions[-1][1].close.assert_called_once()
    assert source.read('c', current) is pixels
    assert source.read('c', current) is None
    assert len(sessions) == 4 and sessions[-1][0].closed
