"""系统框架只提供常量，目标、样本及像素内存都由测试提供。"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.geometry.rectangle import Rect

if sys.platform != 'darwin':
    pytest.skip('需要 macOS 框架常量', allow_module_level=True)

from zzz_od.macos.window import BUNDLE_ID, Viewport

for framework in ('ScreenCaptureKit', 'CoreMedia', 'dispatch'):
    pytest.importorskip(framework, reason='当前环境仅支持单窗口 PNG，缺少原生流框架常量')

stream = import_module('zzz_od.macos.screen_stream')


def test_window_owner_clash_and_wrong_geometry(viewport: Viewport) -> None:
    target = replace(viewport, window_id=32)
    window = Mock()
    owner = window.owningApplication.return_value
    owner.processID.return_value = target.pid
    owner.bundleIdentifier.return_value = BUNDLE_ID
    window.windowLayer.return_value = 0
    window.windowID.return_value = target.window_id
    window.isOnScreen.return_value = True
    window.frame.return_value = SimpleNamespace(origin=(100, 40), size=(160, 106))
    data = Mock()
    data.windows.return_value = [window]
    assert stream._select(data, target, False) is window
    assert stream._select(data, replace(target, pid=os.getpid() + 1), True) is None
    data.windows.return_value = [window, window]
    assert stream._select(data, target, False) is None
    data.windows.return_value = [window]
    for wrong in (replace(target, pid=88), replace(target, frame=Rect(100, 40, 261, 146))):
        assert stream._select(data, wrong, False) is None
    owner.bundleIdentifier.return_value = 'test.invalid'
    assert stream._select(data, target, False) is None


@pytest.mark.parametrize('density', [1, 2])
def test_buffer_stride_color_ownership_and_bad_metadata(monkeypatch: pytest.MonkeyPatch, density: int) -> None:
    side = 2 // density
    rect = Rect(-20, 10, -20 + side, 10 + side)
    target = Viewport(5, rect, rect, 2, 2)
    info = {
        stream.sc.SCStreamFrameInfoScreenRect: {'X': -20, 'Y': 10, 'Width': side, 'Height': side},
        stream.sc.SCStreamFrameInfoContentRect: {'X': 0, 'Y': 0, 'Width': 1, 'Height': 1},
        stream.sc.SCStreamFrameInfoScaleFactor: 2,
    }
    buffer = bytearray([3, 2, 1, 255] * 2 + [0] * 8 + [6, 5, 4, 255] * 2 + [0] * 8)
    memory = Mock()
    memory.as_buffer.return_value = buffer
    quartz = Mock()
    quartz.CVPixelBufferGetPixelFormatType.return_value = quartz.kCVPixelFormatType_32BGRA
    quartz.CVPixelBufferGetWidth.return_value = quartz.CVPixelBufferGetHeight.return_value = 2
    quartz.CVPixelBufferGetBytesPerRow.return_value = 16
    quartz.CVPixelBufferLockBaseAddress.return_value = 0
    quartz.CVPixelBufferGetBaseAddress.return_value = memory
    monkeypatch.setattr(stream, 'cg', quartz)
    monkeypatch.setattr(stream, 'cm', Mock())
    rgb = stream._read_pixels(Mock(), info, target, density)
    buffer[:] = bytes(32)
    np.testing.assert_array_equal(rgb[:, 1], [[1, 2, 3], [4, 5, 6]])
    quartz.CVPixelBufferUnlockBaseAddress.assert_called_once()
    info[stream.sc.SCStreamFrameInfoContentRect]['X'] = 1
    with pytest.raises(ValueError):
        stream._read_pixels(Mock(), info, target, density)
    quartz.CVPixelBufferLockBaseAddress.assert_called_once()
