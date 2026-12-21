"""单窗口采样的离线契约。无需导入设备模块，无需运行游戏或操作系统授权。"""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[4] / 'tools/macos/probe_cloud_window.py'
SPEC = importlib.util.spec_from_file_location('probe_cloud_window', SOURCE)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
TARGET = probe.Target(12, 45, True)


def window(wid: int, pid: int = 12, bundle: str = probe.BUNDLE_ID) -> Mock:
    item = Mock()
    item.owningApplication.return_value.bundleIdentifier.return_value = bundle
    item.owningApplication.return_value.processID.return_value = pid
    item.windowLayer.return_value = 0
    item.windowID.return_value = wid
    item.frame.return_value = SimpleNamespace(size=SimpleNamespace(width=800, height=450))
    item.isOnScreen.return_value = False
    return item


class ProbeTests(unittest.TestCase):
    def test_must_opt_in_and_pin_target_before_accessing_frameworks(self) -> None:
        with patch.object(probe, '_windows') as query, redirect_stderr(io.StringIO()):
            for args in (['--list-target'], ['--observe'], ['--observe', '--window-id', '45']):
                with self.assertRaises(SystemExit):
                    probe.main(args)
            query.assert_not_called()

    def test_exact_owner_and_no_geometry_fallback(self) -> None:
        target = window(45)
        self.assertIs(probe._select([window(19, 4), target], TARGET), target)
        for candidates in (
            [window(45, 12, 'other')],
            [window(45, 13)],
            [window(46)],
            [target, window(46)],
            [target, target],
        ):
            with self.assertRaises(probe.Blocked):
                probe._select(candidates, TARGET)

    def test_offscreen_does_not_imply_minimized(self) -> None:
        candidate = window(45)
        values = {'AXFrontmost': False, 'AXWindows': [1], 'AXFrame': 2, 'AXMinimized': False}
        ax = Mock()
        ax.AXUIElementCopyAttributeValue.side_effect = lambda _element, name, _out: (0, values[name])
        ax.AXValueGetValue.return_value = True, candidate.frame()
        with patch.dict(sys.modules, ApplicationServices=ax), patch.object(
            probe, '_windows', return_value=[candidate]
        ):
            with self.assertRaisesRegex(probe.Blocked, 'state_unconfirmed'):
                probe._resolve(TARGET)
            values['AXMinimized'] = True
            self.assertEqual(probe._resolve(TARGET), (candidate, (1, candidate.frame(), False)))
            values['AXFrontmost'] = True
            with self.assertRaisesRegex(probe.Blocked, 'foreground'):
                probe._resolve(TARGET)

    def test_change_during_or_between_captures_stops_immediately(self) -> None:
        item = window(45)
        for stable in (1, 2):
            resolve = Mock(side_effect=[(item, (1, item.frame(), False))] * stable + [
                (item, (2, item.frame(), False))
            ])
            capture = Mock(return_value=probe.Sample(1.0, b'content'))
            with self.assertRaisesRegex(probe.Blocked, 'window_changed'):
                probe.observe(TARGET, resolve, capture, Mock())
            capture.assert_called_once_with(item)

    def test_sample_output_does_not_leak_pixels_or_claim_activity(self) -> None:
        item = window(45)
        resolve = Mock(return_value=(item, (1, item.frame(), False)))
        frames = [probe.Sample(2, b'private'), probe.Sample(3, b'private'), probe.Sample(4, b'other')]
        result = probe.observe(TARGET, resolve, Mock(side_effect=frames), Mock())
        self.assertEqual(result['status'], 'sampled_only')
        self.assertEqual(result['space'], 'unverified')
        self.assertEqual([row['center_changed'] for row in result['samples']], [None, False, True])
        self.assertNotIn('private', json.dumps(result))
        for pts in (2.0, 1.0, float('nan')):
            with self.assertRaises(probe.Blocked):
                probe.observe(TARGET, resolve, Mock(side_effect=[frames[0], probe.Sample(pts, b'x')]), Mock())

    def test_capture_requires_single_window_filter_and_complete_frame(self) -> None:
        item = window(45)
        config = Mock()
        sc = Mock(SCFrameStatusComplete=0, SCStreamFrameInfoStatus='status')
        sc.SCStreamConfiguration.alloc.return_value.init.return_value = config
        scope = sc.SCContentFilter.alloc.return_value.initWithDesktopIndependentWindow_
        cm = Mock()
        cm.CMSampleBufferGetSampleAttachmentsArray.return_value = [{'status': 1}]
        with patch.dict(sys.modules, CoreMedia=cm, ScreenCaptureKit=sc, Quartz=Mock()), patch.object(
            probe, '_reply', return_value=object()
        ) as callback:
            with self.assertRaisesRegex(probe.Blocked, 'frame_not_complete'):
                probe._capture(item)
            scope.assert_called_once_with(item)
            config.setIncludeChildWindows_.assert_called_once_with(False)
            config.setCapturesAudio_.assert_called_once_with(False)
            config.setShowsCursor_.assert_called_once_with(False)
            cm.CMSampleBufferGetImageBuffer.assert_not_called()
            scope.return_value = None
            with self.assertRaisesRegex(probe.Blocked, 'missing_window_filter'):
                probe._capture(item)
            self.assertEqual(callback.call_count, 1)

    def test_sample_pipeline_ignores_padding_and_releases_the_buffer(self) -> None:
        item = window(45)
        active = Mock()
        sc = Mock(SCFrameStatusComplete=0, SCStreamFrameInfoStatus='status')
        scope = sc.SCContentFilter.alloc.return_value.initWithDesktopIndependentWindow_
        scope.return_value = active
        take = sc.SCScreenshotManager.captureSampleBufferWithFilter_configuration_completionHandler_
        take.side_effect = lambda selected, _config, callback: callback(object(), None)
        cm = Mock()
        cm.CMSampleBufferGetSampleAttachmentsArray.return_value = [{'status': 0}]
        cm.CMTimeGetSeconds.return_value = 3.5
        cg = Mock(kCVPixelFormatType_32BGRA=42)
        cg.CVPixelBufferGetPixelFormatType.return_value = 42
        cg.CVPixelBufferLockBaseAddress.return_value = 0
        cg.CVPixelBufferGetWidth.return_value = 320
        cg.CVPixelBufferGetHeight.return_value = 180
        stride = 1344
        cg.CVPixelBufferGetBytesPerRow.return_value = stride
        pixels = bytearray(stride * 180)
        cg.CVPixelBufferGetBaseAddress.return_value.as_buffer.return_value = memoryview(pixels)
        with patch.dict(sys.modules, CoreMedia=cm, ScreenCaptureKit=sc, Quartz=cg, Foundation=Mock()):
            start = probe._capture(item)
            self.assertIs(take.call_args.args[0], active)
            self.assertEqual(start.pts, 3.5)
            pixels[91 * stride - 1] = 1
            self.assertEqual(probe._capture(item), start)
            pixels[90 * stride + 640] = 1
            self.assertNotEqual(probe._capture(item), start)
            cg.CVPixelBufferGetWidth.return_value = 0
            with self.assertRaisesRegex(probe.Blocked, 'unexpected_frame_size'):
                probe._capture(item)
            self.assertEqual(cg.CVPixelBufferUnlockBaseAddress.call_count, 4)


if __name__ == '__main__':
    unittest.main()
