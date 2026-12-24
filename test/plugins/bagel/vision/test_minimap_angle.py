"""Cora 的拟合参考方向、背景污染与无图样本。"""

from __future__ import annotations

import json
from statistics import mean
from typing import TYPE_CHECKING

from test.plugins.bagel.samples import SHOTS, frame

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


def test_heading_readable_only_with_a_visible_sector(host: MacCloudContext) -> None:
    from bagel.vision.minimap_angle import analyze

    samples = json.loads((SHOTS / 'heading' / 'frames.json').read_text(encoding='utf-8'))
    errors: list[float] = []
    for record in samples:
        name = record['file']
        angle = analyze(frame(f'heading/{name.removesuffix(".webp")}'))[2]
        if record['reference'] is None:
            assert angle is None, name
            continue
        assert angle is not None, name
        error = abs((angle - record['reference'] + 180) % 360 - 180)
        if 'fit' in record:
            errors.append(error)
        else:
            assert error <= 10, name
    # 沿用上游拟合样本的误差预算，目测海报和图标不参与均值。
    assert mean(errors) <= 1.25 and max(errors) <= 7.8
    assert not host.controller.events
