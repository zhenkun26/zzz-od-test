"""Cora 的原始小地图、出生点和高危路线。电梯测试用合成的传感器轨迹。"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from test.harness.fixture_controller import fast_sleep
from test.plugins.bagel.samples import SHOTS, frame, minimap_image, prompt_image

from one_dragon.utils import cv2_utils

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


def test_routes_and_spawn_evidence_across_maps(host: MacCloudContext) -> None:
    from bagel.config import SUPPORTED_MAPS
    from bagel.route.catalog import Catalog, validate
    from bagel.route.route_walker import BagelRouteWalker
    from bagel.route.spawn import SPAWN_AMBIGUOUS, match_spawn
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    area = host.screen_loader.get_area('贝果-局内', '定位小地图').rect
    folder = SHOTS / 'minimap'
    samples = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
    catalogs = [Catalog.load(m) for m in SUPPORTED_MAPS]
    matched = set()
    for item in samples:
        rgb = frame('hud_spawn').copy()
        rgb[area.y1:area.y2, area.x1:area.x2] = cv2_utils.read_image(str(folder / item['file']))
        for catalog in catalogs:
            walker = BagelRouteWalker(ctx, catalog)
            pos = walker._locate(rgb, spawn=True)
            expected = next((s for s in catalog.spawns if s.spawn_id == item['spawn_id']), None)
            if expected is None:
                assert pos is None, item
                continue
            assert pos is not None and pos.layer == expected.layer, item
            assert pos.angle is not None
            assert match_spawn(catalog.spawns, catalog.map_name, (pos.x, pos.y)).spawn == expected
            if expected.initial_route:
                matched.add(expected.spawn_id)
            else:
                assert expected.spawn_id not in catalog.routes
    assert matched == set().union(*(c.routes for c in catalogs))
    janus = catalogs[0]
    first = janus.spawns[0]
    twin = replace(first, spawn_id='other')
    assert match_spawn([first, twin], janus.map_name, (first.x, first.y)).kind == SPAWN_AMBIGUOUS
    bad = replace(janus.routes[first.spawn_id], spawn_id='unrelated')
    with pytest.raises(ValueError):
        validate(bad, first, {layer.name for layer in janus.layers})
    assert not host.controller.events


def test_unmapped_spawn_never_moves(host: MacCloudContext) -> None:
    from bagel.route.catalog import Catalog
    from bagel.route.route_walker import BagelRouteWalker
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    host.controller.read = lambda: frame('hud_spawn')
    op = BagelRouteWalker(ctx, Catalog.load('雅努斯幻境'))
    with fast_sleep(op):
        result = op.execute()
    assert not result.success and '没有默认跑刀路线' in result.status
    assert not host.controller.events


def test_elevator_waits_for_two_target_layer_frames_and_stops_on_timeout(
    host: MacCloudContext,
) -> None:
    from bagel.route.catalog import Catalog
    from bagel.route.route_model import ELEVATOR
    from bagel.route.route_walker import MAX_POINT_SECONDS, BagelRouteWalker, Position
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    catalog = Catalog.load('黑水基地')
    for route in catalog.routes.values():
        walker = BagelRouteWalker(ctx, catalog)
        walker.route = route
        walker.cursor = next(i for i, point in enumerate(route.points) if point.kind == ELEVATOR)
        lift = walker.cursor
        next_point = route.points[lift+1]
        rect = host.screen_loader.get_area('贝果-局内', '定位小地图').rect
        walker._begin_point()
        walker._near_lift = True
        entrance = route.points[lift]
        walker._previous = Position(entrance.layer, entrance.x, entrance.y, 90)
        layer = next(item for item in catalog.layers if item.name == next_point.layer)
        landing = minimap_image(layer.image_path, layer.origin, next_point.x, next_point.y, 90)
        if route.spawn_id.endswith('d23'):
            first = frame('minimap/blackwater_d23_exit_wrong_layer')
            last = frame('minimap/blackwater_sewer_exit_bright_1')
        elif route.spawn_id.endswith('sewer'):
            first = frame('minimap/blackwater_sewer_exit_bright_2')
            last = frame('minimap/blackwater_sewer_exit_bright_3')
        else:
            first = last = landing
        hidden = frame('heading/none_elevator_fade')
        for img in (hidden, first, frame('heading/none_elevator'), first, last):
            rgb = frame('hud_spawn').copy()
            rgb[rect.y1:rect.y2, rect.x1:rect.x2] = img
            assert walker.cursor == lift
            walker.last_screenshot = rgb
            status = walker.navigate().status
            if walker.cursor == lift:
                assert status == '等待电梯目标层'
        assert status == '核对下一点'
        assert walker.cursor == lift + 1
        walker.cursor = lift
        walker._waiting_lift = True
        walker._started = walker.operation_usage_time - MAX_POINT_SECONDS
        assert walker.navigate().is_fail
    assert not host.controller.events


def test_empty_route_or_wrong_highlight_cannot_authorize_exit(host: MacCloudContext) -> None:
    from bagel.route.catalog import Catalog
    from bagel.route.route_walker import BagelRouteWalker
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    catalog = Catalog.load('雅努斯幻境')
    walker = BagelRouteWalker(ctx, catalog)
    walker.route = catalog.routes['janus_video_store']
    ctx.entered = True
    walker.cursor = len(walker.route.points)
    assert walker.navigate().is_fail
    walker.last_screenshot = frame('hud_interact_weapon_box')
    walker.cursor = 3
    point = walker.route.points[3]
    for stamp in (1, 2):
        walker.last_screenshot_time = stamp
        result = walker._interact(point, 9)
    assert result.is_fail
    assert not host.controller.events


@pytest.mark.skipif(sys.platform != 'darwin', reason='使用 Mac 版分区投影')
def test_tall_mac_frames_keep_minimap_at_the_top(host: MacCloudContext) -> None:
    import cv2
    import numpy as np
    from bagel.config import SUPPORTED_MAPS
    from bagel.route.catalog import Catalog
    from bagel.route.route_walker import BagelRouteWalker
    from bagel.session import ForegroundSession, SessionContext
    from bagel.vision.minimap_angle import analyze

    from one_dragon.base.geometry.rectangle import Rect
    from one_dragon.utils.cal_utils import angle_delta
    from zzz_od.macos.projection import project_frame
    from zzz_od.macos.window import Viewport

    # 顶部 UI 与底部按钮各自贴边。完整动作走相同宿主取景，未操作真实窗口。
    rect = host.screen_loader.get_area('贝果-局内', '定位小地图').rect
    samples = SHOTS / 'minimap'
    cases = json.loads((samples / 'index.json').read_text(encoding='utf-8'))
    base = frame('video_store_hud')
    for name in SUPPORTED_MAPS:
        catalog = Catalog.load(name)
        for case in cases:
            expected = next((s for s in catalog.spawns if s.spawn_id == case['spawn_id']), None)
            if not expected:
                continue
            crop = cv2_utils.read_image(str(samples / case['file']))
            angle = analyze(crop)[2]
            tall = np.concatenate((base[:540], np.repeat(base[539:540], 125, axis=0), base[540:]))
            tall[rect.y1:rect.y2, rect.x1:rect.x2] = crop
            bounds = Rect(-1659, 0, 0, 1041)
            view = Viewport(1, bounds, bounds, 1920, 1080, 71, False)
            target, rgb = project_frame(host, view, view.crop(cv2.resize(tall, (1659, 1041))))
            assert target.row_map
            host.controller.view = target
            host.controller.read = lambda pic=rgb: pic
            ctx = SessionContext(host, ForegroundSession(host))
            _, image = ctx.controller.screenshot()
            pos = BagelRouteWalker(ctx, catalog)._locate(image, spawn=True)
            assert pos and pos.layer == expected.layer and expected.distance_to(pos.x, pos.y) <= expected.radius
            assert abs(angle_delta(angle, pos.angle)) < 5


@pytest.mark.parametrize('name', ['prompt_aligned', 'prompt_pickup_over_box', 'prompt_pickup_over_safe'])
def test_card_reader_or_pickup_above_a_real_box_is_never_activated(host: MacCloudContext, name: str) -> None:
    from bagel.route.catalog import Catalog
    from bagel.route.route_walker import BagelRouteWalker
    from bagel.session import ForegroundSession, SessionContext

    ctx = SessionContext(host, ForegroundSession(host))
    ctx.entered = True
    walker = BagelRouteWalker(ctx, Catalog.load('雅努斯幻境'))
    point = walker.catalog.routes['janus_video_store'].points[3]
    host.controller.read = lambda: prompt_image(name)
    for _ in range(2):
        walker.last_screenshot_time, walker.last_screenshot = ctx.controller.screenshot()
        result = walker._interact(point, 9)
    assert result.is_fail and not host.controller.events
