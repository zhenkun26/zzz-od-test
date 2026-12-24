"""可重复使用的 RGB 帧及场景合成。只读取归档，不导入 pytest 的 conftest。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from one_dragon.utils import cv2_utils

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SHOTS = ROOT / 'zzz-od-test' / 'screens' / '贝果计划'


@lru_cache(maxsize=16)
def frame(name: str) -> np.ndarray:
    """读取脱敏的 sRGB 建档样本。共享原图只读，合成时须复制。"""
    path = SHOTS / f'{name}.webp'
    rgb = cv2_utils.read_image(str(path))
    assert rgb is not None, path
    return rgb


def prompt_image(name: str, *, highlight: bool = False, electronic: bool = False) -> np.ndarray:
    """将 Cora 提示裁图按原屏位合入标准 RGB 场景。可把已知容器行放进高亮栏。"""
    rgb = frame('video_store_hud').copy()
    tile = frame(f'prompts/{name}').copy()
    if highlight:
        # 两个公开样本都高亮药粉，分别把第三行的公文包、第二行的保险箱移至高亮栏。
        if name == 'prompt_pickup_over_box':
            tile[53:117, 76:264] = tile[213:277, 76:264]
        else:
            tile[93:157, 76:264] = tile[173:237, 76:264]
        if electronic:
            # 原图没有高亮的电子保险箱。以相同容器图标配合搜查面板真实的标题字样。
            tile[103:149, 140:265] = frame('search_electronic_safe')[134:180, 1300:1425]
    rgb[430:760, 1260:1650] = tile
    return rgb


@lru_cache(maxsize=6)
def layer_image(path: Path) -> np.ndarray:
    """为靠近边缘的标准 RGB 地图裁图提供透明区外的黑色填充。"""
    import numpy as np

    return np.pad(cv2_utils.read_image(str(path)), ((120, 120), (120, 120), (0, 0)))


def minimap_image(
    path: Path, origin: tuple[int, int], x: float, y: float, angle: float,
) -> np.ndarray:
    """在 Cora 分层底图上生成合成 RGB 小地图，角度给定，识别仍然由插件完成。"""
    import numpy as np

    bx, by = round(x - origin[0]) + 20, round(y - origin[1]) + 20
    image = layer_image(path)[by:by+201, bx:bx+201].copy()
    assert image.shape == (201, 201, 3)
    yy, xx = np.mgrid[-100:101, -100:101]
    delta = (np.rad2deg(np.arctan2(-yy, xx)) - angle + 180) % 360 - 180
    radius = np.hypot(xx, yy)
    image[(np.abs(delta) <= 58.5) & (radius < 35) & (radius > 20)] = [180, 145, 34]
    return image


def search_frames() -> tuple[np.ndarray, np.ndarray]:
    """返回同一容器拖拽前后的合成标准 RGB 帧，只搬运一件物品。"""
    from bagel.vision.slots import SAFE_SLOT_CENTERS, locate_result_centers

    before = frame('search_weapon_box').copy()
    first, loading, empty, *_ = locate_result_centers(before, 1)

    def transfer(image: np.ndarray, x: int, y: int, dst_x: int, dst_y: int) -> None:
        image[dst_y-48:dst_y+48, dst_x-42:dst_x+42] = image[y-48:y+48, x-42:x+42]

    transfer(before, *empty.tuple(), *loading.tuple())
    after = before.copy()
    transfer(after, *first.tuple(), *SAFE_SLOT_CENTERS[0].tuple())
    transfer(after, *empty.tuple(), *first.tuple())
    return before, after
