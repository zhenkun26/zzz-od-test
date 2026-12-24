"""宿主菜单和真实设置卡接入，Qt 仅使用离屏平台。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from zzz_od.macos.context import MacCloudContext


@pytest.mark.skipif(os.environ.get('QT_QPA_PLATFORM') != 'offscreen', reason='只在离屏平台构造设置卡')
def test_settings_are_discovered_and_account_scoped(host: MacCloudContext, tmp_path: Path) -> None:
    from bagel.app_setting import BagelAppSetting
    from bagel.config import BagelConfig
    from PySide6.QtWidgets import QApplication

    from one_dragon_qt.services.app_setting.app_setting_manager import AppSettingManager

    gui = QApplication.instance() or QApplication([])
    assert gui.platformName() == 'offscreen'
    manager = AppSettingManager(host)
    manager.discover()
    assert 'bagel' in manager.settable_app_ids
    card = BagelAppSetting.get_setting_cls()(host, 'one_dragon')
    card.init_config()
    active = host.run_context.get_config('bagel', 99, 'one_dragon')
    assert tmp_path in Path(active.file_path).parents
    assert active.zero_map == '雅努斯幻境'
    assert card.map_card.combo_box.count() == 2
    card.map_card.combo_box.setCurrentIndex(1)
    assert active.zero_map == '黑水基地'
    assert BagelConfig(99, 'one_dragon').zero_map == '黑水基地'
    assert host.run_context.get_application('bagel', 99, 'one_dragon').config.zero_map == '黑水基地'
    assert BagelConfig(98, 'one_dragon').zero_map == '雅努斯幻境'
    assert host.run_context.get_config('bagel', 99, 'secondary').zero_map == '雅努斯幻境'
    # 设置卡分两次投递延迟任务：先读取配置，再写入控件。关闭前执行完，否则会在后续测试中访问已销毁的控件
    for _ in range(2):
        gui.processEvents()
    card.close()
