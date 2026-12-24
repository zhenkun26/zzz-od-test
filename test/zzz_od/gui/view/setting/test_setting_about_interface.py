"""问题反馈入口：使用单独配置的反馈地址，不随项目主页走。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

from PySide6.QtWidgets import QApplication

from one_dragon.envs.project_config import ProjectConfig
from one_dragon_qt.view.help_interface import HelpInterface
from zzz_od.gui.view.setting import setting_about_interface
from zzz_od.gui.view.setting.setting_about_interface import SettingAboutInterface


def test_feedback_entries_open_configured_address(monkeypatch, tmp_path):
    _app = QApplication.instance() or QApplication([])
    config = ProjectConfig()
    monkeypatch.setattr(config, 'issue_url', 'https://example.test/feedback')
    ctx = SimpleNamespace(project_config=config)
    opened: list[str] = []
    monkeypatch.setattr(
        setting_about_interface, 'QDesktopServices', SimpleNamespace(openUrl=lambda url: opened.append(url.toString())),
    )

    SettingAboutInterface(ctx)._on_open_feedback()
    opened.append(HelpInterface(ctx, docs_root=tmp_path)._feedback_btn.getUrl().toString())

    assert opened == ['https://example.test/feedback'] * 2


def test_feedback_address_defaults_to_homepage(monkeypatch):
    read = ProjectConfig.get
    monkeypatch.setattr(
        ProjectConfig, 'get', lambda self, key, default=None: None if key == 'issue_url' else read(self, key, default),
    )

    config = ProjectConfig()

    assert config.issue_url == f'{config.github_homepage}/issues'
