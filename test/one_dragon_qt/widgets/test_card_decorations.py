"""设置卡徽章：Qt 能解析按钮样式。样式无效时 Qt 只打印警告并整段丢弃。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtWidgets import QApplication
from qfluentwidgets import FluentIcon, SettingCard

from one_dragon_qt.common.card_state import CardMeta
from one_dragon_qt.widgets.card_decorations import attach_card_decoration


def test_badge_styles_are_valid():
    _app = QApplication.instance() or QApplication([])
    messages: list[str] = []
    previous = qInstallMessageHandler(lambda _type, _context, text: messages.append(text))
    try:
        card = SettingCard(FluentIcon.SETTING, '标题', '说明')
        badge = attach_card_decoration(card, CardMeta('key', '标题', doc_link='doc:x', default_value=1), get_value=lambda: 2)
        card.show()
        QApplication.processEvents()
    finally:
        qInstallMessageHandler(previous)

    assert badge is not None and badge.pill.isVisible()
    assert not [text for text in messages if 'parse stylesheet' in text]
