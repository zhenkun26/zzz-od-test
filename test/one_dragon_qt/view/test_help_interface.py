"""帮助中心：链接、标题跳转与普通用户可见范围。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from one_dragon_qt.view import help_interface
from one_dragon_qt.view.help_interface import HelpInterface

GUIDE = '''---
owner: x
---

# 指南

开头先提到 第二节 与 A / B。

## 第二节

[下一篇](../develop/build.md#a--b)

## 第二节
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    (tmp_path / 'game').mkdir()
    (tmp_path / 'develop').mkdir()
    (tmp_path / 'game' / 'guide.md').write_text(GUIDE, encoding='utf-8')
    (tmp_path / 'develop' / 'build.md').write_text('# 构建\n\nA / B 出现在正文\n\n## A / B\n', encoding='utf-8')
    (tmp_path / 'develop' / 'broken.md').write_bytes(b'\xff\xfe\x00')
    opened: list[str] = []
    monkeypatch.setattr(
        help_interface, 'QDesktopServices', SimpleNamespace(openUrl=lambda url: opened.append(url.toString())),
    )
    ctx = SimpleNamespace(env_config=SimpleNamespace(developer_mode=False))
    page = HelpInterface(ctx, docs_root=tmp_path, public_docs=('game/',))
    notices: list[str] = []
    monkeypatch.setattr(page, 'show_info_bar', lambda _title, content, **_kwargs: notices.append(content))
    page.resize(800, 600)
    page.show()
    page.on_interface_shown()
    yield SimpleNamespace(page=page, ctx=ctx, opened=opened, notices=notices, app=app)
    page.close()


def _current_heading(page: HelpInterface) -> str:
    block = page._browser.textCursor().block()
    return block.text() if block.blockFormat().headingLevel() else ''


def _doc_ids(page: HelpInterface) -> list[str]:
    return [doc.doc_id for doc in page._docs]


def test_links_never_blank_the_page(env):
    page = env.page
    assert not page._browser.openLinks()

    page._browser.anchorClicked.emit(QUrl('https://example.test/a'))
    page._browser.anchorClicked.emit(QUrl('../src/run.py'))
    assert env.opened == ['https://example.test/a']
    assert env.notices == ['../src/run.py']
    assert page._current_doc.doc_id == 'game/guide'

    # 相对链接可打开未列出的开发文档，GitHub 风格锚点停在标题而不是正文同名文字
    page._browser.anchorClicked.emit(QUrl('../develop/build.md#a--b'))
    assert page._current_doc.doc_id == 'develop/build'
    assert _current_heading(page) == 'A / B'


def test_toc_targets_each_heading(env):
    page = env.page
    assert 'owner' not in page._browser.toPlainText()
    assert [heading.anchor for heading in page._headings] == ['指南', '第二节', '第二节-1']

    blocks = []
    for row in range(page._toc_list.count()):
        page._toc_list.setCurrentRow(row)
        blocks.append(page._browser.textCursor().blockNumber())
        assert _current_heading(page)
    assert len(set(blocks)) == 3


def test_developer_docs_follow_developer_mode(env):
    page = env.page
    assert _doc_ids(page) == ['game/guide']

    env.ctx.env_config.developer_mode = True
    page.on_interface_shown()
    assert set(_doc_ids(page)) == {'game/guide', 'develop/build'}

    env.ctx.env_config.developer_mode = False
    page.on_interface_shown()
    page._search_edit.setText('构建')
    assert page._doc_list.count() == 0


def test_clicking_selected_doc_returns_from_updates(env):
    page = env.page
    page._content_stack.setCurrentWidget(page._updates_page)
    item = page._doc_list.currentItem()

    QTest.mouseClick(
        page._doc_list.viewport(), Qt.MouseButton.LeftButton, pos=page._doc_list.visualItemRect(item).center(),
    )

    assert page._content_stack.currentIndex() == 0


def test_heading_is_rendered_larger_than_body(env):
    document = env.page._browser.document()
    heights = {
        heading.level: document.documentLayout().blockBoundingRect(document.findBlockByNumber(heading.block)).height()
        for heading in env.page._headings
    }
    fonts = {
        level: document.findBlockByNumber(heading.block).begin().fragment().charFormat().fontPointSize()
        for level, heading in ((heading.level, heading) for heading in env.page._headings)
    }
    assert heights[1] > heights[2]
    assert fonts[1] > fonts[2] > 0
