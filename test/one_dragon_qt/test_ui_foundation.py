"""UI 地基模块（第 1 期）单元测试。"""

from one_dragon_qt.common.design_tokens import (
    DARK,
    LIGHT,
    current_palette,
    platform_font_families,
)
from one_dragon_qt.common.navigation import NavigationLink, parse_link


class TestDesignTokens:
    def test_current_palette(self):
        assert current_palette(False) is LIGHT
        assert current_palette(True) is DARK

    def test_platform_font_families(self):
        assert platform_font_families('darwin')[0] == 'PingFang SC'
        assert 'Segoe UI' in platform_font_families('win32')
        assert platform_font_families('linux')[0] == 'Noto Sans CJK SC'


class TestParseLink:
    def test_basic_page_link(self):
        assert parse_link('page:home_interface') == NavigationLink(
            kind='page', page='home_interface'
        )

    def test_setting_link_with_item(self):
        assert parse_link('setting:app_setting_interface#game_path') == NavigationLink(
            kind='setting', page='app_setting_interface', item='game_path'
        )

    def test_doc_link_with_anchor(self):
        assert parse_link('doc:Tutorial#macOS') == NavigationLink(
            kind='doc', page='Tutorial', anchor='macOS'
        )

    def test_case_insensitive_scheme_and_whitespace(self):
        assert parse_link('  TASK : one_dragon_interface # charge_plan  ') == NavigationLink(
            kind='task', page='one_dragon_interface', item='charge_plan'
        )

    def test_invalid_links_return_none(self):
        assert parse_link(None) is None
        assert parse_link('') is None
        assert parse_link('no_colon') is None
        assert parse_link('unknown:target') is None
        assert parse_link('page:') is None
        assert parse_link('doc:   #anchor') is None
