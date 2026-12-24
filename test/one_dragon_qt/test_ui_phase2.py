"""UI 外壳层（第 2 期）单元测试。"""

from one_dragon_qt.widgets.search_popup import SearchEntry, filter_entries


def _sample_entries() -> list[SearchEntry]:
    return [
        SearchEntry(title='仪表盘', subtitle='页面', link='page:home_interface', keywords=('home', 'dashboard')),
        SearchEntry(title='一条龙', subtitle='页面', link='page:one_dragon_interface', keywords=('daily', 'task')),
        SearchEntry(title='体力计划', subtitle='一条龙', link='page:one_dragon_interface#charge_plan', keywords=('battery', 'stamina')),
        SearchEntry(title='游戏设置', subtitle='设置', link='page:app_setting_interface#game', keywords=('resolution', 'path')),
        SearchEntry(title='环境设置', subtitle='设置', link='page:app_setting_interface#env', keywords=('python', 'ocr')),
    ]


class TestSearchFilter:
    def test_empty_query_returns_all_up_to_limit(self):
        entries = _sample_entries()
        assert len(filter_entries(entries, '')) == len(entries)
        assert len(filter_entries(entries, '   ', limit=2)) == 2

    def test_prefix_match_ranks_before_substring(self):
        entries = [
            SearchEntry(title='我的设置', link='page:a'),
            SearchEntry(title='设置', link='page:b'),
        ]
        results = filter_entries(entries, '设置')
        assert [e.link for e in results] == ['page:b', 'page:a']

    def test_chinese_title_and_subtitle_matching(self):
        entries = _sample_entries()
        assert [e.title for e in filter_entries(entries, '体力')] == ['体力计划']
        assert {e.title for e in filter_entries(entries, '设置')} == {'游戏设置', '环境设置'}

    def test_keyword_case_insensitive_match(self):
        entries = _sample_entries()
        assert [e.title for e in filter_entries(entries, 'OCR')] == ['环境设置']
        assert [e.title for e in filter_entries(entries, 'Dashboard')] == ['仪表盘']

    def test_no_match_returns_empty(self):
        assert filter_entries(_sample_entries(), '不存在的功能') == []
