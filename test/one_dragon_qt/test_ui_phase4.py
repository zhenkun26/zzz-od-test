"""第四期 UI 重构单元测试（CardDecorations 状态逻辑 + Master-Detail 列表过滤，纯 Python）。"""

from __future__ import annotations

import unittest

from one_dragon_qt.common.card_state import (
    CardMeta,
    compute_badge_state,
    filter_master_items,
)


class TestCardState(unittest.TestCase):
    def test_default_value_hides_pill(self):
        meta = CardMeta(key='auto_battle', title='自动战斗', default_value=True, doc_link='doc:ui_refactor_phase1')
        state = compute_badge_state(True, meta)
        self.assertFalse(state.show_pill)
        self.assertFalse(state.can_reset)
        self.assertEqual(state.doc_link, 'doc:ui_refactor_phase1')

    def test_modified_value_shows_accent_pill_and_reset(self):
        meta = CardMeta(key='ocr_model', title='OCR 模型', default_value='ppocrv5')
        state = compute_badge_state('ppocrv6', meta)
        self.assertTrue(state.show_pill)
        self.assertEqual(state.pill_text, '已修改')
        self.assertEqual(state.pill_tone, 'accent')
        self.assertTrue(state.can_reset)
        self.assertEqual(state.reset_label, '恢复默认')

    def test_modified_with_reset_reason_disables_reset_button(self):
        meta = CardMeta(
            key='game_path',
            title='游戏路径',
            default_value='',
            reset_reason='请点击「选择」重新定位路径',
        )
        state = compute_badge_state('/Applications/ZZZ.app', meta)
        self.assertTrue(state.show_pill)
        self.assertFalse(state.can_reset)
        self.assertEqual(state.tooltip, '请点击「选择」重新定位路径')

    def test_account_override_takes_precedence(self):
        meta = CardMeta(
            key='charge_plan',
            title='体力计划',
            default_value='default',
            is_account_override=True,
            shared_text='默认方案',
        )
        state = compute_badge_state('default', meta)
        self.assertTrue(state.show_pill)
        self.assertEqual(state.pill_text, '本账号独有')
        self.assertEqual(state.pill_tone, 'info')
        self.assertTrue(state.can_reset)
        self.assertEqual(state.reset_label, '恢复共享')
        self.assertIn('默认方案', state.tooltip)

    def test_has_default_false_never_marks_modified(self):
        meta = CardMeta(key='custom_note', title='备注', has_default=False, default_value=None)
        state = compute_badge_state('任意内容', meta)
        self.assertFalse(state.show_pill)


class TestFilterMasterItems(unittest.TestCase):
    ITEMS = [
        ('one_dragon_run', '一条龙运行'),
        ('charge_plan', '体力计划'),
        ('predefined_team', '预备编队'),
        ('mouse_sensitivity', '镜头灵敏度'),
        ('mcp_service', 'MCP 服务'),
    ]

    def test_empty_query_returns_all_in_order(self):
        self.assertEqual(
            filter_master_items(self.ITEMS, '   '),
            [k for k, _ in self.ITEMS],
        )

    def test_chinese_substring_filter(self):
        self.assertEqual(filter_master_items(self.ITEMS, '体力'), ['charge_plan'])

    def test_case_insensitive_route_key_filter(self):
        self.assertEqual(filter_master_items(self.ITEMS, 'MCP'), ['mcp_service'])

    def test_no_match_returns_empty(self):
        self.assertEqual(filter_master_items(self.ITEMS, '不存在的模块'), [])


if __name__ == '__main__':
    unittest.main()
