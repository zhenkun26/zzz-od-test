"""第三期 UI 重构单元测试（皮肤渐变配置 + 内嵌帮助文档解析与检索，纯 Python）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from one_dragon_qt.common.skin import (
    DEFAULT_SKIN,
    SkinConfig,
    clamp_opacity,
    image_opacity_at,
    overlay_alpha_at,
)
from one_dragon_qt.logic.help_docs import (
    discover_docs,
    extract_doc_title,
    parse_markdown_sections,
    search_docs,
    slugify_anchor,
)


class TestSkinConfig(unittest.TestCase):
    def test_clamp_opacity_bounds(self):
        self.assertEqual(clamp_opacity(-0.5), 0.0)
        self.assertEqual(clamp_opacity(0.4), 0.4)
        self.assertEqual(clamp_opacity(1.8), 1.0)

    def test_top_to_bottom_fade_increases_transparency(self):
        # 顶部图片更实（遮罩 alpha 更小），底部更通透（遮罩 alpha 更大）
        top_img_opacity = image_opacity_at(0.0, DEFAULT_SKIN)
        mid_img_opacity = image_opacity_at(0.5, DEFAULT_SKIN)
        bot_img_opacity = image_opacity_at(1.0, DEFAULT_SKIN)
        self.assertGreater(top_img_opacity, mid_img_opacity)
        self.assertGreater(mid_img_opacity, bot_img_opacity)

        top_overlay = overlay_alpha_at(0.0, DEFAULT_SKIN)
        bot_overlay = overlay_alpha_at(1.0, DEFAULT_SKIN)
        self.assertLess(top_overlay, bot_overlay)
        self.assertEqual(top_overlay, round((1.0 - DEFAULT_SKIN.top_opacity) * 255))
        self.assertEqual(bot_overlay, round((1.0 - DEFAULT_SKIN.bottom_opacity) * 255))

    def test_custom_skin_normalization(self):
        skin = SkinConfig(name='测试皮肤', top_opacity=1.5, bottom_opacity=-0.2).normalized()
        self.assertEqual(skin.top_opacity, 1.0)
        self.assertEqual(skin.bottom_opacity, 0.0)
        self.assertEqual(overlay_alpha_at(0.0, skin), 0)
        self.assertEqual(overlay_alpha_at(1.0, skin), 255)


class TestHelpDocs(unittest.TestCase):
    def test_slugify_and_title(self):
        self.assertEqual(slugify_anchor('开始使用 1.0!'), '开始使用-10')
        md = '```md\n# 代码块里的伪标题\n```\n\n# 真实标题\n内容'
        self.assertEqual(extract_doc_title(md, 'fallback'), '真实标题')

    def test_parse_markdown_sections_skips_fences(self):
        md = (
            '# 总览\n介绍文字\n'
            '```python\n'
            '## 不是小节\n'
            '```\n'
            '## 安装步骤\n执行安装\n'
            '## 安装步骤\n重复标题测试\n'
        )
        sections = parse_markdown_sections(md)
        self.assertEqual([s.title for s in sections], ['总览', '安装步骤', '安装步骤'])
        self.assertEqual(sections[1].anchor, '安装步骤')
        self.assertEqual(sections[2].anchor, '安装步骤-1')
        self.assertIn('## 不是小节', sections[0].body)

    def test_discover_and_search_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'intro.md').write_text('# 快速入门\n\n## 下载模型\n推荐使用 ppocrv6 模型。\n', encoding='utf-8')
            sub = root / 'develop'
            sub.mkdir()
            (sub / 'build.md').write_text('# macOS 构建指南\n\n使用 conda 环境运行。\n', encoding='utf-8')

            docs = discover_docs(root)
            self.assertEqual(len(docs), 2)
            self.assertEqual(docs[0].doc_id, 'intro')
            self.assertEqual(docs[0].group, '通用')
            self.assertEqual(docs[1].doc_id, 'develop/build')
            self.assertEqual(docs[1].group, '开发文档')

            hits = search_docs(docs, 'ppocrv6')
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].doc.doc_id, 'intro')
            self.assertIsNotNone(hits[0].section)
            self.assertEqual(hits[0].section.title, '下载模型')
            self.assertIn('ppocrv6', hits[0].snippet)

            title_hits = search_docs(docs, '快速入门')
            self.assertEqual(len(title_hits), 1)
            self.assertEqual(title_hits[0].score, 0)

    def test_discover_repo_docs_non_empty(self):
        repo_docs = Path(__file__).resolve().parents[3] / 'docs'
        docs = discover_docs(repo_docs)
        self.assertGreater(len(docs), 0)
        doc_ids = {d.doc_id for d in docs}
        self.assertIn('ui_refactor_phase1', doc_ids)


if __name__ == '__main__':
    unittest.main()
