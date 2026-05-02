"""KB markdown 加载器

- 扫描 kb/ 目录下所有 .md 文件
- 用 python-frontmatter 解析 YAML frontmatter
- 拼出可用于 embedding 的"检索文本"：category + trigger_keywords + sample question

为什么用拼接的检索文本而不是直接用模板正文？
因为模板正文是"客服回复话术"，对用户提问的语义匹配度反而差。
我们要做的是"用户问什么"→"哪个模板适用"的匹配，所以应该用
"该模板对应的用户提问特征"作为 embedding 输入。
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

import frontmatter

from src.utils.embed import VectorRecord

KB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "kb",
)


def _extract_sample_question(content: str) -> str:
    """从 KB md 的 # サンプル質問 段落里提取用户问题示例"""
    m = re.search(
        r"#\s*サンプル質問\s*\n+(.+?)(?=\n#|\Z)", content, re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def _extract_reply_template(content: str) -> str:
    """提取 # 日文回复模板 段落"""
    m = re.search(
        r"#\s*日文回复模板\s*\n+(.+?)(?=\n#|\Z)", content, re.DOTALL,
    )
    return m.group(1).strip() if m else content.strip()


def load_kb(kb_dir: str = KB_DIR) -> List[VectorRecord]:
    """加载 kb/*.md，返回 VectorRecord 列表（含检索文本与完整元数据）"""
    records: List[VectorRecord] = []
    if not os.path.isdir(kb_dir):
        raise FileNotFoundError(kb_dir)

    for fn in sorted(os.listdir(kb_dir)):
        if not fn.endswith(".md"):
            continue
        path = os.path.join(kb_dir, fn)
        with open(path, "r", encoding="utf-8") as f:
            post = frontmatter.load(f)
        meta = dict(post.metadata)
        body = post.content or ""

        sample_q = _extract_sample_question(body)
        reply_template = _extract_reply_template(body)
        keywords = meta.get("trigger_keywords") or []
        category_ja = meta.get("category_ja", "")
        kb_id = meta.get("id") or fn.replace(".md", "")

        # 拼检索文本：类别 + 关键词 + 示例问题（embedding 时这些都是有效特征）
        retrieval_text_parts = [category_ja]
        if keywords:
            retrieval_text_parts.append(" ".join(keywords))
        if sample_q:
            retrieval_text_parts.append(sample_q)
        retrieval_text = "\n".join(p for p in retrieval_text_parts if p)

        records.append(
            VectorRecord(
                kb_id=kb_id,
                text=retrieval_text,
                metadata={
                    **meta,
                    "sample_question": sample_q,
                    "reply_template": reply_template,
                    "source_file": fn,
                },
            )
        )
    return records


def get_kb_by_id(kb_id: str, kb_dir: str = KB_DIR) -> Optional[VectorRecord]:
    """按 id 查找 KB（用于 FastRoute 命中后直接拿模板）"""
    for r in load_kb(kb_dir):
        if r.kb_id == kb_id:
            return r
    return None
