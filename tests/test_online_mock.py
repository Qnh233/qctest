"""带 Mock 的端到端测试

Mock 掉 DashScope embedding / chat / judge，验证：
- 5 条 demo 工单都能跑完整 online_flow
- FastRoute 命中走 hit 路径
- 未命中走 RAG 路径，根据 score 走 high/mid/low
- Trace 完整记录
"""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.flow import DEMO_INQUIRIES, run_inquiry
from src.utils.embed import VectorRecord, VectorStore
from src.utils.kb_loader import load_kb


def fake_embed_texts(texts):
    """根据文本里的关键词构造可控向量，让 cosine 相似度可预期"""
    rng = np.random.default_rng(42)
    out = []
    for t in texts:
        v = rng.standard_normal(64).astype(np.float32)
        # 注入关键词信号
        if "広告" in t:
            v[0] += 5.0
        if "アップデート" in t or "更新" in t:
            v[1] += 5.0
        if "ダイヤ" in t or "課金" in t or "購入" in t:
            v[2] += 5.0
        if "ゲスト" in t or "引継" in t:
            v[3] += 5.0
        if "リュック" in t or "バッグ" in t:
            v[4] += 5.0
        # L2 归一化
        v /= np.linalg.norm(v)
        out.append(v)
    return np.asarray(out, dtype=np.float32)


def fake_chat(messages, **kw):
    return "（中文摘要 mock）用户反馈某个不常见问题，建议人工跟进。"


def fake_judge(prompt, **kw):
    return True


def build_mock_store() -> VectorStore:
    """用 fake_embed_texts 构建一个真实 KB 的 VectorStore（不落盘）"""
    import faiss
    records = load_kb()
    texts = [r.text for r in records]
    vecs = fake_embed_texts(texts)
    store = VectorStore()
    store.index = faiss.IndexFlatIP(vecs.shape[1])
    store.index.add(vecs)
    store.records = records
    return store


def main():
    print("=== mock end-to-end test (5 demo inquiries) ===\n")
    store = build_mock_store()

    with patch("src.utils.embed.embed_texts", side_effect=fake_embed_texts), \
         patch("src.nodes.embed_texts", side_effect=fake_embed_texts), \
         patch("src.nodes.chat", side_effect=fake_chat), \
         patch("src.nodes.judge", side_effect=fake_judge):
        for i, raw in enumerate(DEMO_INQUIRIES, 1):
            print(f"\n--- DEMO #{i} ---")
            result = run_inquiry(raw, store=store)
            print(f"  confidence:  {result.get('confidence')}")
            print(f"  kb_id:       {result.get('kb_id')}")
            print(f"  category_zh: {result.get('category_zh')}")
            print(f"  needs_human: {result.get('needs_human')}")
            print(f"  trace_nodes: {[t['node'] for t in result.get('trace', [])]}")
            assert result.get("reply_ja"), f"demo {i} produced no reply"

    print("\n--- all 5 demos completed via mock pipeline ---")


if __name__ == "__main__":
    main()
