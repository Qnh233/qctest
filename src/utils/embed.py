"""DashScope text-embedding-v3 封装 + FAISS 向量索引

设计：
- embed_texts(texts): 批量调 DashScope embedding，返回 numpy 数组
- VectorStore: 维护 FAISS 索引 + 元数据列表，支持 build / save / load / query
- 持久化路径默认 ./chroma_db/（沿用计划里的目录名，但底层是 faiss）
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv

load_dotenv()


_EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-v3")
DEFAULT_INDEX_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "chroma_db",
)
# DashScope text-embedding-v3：单次请求 input 条数上限为 10（超限返回 InvalidParameter）
_BATCH = 10


def _ensure_api_key() -> str:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY not set. Copy .env.example to .env and fill your key."
        )
    return key


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """批量 embedding，返回 (N, D) float32 数组（已 L2 归一化，便于内积=cosine）"""
    import dashscope

    dashscope.api_key = _ensure_api_key()
    vectors: List[List[float]] = []

    for i in range(0, len(texts), _BATCH):
        batch = list(texts[i : i + _BATCH])
        resp = dashscope.TextEmbedding.call(
            model=_EMBED_MODEL,
            input=batch,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope embed error: {resp.code} {resp.message}")
        outputs = resp.output["embeddings"]
        # outputs 顺序与 input 一一对应（按 text_index 字段排序确保）
        outputs = sorted(outputs, key=lambda x: x["text_index"])
        for o in outputs:
            vectors.append(o["embedding"])

    arr = np.asarray(vectors, dtype=np.float32)
    # L2 归一化，让内积 = cosine 相似度
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    return arr


@dataclass
class VectorRecord:
    """向量库一条记录的元数据"""
    kb_id: str
    text: str  # 用于 embedding 的原文（一般是 trigger_keywords + 用户问题示例）
    metadata: dict = field(default_factory=dict)  # KB 全部 frontmatter + body


class VectorStore:
    """基于 FAISS 的向量库（内积 = cosine，已 L2 归一化）"""

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR):
        self.index_dir = index_dir
        self.index = None  # faiss.IndexFlatIP
        self.records: List[VectorRecord] = []

    # ---------- 构建 ----------
    def build(self, records: List[VectorRecord]) -> None:
        """根据 records.text 计算 embedding 并构建索引"""
        import faiss

        texts = [r.text for r in records]
        if not texts:
            raise ValueError("no records to index")
        vecs = embed_texts(texts)
        dim = vecs.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vecs)
        self.records = records

    # ---------- 持久化 ----------
    def save(self) -> None:
        import faiss
        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.index_dir, "index.faiss"))
        with open(os.path.join(self.index_dir, "records.pkl"), "wb") as f:
            pickle.dump(self.records, f)
        # 同时存一份 JSON 方便人工 inspection
        with open(os.path.join(self.index_dir, "records.json"), "w", encoding="utf-8") as f:
            json.dump(
                [
                    {"kb_id": r.kb_id, "text": r.text[:200], "metadata_keys": list(r.metadata.keys())}
                    for r in self.records
                ],
                f, ensure_ascii=False, indent=2,
            )

    def load(self) -> "VectorStore":
        import faiss
        idx_path = os.path.join(self.index_dir, "index.faiss")
        rec_path = os.path.join(self.index_dir, "records.pkl")
        if not os.path.exists(idx_path) or not os.path.exists(rec_path):
            raise FileNotFoundError(
                f"Index not found in {self.index_dir}. Run `python -m src.flow build_kb` first."
            )
        self.index = faiss.read_index(idx_path)
        with open(rec_path, "rb") as f:
            self.records = pickle.load(f)
        return self

    # ---------- 检索 ----------
    def query(self, query_text: str, top_k: int = 3) -> List[Tuple[VectorRecord, float]]:
        """返回 [(record, cosine_similarity), ...]，按相似度降序"""
        if self.index is None:
            raise RuntimeError("Index not built/loaded")
        qvec = embed_texts([query_text])
        scores, idxs = self.index.search(qvec, min(top_k, len(self.records)))
        results: List[Tuple[VectorRecord, float]] = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0 or i >= len(self.records):
                continue
            results.append((self.records[i], float(score)))
        return results
