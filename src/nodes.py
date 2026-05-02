"""PocketFlow Node 定义

每个 Node 实现 prep / exec / post 三段：
- prep(shared)  -> 从共享状态里取入参
- exec(prep_res) -> 实际计算（这里允许抛异常，会被 max_retries 捕获）
- post(shared, prep_res, exec_res) -> 写回 shared 并返回下一步 action

action 字符串决定 Flow 走哪条分支（参见 flow.py）。
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from pocketflow import BatchNode, Node

from src.utils.embed import VectorRecord, VectorStore, embed_texts
from src.utils.kb_loader import load_kb
from src.utils.llm import LLMError, chat, judge
from src.utils.mail_clean import parse_inquiry


# ============================================================
# Offline flow nodes（构建索引时用）
# ============================================================

class LoadKBNode(Node):
    """从 kb/*.md 加载知识库到 shared['records']"""

    def prep(self, shared):
        return shared.get("kb_dir")

    def exec(self, kb_dir):
        from src.utils.kb_loader import KB_DIR
        return load_kb(kb_dir or KB_DIR)

    def post(self, shared, prep_res, exec_res):
        shared["records"] = exec_res
        print(f"[LoadKBNode] loaded {len(exec_res)} records")
        return "default"


class BuildIndexNode(Node):
    """对 records 算 embedding 并构建 FAISS 索引，落盘"""

    def __init__(self, max_retries: int = 3, wait: int = 2):
        super().__init__(max_retries=max_retries, wait=wait)

    def prep(self, shared):
        return shared.get("records", []), shared.get("index_dir")

    def exec(self, args):
        records, index_dir = args
        from src.utils.embed import DEFAULT_INDEX_DIR
        store = VectorStore(index_dir or DEFAULT_INDEX_DIR)
        store.build(records)
        store.save()
        return store

    def post(self, shared, prep_res, exec_res):
        shared["store"] = exec_res
        print(f"[BuildIndexNode] saved index to {exec_res.index_dir}")
        return "default"


# ============================================================
# Online flow nodes（处理一条工单时用）
# ============================================================

class ParseInquiryNode(Node):
    """解析用户工单，提取结构化字段 + 干净 body"""

    def prep(self, shared):
        return shared.get("raw_inquiry", "")

    def exec(self, raw):
        return parse_inquiry(raw)

    def post(self, shared, prep_res, exec_res):
        shared["parsed"] = exec_res
        # 写一份给 UI 可视化
        shared["trace"] = shared.get("trace", [])
        shared["trace"].append({
            "node": "ParseInquiryNode",
            "output": {
                "body": exec_res.body[:300],
                "fields": exec_res.fields,
                "has_form": exec_res.has_form,
            },
        })
        return "default"


# 高频问题快速路由规则：(rule_id, 关键词正则, kb_id, 描述)
# 命中即直接拼对应 KB 模板，不走 RAG
FAST_ROUTE_RULES: List[tuple] = [
    ("ad_reward", r"広告.*(最後まで|報酬|もらえ|視聴)", "ad_reward_missing",
     "广告看完不给奖励"),
    ("update_fail", r"アップデート.*できない|更新.*できない", "update_failed",
     "更新失败"),
    ("backpack", r"(リュック|バッグ).*(消え|失|無くな)", "backpack_missing",
     "道具进背包消失"),
    ("guest_account", r"ゲスト.*選|引き継ぎ.*失敗|データ.*消", "account_recovery",
     "误选访客/数据丢失"),
    ("purchase", r"(課金|購入|ダイヤ).*(増えていない|反映|届かない|もらえない)",
     "purchase_issue", "购买未到账"),
]


class FastRouteNode(Node):
    """关键词快速路由：命中规则即返回 'hit'，未命中走 RAG"""

    def prep(self, shared):
        parsed = shared.get("parsed")
        return parsed.body if parsed else ""

    def exec(self, body: str):
        for rule_id, pattern, kb_id, desc in FAST_ROUTE_RULES:
            if re.search(pattern, body):
                return {"rule_id": rule_id, "kb_id": kb_id, "desc": desc, "pattern": pattern}
        return None

    def post(self, shared, prep_res, exec_res):
        shared["fast_route_hit"] = exec_res
        shared["trace"].append({
            "node": "FastRouteNode",
            "output": exec_res or {"hit": False},
        })
        if exec_res is None:
            return "default"  # 走 RAG 路径
        # 命中：把 KB 模板内容塞进 candidates 占位
        records = load_kb()
        target = next((r for r in records if r.kb_id == exec_res["kb_id"]), None)
        if target is None:
            # KB 缺失，回落 RAG
            return "default"
        shared["candidates"] = [(target, 1.0)]  # 给定满分
        shared["confidence_label"] = "high"  # FastRoute 命中视为高置信
        shared["confidence_reason"] = f"FastRoute matched rule '{exec_res['rule_id']}'"
        return "hit"


class EmbedQueryNode(Node):
    """对用户提问 body 做 embedding"""

    def __init__(self, max_retries: int = 3, wait: int = 2):
        super().__init__(max_retries=max_retries, wait=wait)

    def prep(self, shared):
        parsed = shared.get("parsed")
        return parsed.body if parsed else ""

    def exec(self, body: str):
        if not body.strip():
            return None
        return embed_texts([body])

    def post(self, shared, prep_res, exec_res):
        shared["query_vec"] = exec_res
        shared["trace"].append({
            "node": "EmbedQueryNode",
            "output": {"vector_dim": exec_res.shape[1] if exec_res is not None else 0},
        })
        return "default"


class RetrieveNode(Node):
    """从 FAISS 取 top-k 相似 KB"""

    def prep(self, shared):
        parsed = shared.get("parsed")
        store: VectorStore = shared.get("vector_store")
        top_k = shared.get("top_k", 3)
        return parsed.body if parsed else "", store, top_k

    def exec(self, args):
        body, store, top_k = args
        if store is None or not body.strip():
            return []
        return store.query(body, top_k=top_k)

    def post(self, shared, prep_res, exec_res):
        shared["candidates"] = exec_res
        shared["trace"].append({
            "node": "RetrieveNode",
            "output": [
                {"kb_id": r.kb_id, "score": round(s, 4),
                 "category_ja": r.metadata.get("category_ja"),
                 "category_zh": r.metadata.get("category_zh")}
                for r, s in exec_res
            ],
        })
        return "default"


# 置信度阈值
HIGH_THRESHOLD = 0.85
MID_THRESHOLD = 0.60


class ConfidenceCheckNode(Node):
    """三档置信度判定 + LLM judge

    high (>=0.85 且 LLM 判 yes): 自动回复
    mid  (0.60-0.85): 自动回复 + 标 pending_review
    low  (<0.60 或 LLM 判 no): 转人工
    """

    def __init__(self, max_retries: int = 2, wait: int = 1):
        super().__init__(max_retries=max_retries, wait=wait)

    def prep(self, shared):
        parsed = shared.get("parsed")
        candidates = shared.get("candidates", [])
        return parsed.body if parsed else "", candidates

    def exec(self, args):
        body, candidates = args
        if not candidates:
            return {"label": "low", "reason": "no candidates retrieved", "score": 0.0}

        top_record, top_score = candidates[0]
        if top_score < MID_THRESHOLD:
            return {
                "label": "low",
                "reason": f"top score {top_score:.3f} < {MID_THRESHOLD}",
                "score": top_score,
                "top_kb_id": top_record.kb_id,
            }

        if top_score >= HIGH_THRESHOLD:
            # 高分还要过 LLM judge 一轮
            try:
                ok = judge(
                    f"以下のお問い合わせに対して、テンプレート「{top_record.metadata.get('category_ja')}: "
                    f"{top_record.metadata.get('sample_question', '')[:100]}」"
                    f"を使った回答は適切ですか？\n\nお問い合わせ:\n{body[:500]}\n\n"
                    f"yes か no で答えてください。"
                )
            except LLMError:
                ok = True  # LLM 失败时退化为只用 score
            if ok:
                return {
                    "label": "high", "reason": "score>=0.85 and LLM judge yes",
                    "score": top_score, "top_kb_id": top_record.kb_id,
                }
            return {
                "label": "mid", "reason": "score>=0.85 but LLM judge no",
                "score": top_score, "top_kb_id": top_record.kb_id,
            }

        return {
            "label": "mid",
            "reason": f"score in [{MID_THRESHOLD}, {HIGH_THRESHOLD})",
            "score": top_score,
            "top_kb_id": top_record.kb_id,
        }

    def post(self, shared, prep_res, exec_res):
        shared["confidence_label"] = exec_res["label"]
        shared["confidence_reason"] = exec_res["reason"]
        shared["confidence_score"] = exec_res["score"]
        shared["trace"].append({"node": "ConfidenceCheckNode", "output": exec_res})
        return exec_res["label"]  # "high" / "mid" / "low"


class ComposeReplyNode(Node):
    """根据 top-1 KB 模板生成日文回复

    策略：模板填参，不做自由生成，避免破坏敬语。
    - 如果模板里没有变量需替换，直接用模板正文
    - 如果用户工单里有特定信息（如 OS、版本、日期），用 LLM 做"变量微调"——
      但温度低、且 system prompt 强约束"只调整变量、不改敬语结构"
    """

    def __init__(self, max_retries: int = 2, wait: int = 1):
        super().__init__(max_retries=max_retries, wait=wait)

    def prep(self, shared):
        parsed = shared.get("parsed")
        candidates = shared.get("candidates", [])
        confidence = shared.get("confidence_label", "mid")
        return parsed, candidates, confidence

    def exec(self, args):
        parsed, candidates, confidence = args
        if not candidates:
            raise RuntimeError("no candidates to compose from")
        top_record, _ = candidates[0]
        template = top_record.metadata.get("reply_template", "")

        # MVP 策略：直接返回模板正文，不让 LLM 改写。
        # 因为客服模板本身就是高质量敬语，自由改写有破坏风险。
        # 未来可以加一个"变量替换"小步骤（识别 {OS}, {版本} 等占位符）。
        return {
            "reply_ja": template.strip(),
            "kb_id": top_record.kb_id,
            "category_ja": top_record.metadata.get("category_ja"),
            "category_zh": top_record.metadata.get("category_zh"),
            "confidence": confidence,
            "needs_review": confidence == "mid",
        }

    def post(self, shared, prep_res, exec_res):
        shared["reply"] = exec_res
        shared["trace"].append({"node": "ComposeReplyNode", "output": {
            "kb_id": exec_res["kb_id"],
            "category_zh": exec_res["category_zh"],
            "needs_review": exec_res["needs_review"],
            "reply_preview": exec_res["reply_ja"][:200],
        }})
        return "default"


# 低置信兜底话术（日文，礼貌请求人工接手）
FALLBACK_REPLY_JA = (
    "いつもご利用いただきありがとうございます。\n"
    "『ぽちゃガチョ！』サポート担当です。\n\n"
    "お問い合わせいただいた件につきまして、内容を確認のうえ、\n"
    "担当者よりあらためてご連絡差し上げます。\n"
    "今しばらくお待ちいただけますようお願い申し上げます。\n\n"
    "今後とも『ぽちゃガチョ！』をよろしくお願いいたします。\n"
)


class EscalateNode(Node):
    """低置信路径：兜底话术 + 生成中文摘要给运营人工"""

    def __init__(self, max_retries: int = 2, wait: int = 1):
        super().__init__(max_retries=max_retries, wait=wait)

    def prep(self, shared):
        parsed = shared.get("parsed")
        candidates = shared.get("candidates", [])
        return parsed, candidates

    def exec(self, args):
        parsed, candidates = args
        body = parsed.body if parsed else ""
        # 用 LLM 生成中文摘要
        prompt = (
            "以下是日文用户工单，请用 1-3 句中文总结用户主要诉求，"
            "并指出可能的问题类型（账号/购买/广告/更新/活动/其他）：\n\n"
            f"{body[:800]}"
        )
        try:
            summary_zh = chat(
                [
                    {"role": "system", "content": "你是熟悉日本游戏客服的助理，输出简洁中文摘要。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=300,
            )
        except LLMError as e:
            summary_zh = f"(LLM 调用失败: {e}) 用户原文: {body[:200]}"

        return {
            "reply_ja": FALLBACK_REPLY_JA,
            "summary_zh": summary_zh,
            "needs_human": True,
            "candidates": [
                {"kb_id": r.kb_id, "score": round(s, 4),
                 "category_zh": r.metadata.get("category_zh")}
                for r, s in candidates
            ],
        }

    def post(self, shared, prep_res, exec_res):
        shared["reply"] = {
            "reply_ja": exec_res["reply_ja"],
            "kb_id": None,
            "category_ja": None,
            "category_zh": "（转人工）",
            "confidence": "low",
            "needs_review": True,
            "summary_zh": exec_res["summary_zh"],
            "needs_human": True,
        }
        shared["trace"].append({"node": "EscalateNode", "output": {
            "summary_zh": exec_res["summary_zh"],
            "candidates": exec_res["candidates"],
        }})
        return "default"


class OutputNode(Node):
    """最终输出节点：组装 payload"""

    def prep(self, shared):
        return shared

    def exec(self, shared):
        reply = shared.get("reply", {})
        return {
            "reply_ja": reply.get("reply_ja", ""),
            "confidence": reply.get("confidence"),
            "kb_id": reply.get("kb_id"),
            "category_zh": reply.get("category_zh"),
            "needs_review": reply.get("needs_review", False),
            "needs_human": reply.get("needs_human", False),
            "summary_zh": reply.get("summary_zh"),
            "trace": shared.get("trace", []),
        }

    def post(self, shared, prep_res, exec_res):
        shared["final"] = exec_res
        return "default"
