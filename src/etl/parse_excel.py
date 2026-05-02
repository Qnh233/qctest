"""Excel 工单数据解析

输入：副本脱敏数据2026.2.10.xlsx（メールID + 枝番 + 内容 三列）
输出：list[Ticket]，每条工单包含解析后的用户提问与所有客服回复

数据结构关键事实：
- 总 5950 行 / 2872 工单
- 枝番 1 = 用户提问，枝番 2+ = 客服 / 用户对话历史
- 长会话回复中 sub_id>=3 普遍包含完整引用历史，必须经 mail_clean 处理
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import pandas as pd

from src.utils.mail_clean import ParsedInquiry, clean_reply, parse_inquiry


@dataclass
class Ticket:
    """一条完整工单（用户提问 + 后续所有回复）"""
    ticket_id: int
    inquiry: ParsedInquiry  # 用户原始提问（解析后）
    first_reply: Optional[str] = None  # 第一条客服回复（清洗后）
    all_replies: List[str] = field(default_factory=list)  # 全部回复
    raw_rows: List[dict] = field(default_factory=list)


# 默认数据路径
DEFAULT_XLSX = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "副本脱敏数据2026.2.10.xlsx",
)


def load_tickets(xlsx_path: str = DEFAULT_XLSX) -> List[Ticket]:
    """读取 Excel 并按工单聚合"""
    df = pd.read_excel(xlsx_path)
    df.columns = ["ticket_id", "sub_id", "content"]
    df["content"] = df["content"].fillna("").astype(str)
    df = df.sort_values(["ticket_id", "sub_id"]).reset_index(drop=True)

    tickets: List[Ticket] = []
    for tid, group in df.groupby("ticket_id"):
        rows = group.to_dict("records")
        inquiry_row = next((r for r in rows if r["sub_id"] == 1), None)
        if inquiry_row is None:
            continue
        inquiry = parse_inquiry(inquiry_row["content"])

        replies = [clean_reply(r["content"]) for r in rows if r["sub_id"] >= 2]
        replies = [r for r in replies if r]  # 去空
        first_reply = replies[0] if replies else None

        tickets.append(
            Ticket(
                ticket_id=int(tid),
                inquiry=inquiry,
                first_reply=first_reply,
                all_replies=replies,
                raw_rows=rows,
            )
        )
    return tickets


def iter_qa_pairs(tickets: List[Ticket]) -> Iterator[tuple[int, str, str]]:
    """遍历有"用户问 + 客服回"的高质量 QA 对，用于后续模板聚类

    Yields: (ticket_id, user_question_clean, first_reply_clean)
    """
    for t in tickets:
        if t.first_reply and t.inquiry.body:
            yield t.ticket_id, t.inquiry.body, t.first_reply


if __name__ == "__main__":
    # 自检：跑一次看数据规模
    tks = load_tickets()
    qa = list(iter_qa_pairs(tks))
    print(f"loaded {len(tks)} tickets, {len(qa)} valid QA pairs")
    if qa:
        sample = qa[0]
        print(f"\nsample ticket_id={sample[0]}")
        print(f"Q: {sample[1][:200]}")
        print(f"A: {sample[2][:300]}")
