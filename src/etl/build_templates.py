"""离线模板聚类与知识库生成

核心策略：
1. 客服回复高度模板化（同一类问题回复几乎一字不差），所以用文本相似度即可聚类，
   不需要 LLM 或语义模型。
2. 每个聚类簇 = 一个 KB 模板候选；选取簇中最长回复作为模板正文（保留信息最全）。
3. 关键词通过对该簇用户提问做 N-gram 频次统计提取（取簇内频次显著高于全局的词）。
4. 类别通过预定义关键词字典做规则分配。

输出：kb/*.md，每个文件包含 YAML frontmatter（id/category/keywords/...）+ 日文模板正文。
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from rapidfuzz import fuzz

from src.etl.parse_excel import iter_qa_pairs, load_tickets

KB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "kb",
)


# ---------- 类别字典：日文关键词 → (id, 中文类别名, 日文类别名) ----------
# 顺序敏感：靠前的优先匹配
CATEGORY_RULES: List[Tuple[str, str, str, str]] = [
    # (id, 中文, 日文, 日文关键词正则)
    ("ad_reward_missing", "广告奖励未发放", "広告報酬未付与",
     r"広告.*(最後まで|報酬|もらえ|付与|視聴)"),
    ("update_failed", "更新失败", "アップデート失敗",
     r"アップデート.*(できない|失敗|進ま)|更新.*できない"),
    ("account_recovery", "账号引继/数据丢失", "アカウント引継・データ消失",
     r"(ゲスト.*選|引継|データ.*消|アカウント.*消|引き継ぎ)"),
    ("backpack_missing", "道具消失（背包）", "アイテム消失（リュック）",
     r"(リュック|バッグ).*(消え|失|入れた|無くな)"),
    ("purchase_issue", "购买未到账", "購入未反映",
     r"(購入|課金|ダイヤ|アイテム).*(増えていない|反映|届かない|貰えない|もらえない)"),
    ("login_issue", "登录问题", "ログイン問題",
     r"(ログイン|起動).*(できない|出来ない|エラー|落ちる)"),
    ("crash_freeze", "闪退/卡死", "クラッシュ・フリーズ",
     r"(落ちる|フリーズ|止まる|強制終了|クラッシュ)"),
    ("event_bug", "活动BUG/反馈", "イベントBUG・意見",
     r"(イベント|ガチャ|排出|確率).*(おかしい|問題|不具合|バグ)"),
    ("refund_request", "退款请求", "返金要請",
     r"(返金|キャンセル|払い戻)"),
]


def assign_category(user_question: str) -> Tuple[str, str, str]:
    """根据用户提问关键词分类，未命中返回 ('other_inquiry', '其他咨询', 'その他お問い合わせ')"""
    for cid, cn, ja, pattern in CATEGORY_RULES:
        if re.search(pattern, user_question):
            return cid, cn, ja
    return "other_inquiry", "其他咨询", "その他お問い合わせ"


# ---------- 文本聚类 ----------
@dataclass
class Cluster:
    cluster_id: int
    category_id: str
    category_zh: str
    category_ja: str
    representative_reply: str  # 簇内最长的回复（最有信息量）
    user_questions: List[str]
    sample_size: int


def _normalize(text: str) -> str:
    """归一化文本（去全角空格、连续空白），用于聚类对比"""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def cluster_replies(
    qa_pairs: List[Tuple[int, str, str]],
    similarity_threshold: int = 88,
    head_chars: int = 300,
) -> List[Cluster]:
    """按客服回复文本相似度聚类

    Args:
        qa_pairs: (ticket_id, question, reply) 列表
        similarity_threshold: rapidfuzz token_set_ratio 相似度阈值（0-100）
        head_chars: 比较时只取回复前 head_chars 个字符（开头模板话术决定类别）
    """
    clusters: List[Cluster] = []
    cluster_heads: List[str] = []  # 各簇的代表头部，用于快速比对

    for tid, q, reply in qa_pairs:
        if not reply or len(reply) < 30:
            continue  # 过短回复（如纯转发）跳过
        norm_reply = _normalize(reply)
        head = norm_reply[:head_chars]

        # 找最相似的已有簇
        best_idx = -1
        best_score = 0
        for i, ch in enumerate(cluster_heads):
            score = fuzz.token_set_ratio(head, ch)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_score >= similarity_threshold and best_idx >= 0:
            # 加入已有簇
            c = clusters[best_idx]
            c.user_questions.append(q)
            c.sample_size += 1
            # 如果新回复更长，更新代表回复（保留最全信息）
            if len(reply) > len(c.representative_reply):
                c.representative_reply = reply
                cluster_heads[best_idx] = head
        else:
            # 新建簇
            cid, cn, ja = assign_category(q)
            new_cluster = Cluster(
                cluster_id=len(clusters),
                category_id=cid,
                category_zh=cn,
                category_ja=ja,
                representative_reply=reply,
                user_questions=[q],
                sample_size=1,
            )
            clusters.append(new_cluster)
            cluster_heads.append(head)

    return clusters


# ---------- 关键词提取 ----------
# 日文关键词：长度 2-8 的连续假名/汉字片段
JP_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{2,8}"
)
# 通用停用词（这些词在所有问题里都频繁出现，不是判别词）
STOPWORDS = {
    "ありがとう", "お問い合わせ", "よろしく", "申し訳", "サポート",
    "について", "ください", "ですが", "ました", "ません",
    "という", "という事", "ます", "です", "した", "して",
    "ところ", "こと", "もの", "ため", "場合", "現在", "今回",
    "対応", "確認", "情報", "内容", "回答", "教えて",
    "なります", "なる", "あります", "ある", "いる", "いた",
    "そう", "この", "その", "あの", "問題", "発生",
    "ぽちゃガチョ", "プレイ", "ゲーム", "アプリ",
}


def extract_keywords(questions: List[str], top_k: int = 6) -> List[str]:
    """从一组用户提问里提取高频判别词作为 trigger_keywords"""
    counter: Counter = Counter()
    for q in questions:
        tokens = JP_TOKEN_RE.findall(q or "")
        for t in tokens:
            if t in STOPWORDS:
                continue
            counter[t] += 1
    # 至少出现 2 次（在簇内有重复）的词更可信
    candidates = [(w, c) for w, c in counter.items() if c >= 2]
    if not candidates:
        candidates = list(counter.items())
    candidates.sort(key=lambda x: (-x[1], -len(x[0])))
    return [w for w, _ in candidates[:top_k]]


# ---------- KB markdown 写出 ----------
def make_kb_id(category_id: str, suffix: int) -> str:
    if suffix == 0:
        return category_id
    return f"{category_id}_{suffix:02d}"


def to_markdown(cluster: Cluster, kb_id: str) -> str:
    """把聚类簇转成 KB markdown（YAML frontmatter + 日文模板正文）"""
    keywords = extract_keywords(cluster.user_questions)
    kw_str = ", ".join(f'"{k}"' for k in keywords)

    # 是否需要进一步调查（出现"頂戴したい"/"お送りください"等表示要用户补信息的话术）
    requires_invest = bool(
        re.search(r"(お寄せいただき|お送りください|ご連絡くださいます|頂戴|ご確認)",
                  cluster.representative_reply)
    )

    # 截取一段示例用户提问（脱敏后）
    sample_q = cluster.user_questions[0] if cluster.user_questions else ""
    if len(sample_q) > 120:
        sample_q = sample_q[:120] + "..."

    fm = (
        "---\n"
        f"id: {kb_id}\n"
        f"category_id: {cluster.category_id}\n"
        f"category_zh: {cluster.category_zh}\n"
        f"category_ja: {cluster.category_ja}\n"
        f"trigger_keywords: [{kw_str}]\n"
        f"requires_investigation: {str(requires_invest).lower()}\n"
        f"sample_size: {cluster.sample_size}\n"
        "---\n\n"
        "# サンプル質問\n\n"
        f"{sample_q}\n\n"
        "# 日文回复模板\n\n"
        f"{cluster.representative_reply.strip()}\n"
    )
    return fm


def build_kb(
    out_dir: str = KB_DIR,
    min_cluster_size: int = 2,
    max_per_category: int = 15,
) -> List[str]:
    """主入口：跑完整 ETL 并写出 KB markdown 文件

    Args:
        out_dir: 输出目录
        min_cluster_size: 簇最小成员数（过滤孤立的怪样本）
        max_per_category: 每个类别下最多保留多少个变体模板（避免同类灌满）
    """
    os.makedirs(out_dir, exist_ok=True)

    # 清理旧文件
    for f in os.listdir(out_dir):
        if f.endswith(".md"):
            os.remove(os.path.join(out_dir, f))

    print("[1/3] loading tickets...")
    tickets = load_tickets()
    qa = list(iter_qa_pairs(tickets))
    print(f"      -> {len(tickets)} tickets, {len(qa)} valid QA pairs")

    print("[2/3] clustering replies...")
    clusters = cluster_replies(qa)
    clusters = [c for c in clusters if c.sample_size >= min_cluster_size]
    clusters.sort(key=lambda c: -c.sample_size)
    print(f"      -> {len(clusters)} clusters (size >= {min_cluster_size})")

    print("[3/3] writing markdown...")
    written: List[str] = []
    cat_counter: Dict[str, int] = {}
    for c in clusters:
        idx = cat_counter.get(c.category_id, 0)
        if idx >= max_per_category:
            continue
        cat_counter[c.category_id] = idx + 1

        kb_id = make_kb_id(c.category_id, idx)
        path = os.path.join(out_dir, f"{kb_id}.md")
        md = to_markdown(c, kb_id)
        with open(path, "w", encoding="utf-8") as f:
            f.write(md)
        written.append(path)

    print(f"      -> wrote {len(written)} KB files to {out_dir}")
    # 类别分布（cat_counter 即为各类别已写文件数）
    print("\nCategory distribution:")
    for cid, n in sorted(cat_counter.items(), key=lambda x: -x[1]):
        print(f"  {cid}: {n}")
    return written


if __name__ == "__main__":
    build_kb()
