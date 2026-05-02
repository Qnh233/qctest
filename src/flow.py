"""PocketFlow Flow 装配 + CLI 入口

两个 Flow：
- offline_flow:  LoadKBNode >> BuildIndexNode  （用于离线构建索引）
- online_flow:   端到端处理一条工单的 pipeline

CLI 用法：
    python -m src.flow build_kb            # 构建 KB markdown（聚类）
    python -m src.flow index                # 加载 KB 并构建 FAISS 索引
    python -m src.flow run "<工单原文>"      # 处理一条工单并打印结果
    python -m src.flow demo                  # 跑 5 个预置 demo 工单
"""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

from pocketflow import Flow

from src.nodes import (
    BuildIndexNode,
    ComposeReplyNode,
    ConfidenceCheckNode,
    EmbedQueryNode,
    EscalateNode,
    FastRouteNode,
    LoadKBNode,
    OutputNode,
    ParseInquiryNode,
    RetrieveNode,
)
from src.utils.embed import VectorStore
from dotenv import load_dotenv

load_dotenv()
# 从环境中获取top_k参数
_top_k = int(os.environ.get("TOP_K", 3))
    

# ============================================================
# Offline flow
# ============================================================

def build_offline_flow() -> Flow:
    """LoadKBNode -> BuildIndexNode"""
    load = LoadKBNode()
    build = BuildIndexNode()
    load >> build
    return Flow(start=load)


# ============================================================
# Online flow
# ============================================================

def build_online_flow() -> Flow:
    """端到端工单处理流程

    parse -> fast_route
        fast_route - "hit"     -> compose -> output
        fast_route - "default" -> embed -> retrieve -> conf
            conf - "high"  -> compose -> output
            conf - "mid"   -> compose -> output
            conf - "low"   -> escalate -> output
    """
    parse = ParseInquiryNode()
    fast = FastRouteNode()
    embed = EmbedQueryNode()
    retrieve = RetrieveNode()
    conf = ConfidenceCheckNode()
    compose = ComposeReplyNode()
    escalate = EscalateNode()
    output = OutputNode()

    parse >> fast
    fast - "hit" >> compose
    fast - "default" >> embed
    embed >> retrieve
    retrieve >> conf
    conf - "high" >> compose
    conf - "mid" >> compose
    conf - "low" >> escalate
    compose >> output
    escalate >> output

    return Flow(start=parse)


def run_inquiry(raw_text: str, store: Optional[VectorStore] = None) -> dict:
    """便捷入口：处理一条工单，返回最终 payload"""
    if store is None:
        store = VectorStore().load()

    flow = build_online_flow()
    shared = {
        "raw_inquiry": raw_text,
        "vector_store": store,
        "top_k": _top_k,
        "trace": [],
    }
    flow.run(shared)
    return shared.get("final", {})


# ============================================================
# CLI
# ============================================================

DEMO_INQUIRIES = [
    # 1. 广告看完不给奖励（应被 FastRoute 直接命中）
    """お問い合わせ
アカウントID :
プレイヤー名 : テスト
アプリバージョン : 1.1.0
ご利用のOSバージョン : iOS17.0
ご利用端末名 : iPhone14
お問い合わせ内容の種類 : ゲームの不具合に関するお問い合わせ
ご利用環境 : iOS
問題が発生した日時 : 2024-03-10 10:30
メールアドレス :
お問い合わせ内容 ：広告を最後まで視聴したのに報酬がもらえません。何度試しても同じです。
添付ファイル ：""",
    # 2. 更新失败（FastRoute 命中）
    """お問い合わせ
アカウントID :
プレイヤー名 :
アプリバージョン : 1.0.9
ご利用のOSバージョン : Android13
ご利用端末名 : Pixel7
お問い合わせ内容の種類 : ゲームの不具合に関するお問い合わせ
ご利用環境 : Google Play
問題が発生した日時 : 2024-03-15 09:00
メールアドレス :
お問い合わせ内容 ：アップデートができないのでゲームに入れません。
添付ファイル ：""",
    # 3. 购买未到账（FastRoute 命中或 RAG 高置信）
    """お問い合わせ
アカウントID :
プレイヤー名 : ハナコ
アプリバージョン : 1.1.4
ご利用のOSバージョン : iOS17.2
ご利用端末名 : iPhone15
お問い合わせ内容の種類 : アイテム購入時に問題が発生した
ご利用環境 : iOS
問題が発生した日時 : 2024-03-20 18:00
メールアドレス :
お問い合わせ内容 ：ダイヤを購入しましたが、ゲーム内に反映されていません。
添付ファイル ：""",
    # 4. 账号引继问题（FastRoute 命中）
    """お問い合わせ
アカウントID :
プレイヤー名 :
アプリバージョン : 1.1.0
ご利用のOSバージョン : Android14
ご利用端末名 :
お問い合わせ内容の種類 : アカウント?引継ぎについて
ご利用環境 : Google Play
問題が発生した日時 :
メールアドレス :
お問い合わせ内容 ：機種変更をしてゲストを選んでしまい、データが消えてしまいました。元に戻せますか。
添付ファイル ：""",
    # 5. 长尾杂问（应走 RAG 中低置信路径，可能转人工）
    """お問い合わせ
アカウントID :
プレイヤー名 : テスト
アプリバージョン : 1.1.4
ご利用のOSバージョン : iOS16.5
ご利用端末名 : iPhone13
お問い合わせ内容の種類 : ご意見?ご要望
ご利用環境 : iOS
問題が発生した日時 :
メールアドレス :
お問い合わせ内容 ：イベントの報酬で確定演出があったのに金色じゃないキャラが出ました。バグでしょうか。
添付ファイル ：""",
]


def cli_build_kb():
    """运行模板聚类（kb/*.md）"""
    from src.etl.build_templates import build_kb
    build_kb()


def cli_build_index():
    """加载 kb/*.md，构建 FAISS 索引"""
    flow = build_offline_flow()
    shared: dict = {}
    flow.run(shared)


def cli_run(raw: str):
    result = run_inquiry(raw)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cli_demo():
    store = VectorStore().load()
    for i, raw in enumerate(DEMO_INQUIRIES, 1):
        print(f"\n{'='*60}\n=== DEMO #{i} ===\n{'='*60}")
        result = run_inquiry(raw, store=store)
        print(f"confidence: {result.get('confidence')}")
        print(f"kb_id:      {result.get('kb_id')}")
        print(f"category:   {result.get('category_zh')}")
        print(f"needs_human:{result.get('needs_human')}")
        print(f"reply preview:")
        print((result.get("reply_ja") or "")[:300])
        if result.get("summary_zh"):
            print(f"\n[人工摘要] {result['summary_zh']}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "build_kb":
        cli_build_kb()
    elif cmd == "index":
        cli_build_index()
    elif cmd == "run" and len(sys.argv) >= 3:
        cli_run(sys.argv[2])
    elif cmd == "demo":
        cli_demo()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
