"""客服助手 MVP 演示界面（Streamlit）

布局：
- 左栏：粘贴工单原文 + 5 个预置 demo 按钮 + 提交按钮
- 右栏：Pipeline 各节点的输出可视化
   1. ParseInquiryNode -> 结构化字段 + 干净 body
   2. FastRouteNode    -> 是否命中规则
   3. EmbedQueryNode   -> 向量维度
   4. RetrieveNode     -> Top-k 召回（含分数）
   5. ConfidenceCheckNode -> 三档置信度判定
   6. ComposeReplyNode / EscalateNode -> 最终日文回复 / 中文摘要
"""
from __future__ import annotations

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.flow import DEMO_INQUIRIES, run_inquiry
from src.utils.embed import VectorStore


st.set_page_config(
    page_title="ぽちゃガチョ! 客服助手 MVP",
    page_icon=None,
    layout="wide",
)


# --- 缓存：向量索引只加载一次 ---
@st.cache_resource(show_spinner="加载向量索引...")
def get_store() -> VectorStore:
    try:
        return VectorStore().load()
    except FileNotFoundError:
        st.error(
            "向量索引尚未构建。请先在终端运行: "
            "`python -m src.flow build_kb && python -m src.flow index`"
        )
        st.stop()


# --- 侧边栏：关键元信息 ---
def _kb_count() -> int:
    kb_dir = os.path.join(os.path.dirname(__file__), "kb")
    if not os.path.isdir(kb_dir):
        return 0
    return sum(1 for f in os.listdir(kb_dir) if f.endswith(".md"))


with st.sidebar:
    st.markdown("### 系统信息")
    st.metric("KB 模板数", _kb_count())
    st.markdown(
        """
**置信度阈值**
- HIGH ≥ 0.85  自动回复
- MID  0.60 ~ 0.85  自动回复 + 待复核
- LOW  < 0.60  转人工 + 中文摘要

**Pipeline**

```
Parse → FastRoute
  ├─ hit  → Compose → Output
  └─ miss → Embed → Retrieve → Confidence
              ├─ high/mid → Compose → Output
              └─ low      → Escalate → Output
```
"""
    )
    st.caption("PocketFlow + Qwen + FAISS")


# ============================================================
# 页面头部
# ============================================================
st.title("ぽちゃガチョ! 日文客服助手 MVP")
st.caption(
    "PocketFlow Pipeline 演示 · 工单 → 解析 → 规则路由 / RAG → 置信度判定 → 自动回复 / 转人工"
)

# 检查 API key
if not os.environ.get("DASHSCOPE_API_KEY"):
    from dotenv import load_dotenv
    load_dotenv()
if not os.environ.get("DASHSCOPE_API_KEY"):
    st.warning("未检测到 DASHSCOPE_API_KEY 环境变量。请配置 .env 后再运行。")

DEMO_LABELS = [
    "1. 广告奖励未发放（FastRoute）",
    "2. 更新失败（无对应模板, 走 RAG）",
    "3. 购买未到账（FastRoute）",
    "4. 账号误选访客（FastRoute）",
    "5. 长尾活动反馈（中低置信）",
]

col_left, col_right = st.columns([0.4, 0.6], gap="large")

# ============================================================
# 左栏：输入
# ============================================================
with col_left:
    st.subheader("输入工单")

    # 5 个 demo 按钮，分两行
    demo_cols_row1 = st.columns(3)
    demo_cols_row2 = st.columns(2)
    demo_cols = list(demo_cols_row1) + list(demo_cols_row2)
    for i, (col, label) in enumerate(zip(demo_cols, DEMO_LABELS)):
        if col.button(label, key=f"demo_{i}", use_container_width=True):
            st.session_state["raw_inquiry"] = DEMO_INQUIRIES[i]

    raw_inquiry = st.text_area(
        "工单原文（日文）",
        value=st.session_state.get("raw_inquiry", ""),
        height=420,
        placeholder="お問い合わせ\nアカウントID :\n...",
        key="raw_input",
    )

    submit = st.button("提交", type="primary", use_container_width=True)


# ============================================================
# 右栏：Pipeline 可视化
# ============================================================
with col_right:
    st.subheader("Pipeline 输出")

    if not submit or not raw_inquiry.strip():
        st.info("从左侧粘贴工单或点击 demo 按钮，然后点提交。")
    else:
        # 加载向量索引
        store = get_store()

        with st.spinner("跑 Pipeline 中..."):
            try:
                result = run_inquiry(raw_inquiry, store=store)
            except Exception as e:  # 捕获 LLM/embedding 错误统一展示
                st.error(f"Pipeline 失败: {type(e).__name__}: {e}")
                st.stop()

        trace = result.get("trace", [])
        confidence = result.get("confidence", "?")
        needs_human = result.get("needs_human", False)

        # ---- 总览条 ----
        score = next(
            (s["output"].get("score") for s in trace if s["node"] == "ConfidenceCheckNode"),
            None,
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("置信度", (confidence or "N/A").upper())
        c2.metric("分数", f"{score:.3f}" if isinstance(score, (int, float)) else "—")
        c3.metric("命中模板", result.get("kb_id") or "—")
        c4.metric("路由", "转人工" if needs_human else "自动回复")

        # ---- 逐节点展示 ----
        for step in trace:
            with st.expander(f"{step['node']}", expanded=True):
                out = step.get("output")
                if step["node"] == "ParseInquiryNode":
                    st.write("**清洗后正文：**")
                    st.code(out.get("body", ""), language="text")
                    st.write("**结构化字段：**")
                    st.json(out.get("fields", {}))
                elif step["node"] == "FastRouteNode":
                    if out and out.get("rule_id"):
                        st.success(
                            f"命中规则 `{out['rule_id']}` -> kb_id=`{out['kb_id']}` ({out['desc']})"
                        )
                        st.code(f"pattern: {out['pattern']}", language="text")
                    else:
                        st.info("未命中关键词规则，转 RAG 路径")
                elif step["node"] == "EmbedQueryNode":
                    st.write(f"向量维度: `{out.get('vector_dim')}`")
                elif step["node"] == "RetrieveNode":
                    st.write("**Top-k 召回：**")
                    if out:
                        st.dataframe(out, use_container_width=True)
                    else:
                        st.warning("无召回结果")
                elif step["node"] == "ConfidenceCheckNode":
                    label = out.get("label")
                    score = out.get("score", 0)
                    reason = out.get("reason", "")
                    if label == "high":
                        st.success(f"HIGH (score={score:.3f}) — {reason}")
                    elif label == "mid":
                        st.warning(f"MID (score={score:.3f}) — {reason}")
                    else:
                        st.error(f"LOW (score={score:.3f}) — {reason}")
                elif step["node"] == "ComposeReplyNode":
                    st.write(f"使用模板: `{out.get('kb_id')}` ({out.get('category_zh')})")
                    if out.get("needs_review"):
                        st.warning("此回复 confidence=mid，建议人工复核后再发送")
                elif step["node"] == "EscalateNode":
                    st.write("**中文摘要（给运营人工）：**")
                    st.info(out.get("summary_zh", ""))
                    st.write("**RAG 候选（仅参考）：**")
                    if out.get("candidates"):
                        st.dataframe(out["candidates"], use_container_width=True)
                else:
                    st.json(out)

        # ---- 最终回复 ----
        st.markdown("---")
        st.subheader("最终回复（日文）")
        st.text_area(
            "Reply",
            value=result.get("reply_ja", ""),
            height=320,
            label_visibility="collapsed",
        )

        if result.get("summary_zh"):
            st.subheader("人工接手参考（中文摘要）")
            st.info(result["summary_zh"])

        # 调试展开
        with st.expander("Raw payload (debug)", expanded=False):
            st.json({k: v for k, v in result.items() if k != "trace"})
