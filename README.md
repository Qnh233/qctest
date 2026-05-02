# 日文客服助手 MVP

针对日本游戏《ぽちゃガチョ！》客服工单的自动回复助手。3 天技术测试题交付版本。

- **核心能力**：日文工单 → 解析 → 关键词路由 / RAG 召回 → 三档置信度判定 → 自动回复 或 转人工 + 中文摘要
- **技术栈**：[PocketFlow](https://github.com/The-Pocket/PocketFlow)（Agent 编排）+ DashScope `qwen-plus`（LLM）+ DashScope `text-embedding-v3`（向量）+ FAISS（本地向量索引）+ Streamlit（演示 UI）
- **知识库**：Markdown + YAML frontmatter，Git 版本管理，运营友好热更新

> 关于"思路复盘"和"为什么这样设计"，请见 [docs/design.md](docs/design.md)。

---

## 一、目录结构

```
qctest/
├── README.md                       # 本文件
├── requirements.txt
├── .env.example                    # 复制成 .env 填 DASHSCOPE_API_KEY
├── app.py                          # Streamlit 演示界面
├── data/
│   └── 副本脱敏数据2026.2.10.xlsx  # 原始工单样本
├── kb/                             # 知识库（自动聚类生成的 Markdown）
│   ├── ad_reward_missing.md
│   ├── purchase_issue.md
│   └── ...                         # 共 ~26 个模板
├── chroma_db/                      # FAISS 索引持久化目录（运行后生成）
├── src/
│   ├── flow.py                     # PocketFlow Flow 装配 + CLI
│   ├── nodes.py                    # 8 个 Node 定义
│   ├── utils/
│   │   ├── llm.py                  # DashScope chat / judge
│   │   ├── embed.py                # DashScope embedding + FAISS VectorStore
│   │   ├── mail_clean.py           # 日文邮件 quote stripping
│   │   └── kb_loader.py            # KB markdown 加载
│   └── etl/
│       ├── parse_excel.py          # Excel → Ticket 结构化
│       └── build_templates.py      # 模板聚类 → KB 生成
├── tests/
│   ├── test_offline.py             # 不需 API key 的离线测试
│   └── test_online_mock.py         # Mock LLM 的端到端测试
├── docs/
│   └── design.md                   # 思路复盘
└── chat_log/                       # AI 协作日志（交付物 C）
```

---

## 二、运行三步走

### 1. 安装环境

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 DASHSCOPE_API_KEY
```

> 没有 DashScope key 的话，可在 https://dashscope.console.aliyun.com/apiKey 创建。
> 默认模型为 `qwen-plus` + `text-embedding-v3`，单次跑通 demo 大约消耗 < ¥0.05。

### 3. 一键构建知识库 + 索引

```bash
# 步骤 a: 从 Excel 聚类生成 KB markdown 候选
python -m src.flow build_kb

# 步骤 b: 把 KB 喂给 embedding 模型 + 建 FAISS 索引
python -m src.flow index
```

构建完成后：`kb/*.md` 是知识库源文件（可手工编辑），`chroma_db/index.faiss` 是向量索引。

### 4. 启动 Demo

```bash
# 选项 A: 命令行跑 5 个预置 demo 工单
python -m src.flow demo

# 选项 B: Streamlit Web UI（推荐用于演示录屏）
streamlit run app.py
```

打开浏览器访问 http://localhost:8501，左侧选 demo 或粘贴工单原文，右侧实时显示每个节点的输出。

---

## 三、Pipeline 架构

```
[ParseInquiryNode]            解析工单结构化字段 + 抽取干净 body
        ↓
[FastRouteNode]               5 条高频规则正则匹配
   hit ↙              ↘ default
[ComposeReplyNode]   [EmbedQueryNode]
                              ↓
                     [RetrieveNode]   FAISS Top-k
                              ↓
                     [ConfidenceCheckNode]   score + LLM judge
              high / mid ↙       ↘ low
              [ComposeReplyNode]   [EscalateNode]   兜底 + 中文摘要
                              ↓
                     [OutputNode]
```

详见 [docs/design.md](docs/design.md) §3。

---

## 四、知识库怎么维护（运营视角）

`kb/*.md` 每个文件 = 一条客服模板，结构：

```markdown
---
id: ad_reward_missing
category_id: ad_reward_missing
category_zh: 广告奖励未发放
category_ja: 広告報酬未付与
trigger_keywords: ["広告", "最後まで", "報酬"]
requires_investigation: true
sample_size: 41
---

# サンプル質問
広告視聴が処理中ばかりで使えない

# 日文回复模板
いつもご利用いただきありがとうございます。
『ぽちゃガチョ！』サポート担当です。
...
```

运营修改步骤：
1. 用任意编辑器改对应 `.md` 文件（中日双语 frontmatter，运营看中文，知识库存日文）。
2. 提交到 Git 主分支。
3. CI 触发 `python -m src.flow index` 重建索引（生产环境部署用）。
4. 重启 Streamlit / 服务即生效。

> 这种"Markdown + Git"模式替代了传统 CRUD 后台，但保持了运营友好性和可审计性。

---

## 五、测试

```bash
# 离线测试（不需 API key）
python tests/test_offline.py

# 端到端 mock 测试（不需 API key，用假向量验证 Pipeline）
python tests/test_online_mock.py
```

---

## 六、交付物对应表

| 交付物 | 位置 |
|---|---|
| **A. 源代码** | 整个仓库 + 本 README |
| **A. 录屏** | `docs/demo.mp4`（5-8 分钟，跑 5 个 Streamlit demo） |
| **B. 思路复盘** | [docs/design.md](docs/design.md) |
| **C. AI 协作日志** | [chat_log/](chat_log/) |

---

## 七、已知限制 & 后续迭代

详见 [docs/design.md](docs/design.md) §6 "未来迭代方向"。
