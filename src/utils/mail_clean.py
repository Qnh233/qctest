"""日文邮件清洗工具

工单数据里 sub_id>=3 的邮件普遍带有完整的引用历史（>、>>、>>> 嵌套），
同一段客服模板话术会被重复 N 次，直接入 RAG 会严重污染 embedding。

本模块负责：
1. 剥离引用块（行首 >、>> 等）
2. 剥离日期签名行（"2024年X月X日 ... カスタマーサポート"）
3. 剥离工单结构化表头（アカウントID/プレイヤー名/...）以提取真正的用户问题正文
"""
from __future__ import annotations

import re
from dataclasses import dataclass


# 行首引用前缀：> / >> / >>> 等（含可能的空白）
QUOTE_LINE_RE = re.compile(r"^\s*>+\s?", re.MULTILINE)

# 日期签名行（日文邮件回复的开场签名）
# 例：2024年2月27日(火) 13:46 【ぽちゃガチョ！カスタマーサポート】 <>:
SIGNATURE_RE = re.compile(
    r"\d{4}年\d{1,2}月\d{1,2}日.*?(カスタマーサポート|サポート).*?:?\s*$",
    re.MULTILINE,
)
# 另一种签名：2024/02/28 20:55:59 敷島のくるるたん:
# 也兼容空署名：2024/02/29 18:05:56 :
SIGNATURE_RE2 = re.compile(
    r"\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{1,2}:\d{1,2}\s*.*?:\s*$",
    re.MULTILINE,
)

# 工单结构化表头字段列表
FORM_FIELDS = [
    "アカウントID",
    "プレイヤー名",
    "アプリバージョン",
    "ご利用のOSバージョン",
    "ご利用端末名",
    "お問い合わせ内容の種類",
    "ご利用環境",
    "問題が発生した日時",
    "メールアドレス",
    "添付ファイル",
]


@dataclass
class ParsedInquiry:
    """用户工单解析结果"""
    raw: str
    body: str  # 真正的问题描述（去掉表头 / 引用 / 签名后的纯净文本）
    fields: dict  # 表头结构化字段
    has_form: bool  # 是否检测到工单表头


# 不带前缀的"裸引用"工单表头：客服回复末尾常 paste 一份用户原始工单，必须裁掉
# 触发标志：连续出现 "お問い合わせ\nアカウントID" 或单行 "アカウントID : "
BARE_QUOTE_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:お問い合わせ\s*\n)?\s*アカウントID\s*[:：]",
)


def strip_quotes(text: str) -> str:
    """保守清洗：剥离行首 > 引用块 + 日期签名行（适用于用户工单和客服回复）"""
    if not text:
        return ""
    text = SIGNATURE_RE.sub("", text)
    text = SIGNATURE_RE2.sub("", text)
    cleaned_lines = []
    for line in text.splitlines():
        if QUOTE_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def strip_trailing_form_header(text: str) -> str:
    """裁掉客服回复尾部 paste 的用户原始工单表头（仅用于客服回复清洗）

    客服回复邮件末尾常见格式：
        ...回复正文...
        お問い合わせ
        アカウントID :
        プレイヤー名 :
        ...
    用 BARE_QUOTE_HEADER_RE 找到这个分界点后裁掉。
    """
    if not text:
        return ""
    m = BARE_QUOTE_HEADER_RE.search(text)
    if m:
        return text[: m.start()].rstrip()
    return text


def parse_inquiry(raw: str) -> ParsedInquiry:
    """解析用户工单（sub_id=1）

    工单格式示例：
        お問い合わせ
        アカウントID :
        プレイヤー名 :
        アプリバージョン : 1.01
        ...
        お問い合わせ内容 ：用户实际问题文字
        添付ファイル ：
    """
    raw = raw or ""
    cleaned = strip_quotes(raw)
    fields: dict = {}
    has_form = False

    # 提取每个字段值
    for f in FORM_FIELDS:
        # 字段名后可能是 ":" 或 "：" 加值，到下一个字段名/换行结束
        m = re.search(rf"{re.escape(f)}\s*[:：]\s*([^\n]*)", cleaned)
        if m:
            has_form = True
            fields[f] = m.group(1).strip()

    # 提取 "お問い合わせ内容" 字段值（核心问题描述）
    body = ""
    body_m = re.search(
        r"お問い合わせ内容\s*[:：]\s*(.+?)(?=\n\s*(?:添付ファイル|アカウントID|$))",
        cleaned,
        re.DOTALL,
    )
    if body_m:
        body = body_m.group(1).strip()
        fields["お問い合わせ内容"] = body
    else:
        # 没识别出表头，把整段当作 body
        body = cleaned

    return ParsedInquiry(raw=raw, body=body, fields=fields, has_form=has_form)


def clean_reply(raw: str) -> str:
    """清洗客服回复（sub_id>=2）：去引用 + 签名 + 尾部 paste 的用户工单表头"""
    out = strip_quotes(raw or "")
    out = strip_trailing_form_header(out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out
