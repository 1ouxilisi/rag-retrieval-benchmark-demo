# -*- coding: utf-8 -*-
"""
检索策略对照评测：vector / bm25 / hybrid(RRF)。

设计要点（v2）：
- 评测集按题型分层，而不是一把抓：
  * term       含稀有术语/编码/数值，关键词路径应有优势
  * paraphrase 纯口语改写、与原文词汇几乎不重叠，语义路径应有优势
  * mixed      术语与口语混写，且存在同主题干扰文档，需要两路融合
- 只有分层统计才能看出"某一路在什么题型上失效"，全量平均会把差异抹平。

指标：Recall@K（期望来源是否进入 Top-K）、MRR@K（首个命中位置的倒数排名）。
用法：python eval_retrieval.py
输出：控制台汇总 + retrieval_report.md
"""
import json
import os

import chunking
from retrievers import RetrievalBenchmark, TOP_K

BASE = os.path.dirname(os.path.abspath(__file__))
EVAL_FILE = os.path.join(BASE, "eval_set.json")
REPORT_FILE = os.path.join(BASE, "retrieval_report.md")
STRATEGIES = ["vector", "bm25", "hybrid"]

TYPE_ORDER = ["term", "paraphrase", "mixed"]
TYPE_LABEL = {
    "term": "术语型",
    "paraphrase": "口语改写型",
    "mixed": "混合型",
}


def hit_rank(expect: str, hits: list):
    """返回期望来源在命中列表中的 1-based 排名；未命中返回 None。"""
    for rank, h in enumerate(hits, start=1):
        if expect in h["source"]:
            return rank
    return None


def empty_summary():
    return {s: {"hit": 0, "mrr": 0.0, "n": 0} for s in STRATEGIES}


def add(summary, strategy, rank):
    summary[strategy]["n"] += 1
    if rank is not None:
        summary[strategy]["hit"] += 1
        summary[strategy]["mrr"] += 1.0 / rank


def fmt(summary, n):
    rows = []
    for s in STRATEGIES:
        hit = summary[s]["hit"]
        recall = hit / n if n else 0.0
        mrr = summary[s]["mrr"] / n if n else 0.0
        rows.append((s, hit, recall, mrr))
    return rows


def main():
    chunks = chunking.load_chunks(os.path.join(BASE, "docs"))
    bench = RetrievalBenchmark(chunks)
    with open(EVAL_FILE, encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    overall = empty_summary()
    by_type = {t: empty_summary() for t in TYPE_ORDER}

    for item in cases:
        t = item.get("type", "mixed")
        row = {"id": item["id"], "type": t, "q": item["question"],
               "expect": item["expect_source"], "strategies": {}}
        for s in STRATEGIES:
            hits = bench.retrieve(item["question"], strategy=s, top_k=TOP_K)
            rank = hit_rank(item["expect_source"], hits)
            row["strategies"][s] = {"rank": rank, "sources": [h["source"] for h in hits]}
            add(overall, s, rank)
            add(by_type.setdefault(t, empty_summary()), s, rank)
        rows.append(row)

    n = len(cases)
    lines = [
        "# 检索策略对照评测报告",
        "",
        f"- 评测题数：{n}（术语型 / 口语改写型 / 混合型 各 10 题）",
        f"- 语料：{len(chunks)} 个文本块，来自 {len(set(c['source'] for c in chunks))} 份文档",
        f"- Top-K = {TOP_K}；向量模型：bge-m3:latest；融合方式：RRF(k=60)",
        "",
        "## 总体结果",
        "",
        "| 检索策略 | Recall@%d | MRR@%d |" % (TOP_K, TOP_K),
        "| --- | --- | --- |",
    ]
    for s, hit, recall, mrr in fmt(overall, n):
        lines.append(f"| {s} | {hit}/{n} = {recall:.0%} | {mrr:.3f} |")

    lines += ["", "## 分题型结果", "",
              "| 题型 | 策略 | Recall@%d | MRR@%d |" % (TOP_K, TOP_K),
              "| --- | --- | --- | --- |"]
    for t in TYPE_ORDER:
        sub = by_type.get(t)
        if not sub:
            continue
        m = sub["vector"]["n"]
        for s, hit, recall, mrr in fmt(sub, m):
            lines.append(f"| {TYPE_LABEL.get(t, t)} | {s} | {hit}/{m} = {recall:.0%} | {mrr:.3f} |")

    lines += ["", "## 逐题明细", "",
              "| # | 题型 | 问题 | 期望来源 | vector | bm25 | hybrid |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        def cell(s):
            rank = r["strategies"][s]["rank"]
            return f"#{rank}" if rank is not None else "✗"
        lines.append(
            f"| {r['id']} | {TYPE_LABEL.get(r['type'], r['type'])} | {r['q']} | {r['expect']} "
            f"| {cell('vector')} | {cell('bm25')} | {cell('hybrid')} |"
        )

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"语料：{len(chunks)} chunks / {len(set(c['source'] for c in chunks))} docs")
    print("— 总体 —")
    for s, hit, recall, mrr in fmt(overall, n):
        print(f"{s:>8}  Recall@{TOP_K}={recall:.0%} ({hit}/{n})  MRR@{TOP_K}={mrr:.3f}")
    for t in TYPE_ORDER:
        sub = by_type.get(t)
        if not sub:
            continue
        m = sub["vector"]["n"]
        print(f"— {TYPE_LABEL.get(t, t)}（{m} 题）—")
        for s, hit, recall, mrr in fmt(sub, m):
            print(f"{s:>8}  Recall@{TOP_K}={recall:.0%} ({hit}/{m})  MRR@{TOP_K}={mrr:.3f}")
    print(f"报告已写入：{REPORT_FILE}")


if __name__ == "__main__":
    main()
