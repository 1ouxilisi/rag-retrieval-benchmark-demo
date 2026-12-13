# -*- coding: utf-8 -*-
"""Bootstrap confidence intervals for the 30-question retrieval benchmark.

The point estimates live in `retrieval_report.md`.  This script does not re-run
retrieval; it parses the per-question rank table and answers a different
question: *how much of this result is stable across resampling?*

Why: 30 questions is a small sample.  A bare "100% / 0.950" invites over-reading.
A 95% bootstrap CI makes the uncertainty explicit, and a paired bootstrap tells
you whether hybrid really beats vector or the difference is inside the noise.

Run: python bootstrap_ci.py
Out: results/STATISTICAL_CI.md
"""
from __future__ import annotations

import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORT = BASE / "retrieval_report.md"
OUT = BASE / "results" / "STATISTICAL_CI.md"
STRATEGIES = ["vector", "bm25", "hybrid"]
TYPE_ORDER = ["术语型", "口语改写型", "混合型"]
N_BOOT = 2000
SEED = 42
ROW_RE = re.compile(r"^\|\s*(\d+)\s*\|")


def parse_ranks() -> list[dict]:
    rows: list[dict] = []
    for line in REPORT.read_text(encoding="utf-8").splitlines():
        if not ROW_RE.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7:
            continue
        ranks = {}
        for strategy, cell in zip(STRATEGIES, cells[4:7], strict=True):
            m = re.fullmatch(r"#(\d+)", cell)
            ranks[strategy] = int(m.group(1)) if m else None
        rows.append({"id": int(cells[0]), "type": cells[1], "ranks": ranks})
    return rows


def recall(ranks: list[int | None]) -> float:
    return sum(r is not None for r in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def bootstrap_metric(ranks: list[int | None], metric, rng: random.Random):
    n = len(ranks)
    vals = []
    for _ in range(N_BOOT):
        sample = [ranks[rng.randrange(n)] for _ in range(n)]
        vals.append(metric(sample))
    return percentile(vals, 0.025), percentile(vals, 0.975)


def paired_diff(ranks_a: list[int | None], ranks_b: list[int | None], metric, rng: random.Random):
    """Bootstrap CI and two-sided p for metric(a) - metric(b), paired by question."""
    n = len(ranks_a)
    diffs = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        a = metric([ranks_a[i] for i in idx])
        b = metric([ranks_b[i] for i in idx])
        diffs.append(a - b)
    lo, hi = percentile(diffs, 0.025), percentile(diffs, 0.975)
    p_left = (sum(d <= 0 for d in diffs) + 1) / (N_BOOT + 1)
    p_right = (sum(d >= 0 for d in diffs) + 1) / (N_BOOT + 1)
    p = min(1.0, 2 * min(p_left, p_right))
    return sum(diffs) / len(diffs), lo, hi, p


def fmt_ci(point: float, lo: float, hi: float, pct: bool = False) -> str:
    if pct:
        return f"{point:.1%} [{lo:.1%}, {hi:.1%}]"
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> int:
    rows = parse_ranks()
    if len(rows) != 30:
        raise SystemExit(f"expected 30 rows, parsed {len(rows)}")
    rng = random.Random(SEED)

    lines = [
        "# 检索评测的统计不确定性（30 题，bootstrap 95% CI）",
        "",
        f"- 数据源：`retrieval_report.md` 的逐题排名表（{len(rows)} 题）",
        f"- 重采样：{N_BOOT} 次，percentile bootstrap，seed={SEED}",
        "- 指标：Recall@3（是否进 Top-3）、MRR@3（首个命中的倒数排名）",
        "- 这不是重新跑检索，而是回答“换一批同分布问题，排名会抖多少”。",
        "",
        "## 总体",
        "",
        "| 策略 | Recall@3（95% CI） | MRR@3（95% CI） |",
        "|---|---|---|",
    ]
    for s in STRATEGIES:
        ranks = [r["ranks"][s] for r in rows]
        rec = recall(ranks)
        m = mrr(ranks)
        rlo, rhi = bootstrap_metric(ranks, recall, rng)
        mlo, mhi = bootstrap_metric(ranks, mrr, rng)
        lines.append(f"| {s} | {fmt_ci(rec, rlo, rhi, True)} | {fmt_ci(m, mlo, mhi)} |")

    lines += [
        "",
        "## 分题型",
        "",
        "| 题型 | 策略 | n | Recall@3（95% CI） | MRR@3（95% CI） |",
        "|---|---|---:|---|---|",
    ]
    for t in TYPE_ORDER:
        subset = [r for r in rows if r["type"] == t]
        for s in STRATEGIES:
            ranks = [r["ranks"][s] for r in subset]
            rec = recall(ranks)
            m = mrr(ranks)
            rlo, rhi = bootstrap_metric(ranks, recall, rng)
            mlo, mhi = bootstrap_metric(ranks, mrr, rng)
            lines.append(
                f"| {t} | {s} | {len(subset)} | {fmt_ci(rec, rlo, rhi, True)} | "
                f"{fmt_ci(m, mlo, mhi)} |"
            )

    lines += [
        "",
        "## 配对差异（同一批题，bootstrap 差值）",
        "",
        "| 对比 | 指标 | 差值均值 | 95% CI | 双侧 p |",
        "|---|---|---:|---|---:|",
    ]
    comparisons = [("hybrid", "vector"), ("hybrid", "bm25")]
    for a, b in comparisons:
        ra = [r["ranks"][a] for r in rows]
        rb = [r["ranks"][b] for r in rows]
        for name, metric in [("Recall@3", recall), ("MRR@3", mrr)]:
            mean, lo, hi, p = paired_diff(ra, rb, metric, rng)
            lines.append(
                f"| {a} - {b} | {name} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} |"
            )

    lines += [
        "",
        "## 怎么读",
        "",
        "- **100% 不是“真实分布 100%”**：30 题全中时，bootstrap 的 Recall CI 会退化成 [100%, 100%]，"
        "因为重采样里没有失败样本；这恰恰说明样本已经饱和，不能再往上区分策略。",
        "- **MRR 的 CI 更值得看**：它反映“首个命中排第几”的抖动；CI 跨 0 的配对差异，不能对外说“显著更好”。",
        "- **分题型 n=10**：CI 会很宽，只能看方向，不能当稳定排序。",
        "- 结论仍以 `retrieval_report.md` 的点估计为主，本文只负责标注不确定性。",
        "",
        "> 复现：`python bootstrap_ci.py`（只依赖标准库）。",
        "",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
