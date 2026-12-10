#!/usr/bin/env python3
"""Produce an auditable precision/power sensitivity report for Track C."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from math import comb, sqrt
from pathlib import Path
from typing import Any

from src.benchmark.track_c_dataset import TrackCDataset


Z_95 = 1.959963984540054
ROOT = Path(__file__).resolve().parents[3]


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def worst_case_wilson_half_width(n: int, z: float = Z_95) -> float:
    """Maximum Wilson 95% half-width, attained at an observed proportion of .5."""
    if n <= 0:
        raise ValueError("n must be positive")
    return z / (2 * sqrt(n + z * z))


def _binomial_pmf(k: int, n: int, p: float) -> float:
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def exact_two_sided_binomial_pvalue(k: int, n: int) -> float:
    """Probability-ordering exact p-value under Binomial(n, .5)."""
    if not 0 <= k <= n:
        raise ValueError("k must be in [0,n]")
    observed = _binomial_pmf(k, n, 0.5)
    return min(
        1.0,
        sum(
            _binomial_pmf(value, n, 0.5)
            for value in range(n + 1)
            if _binomial_pmf(value, n, 0.5) <= observed + 1e-15
        ),
    )


def exact_mcnemar_power(
    n_pairs: int,
    p_method_a_only: float,
    p_method_b_only: float,
    alpha: float = 0.05,
) -> float:
    """Exact unconditional power of the two-sided exact McNemar test.

    ``p_method_a_only`` is the probability that only A succeeds; the analogous
    B-only probability is defined symmetrically. Concordant pairs contain no
    information for McNemar's test.
    """
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if min(p_method_a_only, p_method_b_only) < 0:
        raise ValueError("discordance probabilities cannot be negative")
    discordance = p_method_a_only + p_method_b_only
    if not 0 < discordance <= 1:
        raise ValueError("discordance probabilities must sum to (0,1]")
    conditional_a = p_method_a_only / discordance
    result = 0.0
    for discordant_pairs in range(n_pairs + 1):
        p_discordant_count = _binomial_pmf(discordant_pairs, n_pairs, discordance)
        for a_only_count in range(discordant_pairs + 1):
            if exact_two_sided_binomial_pvalue(
                a_only_count, discordant_pairs
            ) <= alpha:
                result += p_discordant_count * _binomial_pmf(
                    a_only_count, discordant_pairs, conditional_a
                )
    return result


@dataclass(frozen=True)
class PowerScenario:
    name: str
    p_method_a_only: float
    p_method_b_only: float

    @property
    def paired_difference(self) -> float:
        return self.p_method_a_only - self.p_method_b_only


SCENARIOS = (
    PowerScenario("small", 0.20, 0.10),
    PowerScenario("moderate", 0.25, 0.05),
    PowerScenario("large", 0.35, 0.05),
)


def analyze(dataset: TrackCDataset, alpha: float = 0.05) -> dict[str, Any]:
    pilot = dataset.select(pools=("pilot",))
    test = dataset.select(pools=("test",))
    candidate_sizes = (30, 40, 60, 80)
    power = []
    for scenario in SCENARIOS:
        power.append(
            {
                **asdict(scenario),
                "paired_difference": scenario.paired_difference,
                "power_by_problem_count": {
                    str(n): exact_mcnemar_power(
                        n,
                        scenario.p_method_a_only,
                        scenario.p_method_b_only,
                        alpha,
                    )
                    for n in candidate_sizes
                },
            }
        )
    return {
        "schema_version": "equiceval-track-c-design-analysis-v1",
        "dataset": {
            "path": _portable_path(dataset.path),
            "sha256": dataset.file_sha256,
            "pilot_problems": len(pilot),
            "test_problems": len(test),
            "families": len({problem.family for problem in test}),
            "test_problems_per_family": len(test)
            // len({problem.family for problem in test}),
        },
        "independent_unit": "base problem",
        "alpha_two_sided": alpha,
        "precision": {
            str(n): {
                "worst_case_wilson_95ci_half_width": worst_case_wilson_half_width(n)
            }
            for n in candidate_sizes
        },
        "exact_paired_power_sensitivity": power,
        "decision": {
            "minimum_test_problems": 40,
            "basis": (
                "balanced coverage: 10 families x 4 independent test problems; "
                "power and precision are reported as sensitivity analyses"
            ),
            "not_claimed": (
                "40 is not a universal statistically sufficient threshold and is "
                "not prescribed by the Peering paper"
            ),
            "primary_analysis": (
                "paired comparisons at the base-problem level with family-stratified "
                "reporting and problem-clustered uncertainty"
            ),
        },
        "sources": [
            {
                "title": "Peering Inside the Black Box",
                "url": "https://arxiv.org/abs/2510.16943",
                "relevance": "uses four benchmark problems and six prompts; no power justification for 40",
            },
            {
                "title": "Exact sample size determination for binomial experiments",
                "url": "https://doi.org/10.1016/S0378-3758(97)00068-2",
                "relevance": "sample size should be tied to desired interval precision",
            },
            {
                "title": "Power calculations for generalized linear models in repeated measures",
                "url": "https://pubmed.ncbi.nlm.nih.gov/16982112/",
                "relevance": "supports simulation/sensitivity-based power for correlated repeated measurements",
            },
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    dataset = payload["dataset"]
    lines = [
        "# Căn cứ cỡ mẫu Track C",
        "",
        "## Kết luận",
        "",
        "Không có tài liệu nào quy định Track C bắt buộc phải có đúng 40 bài. "
        "Bài Peering dùng bốn bài toán và không công bố power analysis. Trong "
        "EquiCEval, 40 được khóa như một mức tối thiểu theo thiết kế cân bằng: "
        "10 họ × 4 bài test độc lập mỗi họ.",
        "",
        f"- Pilot: {dataset['pilot_problems']} bài, một bài validation mỗi họ.",
        f"- Full test: {dataset['test_problems']} bài, "
        f"{dataset['test_problems_per_family']} bài mỗi họ.",
        "- Đơn vị mẫu độc lập: bài gốc; các model, prompt và seed là phép đo lặp.",
        "- Không dùng 1.920 output như 1.920 quan sát độc lập.",
        "",
        "## Độ chính xác của một tỷ lệ ở mức bài gốc",
        "",
        "Biên nửa rộng nhất của khoảng Wilson 95% (trường hợp tỷ lệ gần 0,5):",
        "",
        "| Số bài | Biên nửa rộng lớn nhất |",
        "|---:|---:|",
    ]
    for n, values in payload["precision"].items():
        lines.append(
            f"| {n} | ±{100 * values['worst_case_wilson_95ci_half_width']:.1f} điểm % |"
        )
    lines += [
        "",
        "## Power cho so sánh ghép cặp",
        "",
        "Bảng dưới dùng exact McNemar hai phía, α=0,05. Các xác suất A-only và "
        "B-only là giả định nhạy cảm, không phải kết quả quan sát trước.",
        "",
        "| Kịch bản | A-only | B-only | Chênh lệch | n=30 | n=40 | n=60 | n=80 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in payload["exact_paired_power_sensitivity"]:
        values = scenario["power_by_problem_count"]
        lines.append(
            f"| {scenario['name']} | {scenario['p_method_a_only']:.2f} | "
            f"{scenario['p_method_b_only']:.2f} | "
            f"{scenario['paired_difference']:.2f} | "
            f"{values['30']:.1%} | {values['40']:.1%} | "
            f"{values['60']:.1%} | {values['80']:.1%} |"
        )
    lines += [
        "",
        "## Cách diễn giải được phép",
        "",
        "Bốn mươi bài cho độ phủ cân bằng 10 họ và có power tốt cho chênh lệch "
        "ghép cặp lớn; nó không đủ để bảo đảm phát hiện mọi chênh lệch nhỏ. Các "
        "kết quả theo từng họ (n=4) chỉ mang tính mô tả. Báo khoảng tin cậy theo "
        "bài gốc, phân tích độ nhạy leave-one-family-out và điều chỉnh so sánh "
        "nhiều lần. Nếu hiệu ứng pilot nhỏ hơn giả định, phải tăng số bài trước "
        "khi mở test hoặc hạ tuyên bố xuống mức thăm dò.",
        "",
        "## Nguồn",
        "",
    ]
    for source in payload["sources"]:
        lines.append(f"- [{source['title']}]({source['url']}): {source['relevance']}.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    for output in (args.json_output, args.report):
        if output.exists():
            parser.error(f"Output already exists: {output}")
    payload = analyze(TrackCDataset.load(args.dataset), args.alpha)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.report.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["decision"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
