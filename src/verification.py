from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from src.model import (
    PollutantInput,
    alternative_max_violation_percent,
    model_non_compliance_percent,
)


@dataclass
class VerificationResult:
    scenario_name: str
    model_percent: float
    alt_percent: float
    checks_passed: bool
    notes: List[str]


def load_scenarios(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("Scenario file must contain a non-empty list.")
    return data


def to_inputs(scenario: Dict) -> List[PollutantInput]:
    rows = []
    for item in scenario["pollutants"]:
        rows.append(
            PollutantInput(
                name=item["name"],
                emission_tpy=float(item["emission_tpy"]),
                quota_tpy=float(item["quota_tpy"]),
                weight=float(item["weight"]),
            )
        )
    return rows


def check_dimensional_consistency(scenario: Dict) -> List[str]:
    notes: List[str] = []
    for item in scenario["pollutants"]:
        unit_e = item.get("unit_emission", "tpy")
        unit_q = item.get("unit_quota", "tpy")
        if unit_e != unit_q:
            notes.append(
                f"Dimension mismatch for {item['name']}: "
                f"emission={unit_e}, quota={unit_q}"
            )
    return notes


def check_monotonicity(inputs: List[PollutantInput], seed: int = 7) -> bool:
    random.seed(seed)
    base = model_non_compliance_percent(inputs)
    for _ in range(30):
        idx = random.randint(0, len(inputs) - 1)
        bumped = list(inputs)
        row = bumped[idx]
        bumped[idx] = PollutantInput(
            name=row.name,
            emission_tpy=row.emission_tpy * 1.03,
            quota_tpy=row.quota_tpy,
            weight=row.weight,
        )
        new_value = model_non_compliance_percent(bumped)
        if new_value + 1e-9 < base:
            return False
    return True


def sensitivity_band(
    inputs: List[PollutantInput], pct: float = 0.05, seed: int = 11
) -> Dict[str, float]:
    random.seed(seed)
    base = model_non_compliance_percent(inputs)
    values = []
    for _ in range(200):
        varied = []
        for row in inputs:
            factor = 1.0 + random.uniform(-pct, pct)
            varied.append(
                PollutantInput(
                    name=row.name,
                    emission_tpy=row.emission_tpy * factor,
                    quota_tpy=row.quota_tpy,
                    weight=row.weight,
                )
            )
        values.append(model_non_compliance_percent(varied))
    return {"base": base, "min": min(values), "max": max(values)}


def manipulation_risk_indicator(inputs: List[PollutantInput]) -> str:
    weighted = model_non_compliance_percent(inputs)
    max_based = alternative_max_violation_percent(inputs)
    gap = max_based - weighted
    if gap > 25:
        return "HIGH: weighted aggregation may hide severe exceedance in one pollutant."
    if gap > 10:
        return "MEDIUM: moderate masking effect between weighted and max-based indicators."
    return "LOW: no major masking effect detected."


def verify_scenario(scenario: Dict) -> VerificationResult:
    inputs = to_inputs(scenario)
    notes = check_dimensional_consistency(scenario)
    checks_passed = True

    try:
        model_percent = model_non_compliance_percent(inputs)
        alt_percent = alternative_max_violation_percent(inputs)
    except ValueError as exc:
        return VerificationResult(
            scenario_name=scenario["name"],
            model_percent=float("nan"),
            alt_percent=float("nan"),
            checks_passed=False,
            notes=[f"Validation error: {exc}"],
        )

    mono_ok = check_monotonicity(inputs)
    if not mono_ok:
        checks_passed = False
        notes.append("Monotonicity test failed.")

    sens = sensitivity_band(inputs, pct=0.05)
    notes.append(
        "Sensitivity band (+/-5% emissions): "
        f"{sens['min']:.2f}% .. {sens['max']:.2f}% (base {sens['base']:.2f}%)."
    )
    notes.append("Manipulation risk: " + manipulation_risk_indicator(inputs))

    if check_dimensional_consistency(scenario):
        checks_passed = False

    return VerificationResult(
        scenario_name=scenario["name"],
        model_percent=model_percent,
        alt_percent=alt_percent,
        checks_passed=checks_passed,
        notes=notes,
    )


def render_expert_note(results: List[VerificationResult]) -> str:
    lines = []
    lines.append("# Экспертное заключение (черновик)")
    lines.append("")
    lines.append("## 1. Цель верификации")
    lines.append(
        "Проверка математической корректности модели расчета процента несоблюдения квот выбросов."
    )
    lines.append("")
    lines.append("## 2. Метод проверки")
    lines.append(
        "- Анализ размерностей и входных ограничений; "
        "инварианты корректности; тесты монотонности; анализ устойчивости."
    )
    lines.append(
        "- Сравнение с альтернативным агрегированием (максимальное нарушение по веществу)."
    )
    lines.append("")
    lines.append("## 3. Результаты по сценариям")
    lines.append("")
    for r in results:
        status = "PASS" if r.checks_passed else "FAIL"
        lines.append(f"### {r.scenario_name} — {status}")
        lines.append(f"- Модельный показатель: {r.model_percent:.2f}%")
        lines.append(f"- Альтернативный показатель (max): {r.alt_percent:.2f}%")
        for note in r.notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## 4. Итоговые рекомендации")
    lines.append(
        "- Зафиксировать единицы измерения для всех входов и блокировать смешение размерностей."
    )
    lines.append(
        "- Параллельно основному индикатору использовать индикатор max-нарушения как анти-манипуляционный контроль."
    )
    lines.append(
        "- Утвердить обязательный пакет контрольных сценариев для регрессионной проверки модели."
    )
    return "\n".join(lines)

