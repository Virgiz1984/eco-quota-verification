from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PollutantInput:
    name: str
    emission_tpy: float
    quota_tpy: float
    weight: float


def _validate_row(row: PollutantInput) -> None:
    if row.quota_tpy <= 0:
        raise ValueError(f"Quota must be > 0 for '{row.name}'.")
    if row.weight <= 0:
        raise ValueError(f"Weight must be > 0 for '{row.name}'.")
    if row.emission_tpy < 0:
        raise ValueError(f"Emission must be >= 0 for '{row.name}'.")


def non_compliance_ratio(row: PollutantInput) -> float:
    _validate_row(row)
    exceedance = max(0.0, row.emission_tpy - row.quota_tpy)
    return exceedance / row.quota_tpy


def model_non_compliance_percent(inputs: List[PollutantInput]) -> float:
    if not inputs:
        raise ValueError("At least one pollutant is required.")

    weighted_sum = 0.0
    total_weight = 0.0

    for row in inputs:
        ratio = non_compliance_ratio(row)
        weighted_sum += row.weight * ratio
        total_weight += row.weight

    if total_weight <= 0:
        raise ValueError("Total weight must be > 0.")

    return 100.0 * weighted_sum / total_weight


def alternative_max_violation_percent(inputs: List[PollutantInput]) -> float:
    if not inputs:
        raise ValueError("At least one pollutant is required.")
    return 100.0 * max(non_compliance_ratio(row) for row in inputs)


def serialize_rows(inputs: List[PollutantInput]) -> List[Dict[str, float | str]]:
    output: List[Dict[str, float | str]] = []
    for row in inputs:
        output.append(
            {
                "name": row.name,
                "emission_tpy": row.emission_tpy,
                "quota_tpy": row.quota_tpy,
                "weight": row.weight,
                "non_compliance_ratio": non_compliance_ratio(row),
            }
        )
    return output
