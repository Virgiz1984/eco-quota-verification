from __future__ import annotations

from dataclasses import dataclass
from math import erf, log, sqrt

import numpy as np
import pandas as pd

from src.model import (
    PollutantInput,
    alternative_max_violation_percent,
    model_non_compliance_percent,
    non_compliance_ratio,
)


@dataclass
class RegionQuotaResult:
    region_name: str
    year: int
    emission_total_t: float
    quota_pdv_t: float
    non_compliance_pdv_pct: float
    checks_passed: bool
    notes: list[str]


def verify_region_quota_row(row: pd.Series) -> RegionQuotaResult:
    notes: list[str] = []
    checks_passed = True

    if row["quota_pdv_t"] <= 0:
        checks_passed = False
        notes.append("Квота ПДВ <= 0: показатель не определен.")

    if row["emission_total_t"] < 0:
        checks_passed = False
        notes.append("Отрицательный фактический выброс.")

    if pd.notna(row.get("quota_vsv_t")) and row["quota_vsv_t"] > 0:
        gap = row["non_compliance_pdv_pct"] - row["non_compliance_vsv_pct"]
        notes.append(f"Разница ПДВ vs ВСВ по % несоблюдения: {gap:.2f} п.п.")

    pct = float(row["non_compliance_pdv_pct"])
    if pct > 25:
        notes.append("HIGH: существенное превышение разрешенного выброса.")
    elif pct > 10:
        notes.append("MEDIUM: заметное превышение разрешенного выброса.")
    else:
        notes.append("LOW: критическое превышение не обнаружено.")

    return RegionQuotaResult(
        region_name=row["region_name"],
        year=int(row["year"]),
        emission_total_t=float(row["emission_total_t"]),
        quota_pdv_t=float(row["quota_pdv_t"]),
        non_compliance_pdv_pct=pct,
        checks_passed=checks_passed,
        notes=notes,
    )


def compute_system_year_metrics(quota_df: pd.DataFrame) -> pd.DataFrame:
    grouped = quota_df.groupby("year")["non_compliance_pdv_pct"]
    out = grouped.agg(
        mean_pct="mean",
        median_pct="median",
        max_pct="max",
        std_pct="std",
    ).reset_index()
    out["p90_pct"] = grouped.quantile(0.9).values
    out["share_non_zero_pct"] = (
        100.0 * quota_df["non_compliance_pdv_pct"].gt(0).groupby(quota_df["year"]).mean().values
    )
    return out.sort_values("year")


def compute_region_timeseries(quota_df: pd.DataFrame, region_name: str) -> pd.DataFrame:
    data = quota_df[quota_df["region_name"] == region_name].copy()
    if data.empty:
        return data
    data["headroom_t"] = data["quota_pdv_t"] - data["emission_total_t"]
    data["emission_to_quota_ratio"] = data["emission_total_t"] / data["quota_pdv_t"]
    return data.sort_values("year")


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def probabilistic_risk_for_row(
    row: pd.Series,
    sigma_e: float = 0.08,
    sigma_q: float = 0.05,
    n_sim: int = 2500,
    seed: int = 42,
) -> dict:
    emission = max(0.0, float(row["emission_total_t"]))
    quota = max(1e-6, float(row["quota_pdv_t"]))

    rng = np.random.default_rng(seed)
    e_mult = rng.lognormal(mean=-0.5 * sigma_e**2, sigma=sigma_e, size=n_sim)
    q_mult = rng.lognormal(mean=-0.5 * sigma_q**2, sigma=sigma_q, size=n_sim)
    e_sim = emission * e_mult
    q_sim = quota * q_mult
    n_sim_pct = 100.0 * np.maximum(0.0, e_sim - q_sim) / q_sim

    var95 = float(np.quantile(n_sim_pct, 0.95))
    tail = n_sim_pct[n_sim_pct >= var95]
    cvar95 = float(tail.mean()) if tail.size else var95

    mu = log(emission / quota)
    sigma = max(1e-9, sqrt(sigma_e**2 + sigma_q**2))
    p_analytic = _normal_cdf(mu / sigma)

    return {
        "p_non_compliance": float(np.mean(n_sim_pct > 0)),
        "p_above_5pct": float(np.mean(n_sim_pct > 5)),
        "p_above_10pct": float(np.mean(n_sim_pct > 10)),
        "expected_n_pct": float(n_sim_pct.mean()),
        "std_n_pct": float(n_sim_pct.std()),
        "var95_n_pct": var95,
        "cvar95_n_pct": cvar95,
        "analytic_p_non_compliance": p_analytic,
        "simulated_n_pct": n_sim_pct,
    }


def probability_screening_for_year(
    year_df: pd.DataFrame,
    sigma_e: float = 0.08,
    sigma_q: float = 0.05,
) -> pd.DataFrame:
    sigma = max(1e-9, sqrt(sigma_e**2 + sigma_q**2))
    data = year_df.copy()
    ratio = np.maximum(1e-9, data["emission_total_t"].to_numpy()) / np.maximum(
        1e-9, data["quota_pdv_t"].to_numpy()
    )
    mu = np.log(ratio)
    p = np.array([_normal_cdf(float(m / sigma)) for m in mu], dtype=float)
    data["p_non_compliance"] = p
    data["p_above_5pct_proxy"] = np.clip(p * (data["non_compliance_pdv_pct"] / 5.0), 0.0, 1.0)
    return data.sort_values("p_non_compliance", ascending=False)


def game_theory_payoff_for_row(
    row: pd.Series,
    audit_prob: float = 0.25,
    fine_multiplier: float = 2.0,
    benefit_per_ton: float = 1.0,
    concealment_cost_factor: float = 0.2,
) -> dict:
    emission = max(0.0, float(row["emission_total_t"]))
    quota = max(1e-6, float(row["quota_pdv_t"]))
    exceedance = max(0.0, emission - quota)
    base_n = 100.0 * exceedance / quota

    delta = np.linspace(0.0, 1.0, 101)
    hidden_t = delta * exceedance
    gain = benefit_per_ton * hidden_t
    expected_fine = audit_prob * fine_multiplier * hidden_t
    concealment_cost = benefit_per_ton * concealment_cost_factor * (delta**2) * exceedance
    utility = gain - expected_fine - concealment_cost
    reported_n = (1.0 - delta) * base_n

    best_idx = int(np.argmax(utility))
    best_delta = float(delta[best_idx])
    best_utility = float(utility[best_idx])
    best_hidden_t = float(hidden_t[best_idx])
    best_reported_n = float(reported_n[best_idx])

    deterrence_audit_threshold = (
        max(0.0, benefit_per_ton * (1.0 - concealment_cost_factor)) / max(fine_multiplier, 1e-9)
    )
    deterrence_fine_threshold = (
        max(0.0, benefit_per_ton * (1.0 - concealment_cost_factor)) / max(audit_prob, 1e-9)
    )
    deterred = audit_prob >= deterrence_audit_threshold

    payoff_curve = pd.DataFrame(
        {
            "delta_hide": delta,
            "hidden_t": hidden_t,
            "utility": utility,
            "reported_n_pct": reported_n,
        }
    )

    return {
        "base_n_pct": base_n,
        "exceedance_t": exceedance,
        "best_delta": best_delta,
        "best_hidden_t": best_hidden_t,
        "best_utility": best_utility,
        "best_reported_n_pct": best_reported_n,
        "deterrence_audit_threshold": deterrence_audit_threshold,
        "deterrence_fine_threshold": deterrence_fine_threshold,
        "is_deterred": deterred,
        "audit_prob": audit_prob,
        "fine_multiplier": fine_multiplier,
        "benefit_per_ton": benefit_per_ton,
        "concealment_cost_factor": concealment_cost_factor,
        "payoff_curve": payoff_curve,
    }


def mechanism_screening_for_year(
    year_df: pd.DataFrame,
    audit_prob: float = 0.25,
    fine_multiplier: float = 2.0,
    benefit_per_ton: float = 1.0,
    concealment_cost_factor: float = 0.2,
) -> pd.DataFrame:
    data = year_df.copy()
    exceed = np.maximum(0.0, data["emission_total_t"] - data["quota_pdv_t"])
    utility_full_hide = (
        benefit_per_ton * exceed
        - audit_prob * fine_multiplier * exceed
        - benefit_per_ton * concealment_cost_factor * exceed
    )
    data["strategic_utility_full_hide"] = utility_full_hide
    data["strategic_incentive"] = data["strategic_utility_full_hide"] > 0
    data["required_audit_prob"] = (
        max(0.0, benefit_per_ton * (1.0 - concealment_cost_factor)) / max(fine_multiplier, 1e-9)
    )
    return data.sort_values("strategic_utility_full_hide", ascending=False)


def build_trust_ranking(
    year_df: pd.DataFrame,
    sigma_e: float = 0.08,
    sigma_q: float = 0.05,
    audit_prob: float = 0.25,
    fine_multiplier: float = 2.0,
    benefit_per_ton: float = 1.0,
    concealment_cost_factor: float = 0.2,
) -> pd.DataFrame:
    prob_df = probability_screening_for_year(year_df, sigma_e=sigma_e, sigma_q=sigma_q)[
        ["region_name", "year", "p_non_compliance"]
    ]
    mech_df = mechanism_screening_for_year(
        year_df,
        audit_prob=audit_prob,
        fine_multiplier=fine_multiplier,
        benefit_per_ton=benefit_per_ton,
        concealment_cost_factor=concealment_cost_factor,
    )[["region_name", "year", "strategic_utility_full_hide", "strategic_incentive"]]

    merged = (
        year_df[["region_name", "year", "non_compliance_pdv_pct"]]
        .merge(prob_df, on=["region_name", "year"], how="left")
        .merge(mech_df, on=["region_name", "year"], how="left")
    )

    merged["risk_prob"] = merged["p_non_compliance"].clip(lower=0.0, upper=1.0)
    merged["risk_non_compliance"] = (merged["non_compliance_pdv_pct"] / 20.0).clip(lower=0.0, upper=1.0)
    util = merged["strategic_utility_full_hide"].fillna(0.0)
    merged["risk_strategic"] = (1.0 - np.exp(-np.maximum(0.0, util) / 1000.0)).clip(0.0, 1.0)
    merged["trust_score"] = 100.0 * (
        1.0
        - 0.45 * merged["risk_prob"]
        - 0.35 * merged["risk_non_compliance"]
        - 0.20 * merged["risk_strategic"]
    )
    merged["trust_score"] = merged["trust_score"].clip(lower=0.0, upper=100.0)

    def _grade(score: float) -> str:
        if score >= 80:
            return "A"
        if score >= 65:
            return "B"
        if score >= 50:
            return "C"
        if score >= 35:
            return "D"
        return "E"

    merged["trust_grade"] = merged["trust_score"].apply(_grade)
    return merged.sort_values("trust_score", ascending=False).reset_index(drop=True)


def build_legal_audit_report(
    row: pd.Series,
    model_result: dict,
    prob_result: dict,
    game_result: dict,
    trust_row: pd.Series,
) -> str:
    region = str(row["region_name"])
    year = int(row["year"])
    emission = float(row["emission_total_t"])
    quota = float(row["quota_pdv_t"])
    non_compliance = float(row["non_compliance_pdv_pct"])

    model_text = "Поквещественный блок отсутствует из-за недостатка данных."
    if "error" not in model_result:
        model_text = (
            f"- Weighted mean: {model_result['model_pct']:.2f}%\n"
            f"- Max violation: {model_result['max_pct']:.2f}%\n"
            f"- Risk masking: {model_result['risk_level']} "
            f"(top1={model_result['risk_top1_share_pct']:.1f}%)\n"
            f"- Допущение: {model_result['assumption']}"
        )

    deterrence_text = "механизм сдерживания недостаточен"
    if game_result["is_deterred"]:
        deterrence_text = "механизм сдерживания достаточен"

    lines = [
        "# Экспертное заключение по верификации модели",
        "",
        "## 1. Предмет и правовой контекст",
        (
            "Настоящий документ подготовлен как независимая математико-аналитическая верификация "
            "расчета процента несоблюдения квот выбросов для целей регуляторного и корпоративного контроля."
        ),
        "",
        "## 2. Исходные данные",
        f"- Территория: {region}",
        f"- Год: {year}",
        "- Источник: статистическая отчетность 2-ТП (воздух), обработанный открытый контур данных.",
        f"- Фактический выброс E: {emission:,.2f} т",
        f"- Разрешенный выброс Q (ПДВ): {quota:,.2f} т",
        "",
        "## 3. Методика расчета",
        "- Базовый показатель: N = 100 * max(0, E - Q) / Q.",
        "- Вероятностный блок: стохастическое моделирование неопределенности E и Q (Monte Carlo).",
        "- Антиманипуляционный блок: модель стимулов (теория игр) и порогов сдерживания (механизм-дизайн).",
        "",
        "## 4. Результаты верификации",
        f"- Точечная оценка N: {non_compliance:.2f}%",
        f"- Вероятность несоблюдения P(N>0): {100.0 * prob_result['p_non_compliance']:.1f}%",
        f"- Вероятность существенного несоблюдения P(N>5%): {100.0 * prob_result['p_above_5pct']:.1f}%",
        f"- VaR95: {prob_result['var95_n_pct']:.2f}%, CVaR95: {prob_result['cvar95_n_pct']:.2f}%",
        f"- Игровая модель: оптимальная доля сокрытия = {100.0 * game_result['best_delta']:.1f}%, "
        f"ожидаемая полезность = {game_result['best_utility']:.2f}",
        (
            f"- Механизм-дизайн: {deterrence_text}; "
            f"необходимый порог аудита p* >= {game_result['deterrence_audit_threshold']:.2f}, "
            f"либо штраф F* >= {game_result['deterrence_fine_threshold']:.2f}"
        ),
        (
            f"- Рейтинг доверия к отчетности: {trust_row['trust_score']:.1f}/100 "
            f"(grade {trust_row['trust_grade']})"
        ),
        "",
        "### 4.1 Поквещественный анализ",
        model_text,
        "",
        "## 5. Выявленные риски",
        "- Риск недооценки несоблюдения при агрегировании.",
        "- Риск стратегической корректировки отчетности при недостаточном контроле.",
        "- Риск ложной интерпретации при игнорировании неопределенности измерений.",
        "",
        "## 6. Рекомендации",
        "- Использовать вероятностные метрики вместе с точечной оценкой N.",
        "- Закрепить пороговые правила аудита: повышать p_audit для субъектов с низким trust-score.",
        "- Ввести обязательный dual-indicator контроль: Weighted + Max violation.",
        "- Формировать квартальный регрессионный пакет контрольных сценариев.",
        "",
        "## 7. Юридическая значимость и ограничения",
        (
            "Документ содержит формализованную, воспроизводимую методику, допущения, расчетные результаты "
            "и рекомендации, пригодные для экспертной защиты. Итоговые регуляторные решения принимаются "
            "уполномоченным органом с учетом первичных данных и действующих нормативных актов."
        ),
    ]
    return "\n".join(lines)


def _build_inputs(
    region_emissions: pd.DataFrame,
    total_quota: float,
    quota_share_col: str = "quota_share",
) -> tuple[list[PollutantInput], pd.DataFrame]:
    emissions_sum = region_emissions["emission_t"].sum()
    rows = []
    inputs: list[PollutantInput] = []

    for _, item in region_emissions.iterrows():
        share = float(item["emission_t"] / emissions_sum) if emissions_sum > 0 else 0.0
        quota_share = float(item.get(quota_share_col, share))
        allocated_quota = total_quota * quota_share
        poll = PollutantInput(
            name=str(item["pollutant_name"]),
            emission_tpy=float(item["emission_t"]),
            quota_tpy=float(allocated_quota),
            weight=share,
        )
        ratio = non_compliance_ratio(poll)
        exceedance_t = max(0.0, poll.emission_tpy - poll.quota_tpy)
        inputs.append(poll)
        rows.append(
            {
                "Вещество": poll.name,
                "E, т": poll.emission_tpy,
                "Q (пропорц.), т": poll.quota_tpy,
                "w": share,
                "quota_share": quota_share,
                "n_i, %": 100.0 * ratio,
                "Превышение, т": exceedance_t,
            }
        )
    return inputs, pd.DataFrame(rows)


def _method_comparison(inputs: list[PollutantInput]) -> pd.DataFrame:
    weights = np.array([x.weight for x in inputs], dtype=float)
    ratios = np.array([non_compliance_ratio(x) for x in inputs], dtype=float)
    quota = np.array([x.quota_tpy for x in inputs], dtype=float)
    emission = np.array([x.emission_tpy for x in inputs], dtype=float)
    exceed = np.maximum(0.0, emission - quota)

    weighted_mean = model_non_compliance_percent(inputs)
    weighted_rms = 100.0 * float(np.sqrt(np.sum(weights * ratios**2)))
    max_pct = alternative_max_violation_percent(inputs)
    exceedance_share = 100.0 * float(exceed.sum() / quota.sum())
    tail_q90 = 100.0 * float(np.quantile(ratios, 0.9))

    return pd.DataFrame(
        [
            {"Метод": "Weighted mean", "N, %": weighted_mean, "Тип": "Базовый"},
            {"Метод": "Weighted RMS", "N, %": weighted_rms, "Тип": "Чувствительный к хвостам"},
            {"Метод": "Max violation", "N, %": max_pct, "Тип": "Консервативный"},
            {"Метод": "Total exceedance / quota", "N, %": exceedance_share, "Тип": "Балансовый"},
            {"Метод": "q90(n_i)", "N, %": tail_q90, "Тип": "Робастный"},
            {
                "Метод": "Utilization gap (E/Q-1)",
                "N, %": 100.0 * float(emission.sum() / quota.sum() - 1.0),
                "Тип": "Непороговый",
            },
        ]
    )


def _uncertainty_band(
    inputs: list[PollutantInput],
    n_sim: int = 1000,
    emission_sigma: float = 0.08,
    quota_sigma: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_sim):
        sim_inputs: list[PollutantInput] = []
        for row in inputs:
            e_noise = float(rng.normal(1.0, emission_sigma))
            q_noise = float(rng.normal(1.0, quota_sigma))
            e_val = max(0.0, row.emission_tpy * e_noise)
            q_val = max(1e-6, row.quota_tpy * q_noise)
            sim_inputs.append(
                PollutantInput(
                    name=row.name,
                    emission_tpy=e_val,
                    quota_tpy=q_val,
                    weight=row.weight,
                )
            )
        values.append(model_non_compliance_percent(sim_inputs))

    arr = np.array(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p05": float(np.quantile(arr, 0.05)),
        "p50": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
        "n_sim": float(n_sim),
    }


def _stress_tests(inputs: list[PollutantInput]) -> pd.DataFrame:
    def _apply_scale(e_scale: float, q_scale: float) -> tuple[float, float]:
        scenario_inputs = [
            PollutantInput(
                name=x.name,
                emission_tpy=x.emission_tpy * e_scale,
                quota_tpy=max(1e-6, x.quota_tpy * q_scale),
                weight=x.weight,
            )
            for x in inputs
        ]
        n_clipped = model_non_compliance_percent(scenario_inputs)
        total_e = sum(x.emission_tpy for x in scenario_inputs)
        total_q = sum(x.quota_tpy for x in scenario_inputs)
        utilization_gap = 100.0 * (total_e / total_q - 1.0)
        return n_clipped, utilization_gap

    scenarios = [
        ("Base", 1.00, 1.00),
        ("E +5%", 1.05, 1.00),
        ("E +10%", 1.10, 1.00),
        ("Q -5%", 1.00, 0.95),
        ("Q -10%", 1.00, 0.90),
        ("Stress (E+10%, Q-10%)", 1.10, 0.90),
    ]

    rows = []
    for name, e_scale, q_scale in scenarios:
        n_clipped, utilization_gap = _apply_scale(e_scale, q_scale)
        rows.append(
            {
                "Сценарий": name,
                "N, %": n_clipped,
                "Utilization gap, %": utilization_gap,
            }
        )
    return pd.DataFrame(rows)


def weighted_pollutant_model(
    pollutant_df: pd.DataFrame,
    quota_df: pd.DataFrame,
    region_name: str,
    year: int,
    top_n: int = 12,
) -> dict:
    region_emissions_all = pollutant_df[
        (pollutant_df["region_name"] == region_name) & (pollutant_df["year"] == year)
    ].copy()
    quota_row = quota_df[(quota_df["region_name"] == region_name) & (quota_df["year"] == year)]
    if region_emissions_all.empty or quota_row.empty:
        return {"error": "Нет данных для выбранного региона и года."}

    total_emission = float(region_emissions_all["emission_t"].sum())
    total_quota = float(quota_row.iloc[0]["quota_pdv_t"])

    if total_emission <= 0 or total_quota <= 0:
        return {"error": "Нулевые суммарные выбросы или квота."}

    prev_year_df = pollutant_df[
        (pollutant_df["region_name"] == region_name) & (pollutant_df["year"] == (year - 1))
    ][["pollutant_code", "emission_t"]].rename(columns={"emission_t": "emission_prev_t"})
    working = region_emissions_all.merge(prev_year_df, on="pollutant_code", how="left")
    working["emission_prev_t"] = working["emission_prev_t"].fillna(0.0)
    working = working[working["emission_t"] > 0].copy()

    prev_sum = float(working["emission_prev_t"].sum())
    cur_sum = float(working["emission_t"].sum())
    if prev_sum > 0:
        working["quota_share"] = working["emission_prev_t"] / prev_sum
        share_basis = "previous_year"
    else:
        working["quota_share"] = working["emission_t"] / cur_sum
        share_basis = "current_year_fallback"

    eps = 1e-6
    working["quota_share"] = working["quota_share"].clip(lower=eps)
    working["quota_share"] = working["quota_share"] / working["quota_share"].sum()

    inputs, pollutant_table = _build_inputs(working, total_quota, quota_share_col="quota_share")
    method_table = _method_comparison(inputs)
    uncertainty = _uncertainty_band(inputs)
    stress_table = _stress_tests(inputs)

    exceedance = pollutant_table["Превышение, т"].to_numpy(dtype=float)
    exceedance_sum = float(exceedance.sum())
    if exceedance_sum > 0:
        shares = exceedance / exceedance_sum
        hhi = float(np.sum(shares**2))
        top1_share = float(100.0 * shares.max())
    else:
        hhi = 0.0
        top1_share = 0.0

    if top1_share > 60:
        masking_risk = "HIGH"
    elif top1_share > 35:
        masking_risk = "MEDIUM"
    else:
        masking_risk = "LOW"

    return {
        "rows": pollutant_table.sort_values("Превышение, т", ascending=False).head(top_n),
        "method_table": method_table.sort_values("N, %", ascending=False),
        "stress_table": stress_table,
        "uncertainty": uncertainty,
        "risk_hhi": hhi,
        "risk_top1_share_pct": top1_share,
        "risk_level": masking_risk,
        "share_basis": share_basis,
        "model_pct": float(method_table.loc[method_table["Метод"] == "Weighted mean", "N, %"].iloc[0]),
        "max_pct": float(method_table.loc[method_table["Метод"] == "Max violation", "N, %"].iloc[0]),
        "assumption": (
            "Поквещественная квота отсутствует в открытых 2-ТП; "
            "Q_total распределяется по структуре прошлого года (или текущего как fallback), "
            "что позволяет выявлять структурные сдвиги и локальные превышения."
        ),
    }


def data_quality_report(quota_df: pd.DataFrame, pollutant_df: pd.DataFrame) -> list[str]:
    notes = []
    years = sorted(quota_df["year"].unique())
    high = quota_df[quota_df["non_compliance_pdv_pct"] > 10]
    notes.append(f"Период с расчетом E vs Q в кэше: {years[0]}-{years[-1]} ({len(years)} лет).")
    notes.append(
        f"Регионов с несоблюдением ПДВ > 10%: {high['region_name'].nunique()} "
        f"(наблюдений: {len(high)})."
    )
    notes.append(
        "R901000014/R901000015 в открытом контуре доступны только для pollutant='Всего'; "
        "поквещественный расчет требует допущения или первичной отчетности."
    )
    notes.append(
        f"R901000007 (поквещественные выбросы): {pollutant_df['pollutant_name'].nunique()} веществ, "
        f"{len(pollutant_df):,} наблюдений."
    )
    return notes
