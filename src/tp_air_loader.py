from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(r"d:\моё\экология")
CACHE_DIR = ROOT / "data" / "cache"

EMISSION_TOTAL_CODE = "R901000006"
EMISSION_SPECIFIC_CODE = "R901000007"
QUOTA_PDV_CODE = "R901000014"
QUOTA_VSV_CODE = "R901000015"

SENTINEL_VALUES = {9999999999.0}


def _resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return data_dir
    env_data_dir = os.getenv("AGC_DATA_DIR")
    if env_data_dir:
        return Path(env_data_dir)
    return DEFAULT_DATA_DIR


def _clean_values(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["indicator_value"] = pd.to_numeric(out["indicator_value"], errors="coerce")
    out = out[~out["indicator_value"].isin(SENTINEL_VALUES)]
    out = out[out["indicator_value"].notna()]
    return out


def _read_csv(path: Path, usecols: Iterable[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", encoding="utf-8", usecols=usecols, low_memory=False)


def build_region_quota_table(regions_csv: Path) -> pd.DataFrame:
    raw = _read_csv(regions_csv)
    raw = _clean_values(raw)
    raw = raw[
        (raw["object_level"] == "Регион")
        & (raw["respondent_type"] == "Всего")
    ]

    emissions_total = raw[
        (raw["indicator_code"] == EMISSION_TOTAL_CODE)
        & (raw["pollutant_name"] == "Всего")
    ]
    emissions_total = (
        emissions_total.groupby(["region_name", "year"], as_index=False)["indicator_value"]
        .sum()
        .rename(columns={"indicator_value": "emission_total_t"})
    )

    quota = raw[
        (raw["indicator_code"].isin([QUOTA_PDV_CODE, QUOTA_VSV_CODE]))
        & (raw["pollutant_name"] == "Всего")
        & (raw["okved"] == "Всего")
    ]
    quota = quota.pivot_table(
        index=["region_name", "year"],
        columns="indicator_code",
        values="indicator_value",
        aggfunc="sum",
    ).reset_index()
    quota = quota.rename(
        columns={
            QUOTA_PDV_CODE: "quota_pdv_t",
            QUOTA_VSV_CODE: "quota_vsv_t",
        }
    )

    merged = emissions_total.merge(quota, on=["region_name", "year"], how="inner")
    merged["non_compliance_pdv_pct"] = (
        100.0
        * (merged["emission_total_t"] - merged["quota_pdv_t"]).clip(lower=0)
        / merged["quota_pdv_t"]
    )
    merged["non_compliance_vsv_pct"] = (
        100.0
        * (merged["emission_total_t"] - merged["quota_vsv_t"]).clip(lower=0)
        / merged["quota_vsv_t"]
    )
    return merged.sort_values(["year", "non_compliance_pdv_pct"], ascending=[True, False])


def build_region_pollutant_table(regions_csv: Path, min_year: int = 2022) -> pd.DataFrame:
    raw = _read_csv(
        regions_csv,
        usecols=[
            "indicator_code",
            "pollutant_code",
            "pollutant_name",
            "respondent_type",
            "okved",
            "region_name",
            "object_level",
            "year",
            "indicator_value",
        ],
    )
    raw = _clean_values(raw)
    specific = raw[
        (raw["indicator_code"] == EMISSION_SPECIFIC_CODE)
        & (raw["object_level"] == "Регион")
        & (raw["respondent_type"] == "Всего")
        & (raw["okved"] == "Всего")
        & (raw["year"] >= min_year)
        & (raw["pollutant_code"].astype(str).str.isdigit())
    ]
    return (
        specific.groupby(["region_name", "year", "pollutant_code", "pollutant_name"], as_index=False)[
            "indicator_value"
        ]
        .sum()
        .rename(columns={"indicator_value": "emission_t"})
        .sort_values(["region_name", "year", "emission_t"], ascending=[True, True, False])
    )


def build_mo_top_table(mo_csv: Path, year: int = 2024, top_n: int = 200) -> pd.DataFrame:
    raw = _read_csv(
        mo_csv,
        usecols=[
            "indicator_code",
            "pollutant_name",
            "respondent_type",
            "okved",
            "region_name",
            "object_name",
            "object_level",
            "year",
            "indicator_value",
        ],
    )
    raw = _clean_values(raw)
    mo = raw[
        (raw["indicator_code"] == EMISSION_TOTAL_CODE)
        & (raw["object_level"] == "Муниципальное образование верхнего уровня")
        & (raw["respondent_type"] == "Всего")
        & (raw["okved"] == "Всего")
        & (raw["year"] == year)
        & (raw["pollutant_name"] == "Всего")
    ]
    if mo.empty:
        # Fallback for sources where total pollutant marker differs.
        mo = raw[
            (raw["indicator_code"] == EMISSION_TOTAL_CODE)
            & (raw["object_level"] == "Муниципальное образование верхнего уровня")
            & (raw["respondent_type"] == "Всего")
            & (raw["okved"] == "Всего")
            & (raw["year"] == year)
        ]
    return (
        mo.groupby(["region_name", "object_name", "year"], as_index=False)["indicator_value"]
        .sum()
        .rename(columns={"indicator_value": "emission_t"})
        .sort_values("emission_t", ascending=False)
        .head(top_n)
    )


def ensure_cache(
    data_dir: Path | None = None,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
) -> dict[str, Path]:
    resolved_data_dir = _resolve_data_dir(data_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    regions_csv = resolved_data_dir / "data_air_emissions_regions_147_v20250515.csv"
    mo_csv = resolved_data_dir / "data_air_emissions_mo_147_v20250515.csv"

    outputs = {
        "region_quota": cache_dir / "region_quota.parquet",
        "region_pollutants": cache_dir / "region_pollutants.parquet",
        "mo_top": cache_dir / "mo_top_2024.parquet",
    }

    if force or not outputs["region_quota"].exists():
        build_region_quota_table(regions_csv).to_parquet(outputs["region_quota"], index=False)

    if force or not outputs["region_pollutants"].exists():
        build_region_pollutant_table(regions_csv).to_parquet(outputs["region_pollutants"], index=False)

    if force or not outputs["mo_top"].exists():
        build_mo_top_table(mo_csv).to_parquet(outputs["mo_top"], index=False)

    return outputs


def _build_demo_tables() -> dict[str, pd.DataFrame]:
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    regions = ["Тюменская область", "ХМАО", "ЯНАО", "Татарстан", "Красноярский край"]
    region_rows = []
    for r_idx, region in enumerate(regions):
        for y_idx, year in enumerate(years):
            quota = 100000 + 8000 * r_idx + 1500 * y_idx
            emission = quota * (0.88 + 0.035 * ((r_idx + y_idx) % 5))
            vsv_quota = quota * 1.08
            region_rows.append(
                {
                    "region_name": region,
                    "year": year,
                    "emission_total_t": emission,
                    "quota_pdv_t": quota,
                    "quota_vsv_t": vsv_quota,
                    "non_compliance_pdv_pct": 100.0 * max(0.0, emission - quota) / quota,
                    "non_compliance_vsv_pct": 100.0 * max(0.0, emission - vsv_quota) / vsv_quota,
                }
            )

    pollutant_names = [
        ("301", "Оксиды азота"),
        ("302", "Диоксид серы"),
        ("303", "Оксид углерода"),
        ("304", "Метан"),
        ("305", "Летучие органические соединения"),
        ("306", "Взвешенные вещества"),
    ]
    pollutant_rows = []
    for r_idx, region in enumerate(regions):
        for y_idx, year in enumerate(years):
            for p_idx, (code, name) in enumerate(pollutant_names):
                emission = 5000 + 400 * r_idx + 300 * p_idx + 120 * y_idx
                pollutant_rows.append(
                    {
                        "region_name": region,
                        "year": year,
                        "pollutant_code": code,
                        "pollutant_name": name,
                        "emission_t": float(emission),
                    }
                )

    mo_rows = []
    for idx in range(1, 41):
        mo_rows.append(
            {
                "region_name": regions[idx % len(regions)],
                "object_name": f"МО-{idx:02d}",
                "year": 2024,
                "emission_t": float(25000 - idx * 320),
            }
        )

    return {
        "region_quota": pd.DataFrame(region_rows),
        "region_pollutants": pd.DataFrame(pollutant_rows),
        "mo_top": pd.DataFrame(mo_rows),
        "__source": pd.DataFrame({"mode": ["demo"]}),
    }


def load_cached_tables(cache_dir: Path = CACHE_DIR, data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    try:
        ensure_cache(cache_dir=cache_dir, data_dir=data_dir)
        tables = {
            "region_quota": pd.read_parquet(cache_dir / "region_quota.parquet"),
            "region_pollutants": pd.read_parquet(cache_dir / "region_pollutants.parquet"),
            "mo_top": pd.read_parquet(cache_dir / "mo_top_2024.parquet"),
            "__source": pd.DataFrame({"mode": ["real"]}),
        }
        return tables
    except Exception:
        # Cloud/demo fallback when local 2-TP files are unavailable.
        return _build_demo_tables()
