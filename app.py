from __future__ import annotations

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from src.tp_air_analysis import (
    build_legal_audit_report,
    build_trust_ranking,
    compute_region_timeseries,
    compute_system_year_metrics,
    data_quality_report,
    game_theory_payoff_for_row,
    mechanism_screening_for_year,
    probabilistic_risk_for_row,
    probability_screening_for_year,
    verify_region_quota_row,
    weighted_pollutant_model,
)
from src.tp_air_loader import load_cached_tables
from src.verification import load_scenarios, render_expert_note, verify_scenario

ROOT = Path(__file__).resolve().parent
SCENARIOS_PATH = ROOT / "data" / "control_scenarios.json"

st.set_page_config(
    page_title="Верификация модели квот выбросов",
    page_icon="🌿",
    layout="wide",
)

st.title("Anti-Greenwash Compliance")
st.caption("Платформа независимой верификации экологической отчетности и рисков манипуляции")

with st.expander("Коммерческий контур: SaaS + экспертный аудит", expanded=False):
    st.write("- Продукт: автоматическая верификация моделей/расчетов по выбросам.")
    st.write("- Диагностический аудит: 2-4 недели, юридически значимый отчет.")
    st.write("- Ценовой диапазон пилота: 600k-1.8M RUB за аудит.")
    st.write("- Подписка: квартальный мониторинг рисков, trust-score и anti-manipulation контроль.")

tab_real, tab_math, tab_synth, tab_manifest = st.tabs(
    ["Реальные данные 2-ТП", "Математика", "Контрольные сценарии", "Манифест"]
)

with tab_real:
    with st.spinner("Загрузка и агрегация CSV (кэш)..."):
        tables = load_cached_tables()
    source_mode = "real"
    if "__source" in tables and not tables["__source"].empty:
        source_mode = str(tables["__source"]["mode"].iloc[0])
    quota_df = tables["region_quota"]
    pollutant_df = tables["region_pollutants"]
    mo_top_df = tables["mo_top"]

    if source_mode == "demo":
        st.warning(
            "Запущен demo-режим: локальные 2-ТП CSV не найдены. "
            "Для реальных расчетов задайте путь через переменную AGC_DATA_DIR "
            "или положите CSV в локальный каталог данных."
        )

    years = sorted(quota_df["year"].unique())
    year = st.selectbox("Год", years, index=len(years) - 1, key="year")
    year_df = quota_df[quota_df["year"] == year].sort_values("non_compliance_pdv_pct", ascending=False)
    system_df = compute_system_year_metrics(quota_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Регионов", year_df["region_name"].nunique())
    c2.metric("Ср. % несоблюдения ПДВ", f"{year_df['non_compliance_pdv_pct'].mean():.2f}")
    c3.metric("P90 % несоблюдения", f"{year_df['non_compliance_pdv_pct'].quantile(0.9):.2f}")
    c4.metric("Превышений > 0", f"{100.0 * (year_df['non_compliance_pdv_pct'] > 0).mean():.1f}%")

    st.subheader("Системная динамика по годам")
    year_melt = system_df.melt(
        id_vars=["year"],
        value_vars=["mean_pct", "median_pct", "p90_pct", "max_pct"],
        var_name="Метрика",
        value_name="N, %",
    )
    metric_name_map = {
        "mean_pct": "Mean",
        "median_pct": "Median",
        "p90_pct": "P90",
        "max_pct": "Max",
    }
    year_melt["Метрика"] = year_melt["Метрика"].map(metric_name_map)
    fig_year = px.line(
        year_melt,
        x="year",
        y="N, %",
        color="Метрика",
        markers=True,
        title="Динамика распределения несоблюдения ПДВ",
    )
    st.plotly_chart(fig_year, use_container_width=True)

    dist_col, deficit_col = st.columns(2)
    with dist_col:
        fig_hist = px.histogram(
            year_df,
            x="non_compliance_pdv_pct",
            nbins=25,
            title=f"Распределение N ПДВ по регионам ({year})",
            labels={"non_compliance_pdv_pct": "N ПДВ, %"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    with deficit_col:
        balance_df = year_df.copy()
        balance_df["headroom_t"] = balance_df["quota_pdv_t"] - balance_df["emission_total_t"]
        balance_df["status"] = balance_df["headroom_t"].apply(
            lambda x: "Deficit (E > Q)" if x < 0 else "Reserve (Q >= E)"
        )
        fig_balance = px.bar(
            balance_df.nsmallest(20, "headroom_t"),
            x="region_name",
            y="headroom_t",
            color="status",
            title=f"Баланс квоты Q−E (т), наиболее рискованные регионы ({year})",
            labels={"region_name": "Регион", "headroom_t": "Q - E, т"},
        )
        fig_balance.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_balance, use_container_width=True)

    st.subheader(f"Топ регионов по % несоблюдения ПДВ ({year})")
    top_table = year_df.head(20)[
        [
            "region_name",
            "emission_total_t",
            "quota_pdv_t",
            "non_compliance_pdv_pct",
            "non_compliance_vsv_pct",
        ]
    ].rename(
        columns={
            "region_name": "Регион",
            "emission_total_t": "E, т",
            "quota_pdv_t": "Q ПДВ, т",
            "non_compliance_pdv_pct": "N ПДВ, %",
            "non_compliance_vsv_pct": "N ВСВ, %",
        }
    )
    fig_top = px.bar(top_table, x="Регион", y="N ПДВ, %", title="Top 20 регионов по N ПДВ")
    st.plotly_chart(fig_top, use_container_width=True)
    with st.expander("Показать таблицу Top 20", expanded=False):
        st.dataframe(top_table, use_container_width=True, hide_index=True)

    st.subheader("Верификация выбранного региона")
    regions = sorted(year_df["region_name"].unique())
    region = st.selectbox("Регион", regions, key="region")
    row = year_df[year_df["region_name"] == region].iloc[0]
    result = verify_region_quota_row(row)

    st.write(
        f"**{result.region_name}, {result.year}** — "
        f"E={result.emission_total_t:,.0f} т, Q={result.quota_pdv_t:,.0f} т, "
        f"N={result.non_compliance_pdv_pct:.2f}%"
    )
    for note in result.notes:
        st.write(f"- {note}")

    st.subheader("Теория вероятности: риск несоблюдения с учетом неопределенности")
    p1, p2, p3 = st.columns(3)
    sigma_e = p1.slider("sigma(E), доля", min_value=0.01, max_value=0.30, value=0.08, step=0.01)
    sigma_q = p2.slider("sigma(Q), доля", min_value=0.01, max_value=0.30, value=0.05, step=0.01)
    n_sim = p3.select_slider("Monte Carlo, симуляций", options=[1000, 2000, 3000, 5000], value=2000)

    prob = probabilistic_risk_for_row(row, sigma_e=sigma_e, sigma_q=sigma_q, n_sim=n_sim)
    pr1, pr2, pr3, pr4 = st.columns(4)
    pr1.metric("P(N > 0)", f"{100.0 * prob['p_non_compliance']:.1f}%")
    pr2.metric("P(N > 5%)", f"{100.0 * prob['p_above_5pct']:.1f}%")
    pr3.metric("VaR95(N)", f"{prob['var95_n_pct']:.2f}%")
    pr4.metric("CVaR95(N)", f"{prob['cvar95_n_pct']:.2f}%")

    prob_dist = pd.DataFrame({"N_sim_pct": prob["simulated_n_pct"]})
    fig_prob = px.histogram(
        prob_dist,
        x="N_sim_pct",
        nbins=40,
        title=f"Распределение N для {region} ({year})",
        labels={"N_sim_pct": "N, %"},
    )
    fig_prob.add_vline(x=float(row["non_compliance_pdv_pct"]), line_dash="dash", line_color="red")
    st.plotly_chart(fig_prob, use_container_width=True)

    prob_rank = probability_screening_for_year(year_df, sigma_e=sigma_e, sigma_q=sigma_q).head(15)
    with st.expander("Показать таблицу вероятностного скрининга", expanded=False):
        st.dataframe(
            prob_rank[
                ["region_name", "non_compliance_pdv_pct", "p_non_compliance", "p_above_5pct_proxy"]
            ].rename(
                columns={
                    "region_name": "Регион",
                    "non_compliance_pdv_pct": "N ПДВ, %",
                    "p_non_compliance": "P(N>0)",
                    "p_above_5pct_proxy": "P(N>5%) proxy",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Теория игр и механизм-дизайн: стимулы к манипуляции")
    g1, g2, g3, g4 = st.columns(4)
    audit_prob = g1.slider("Вероятность аудита p", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    fine_multiplier = g2.slider("Коэффициент штрафа F", min_value=0.50, max_value=5.00, value=2.00, step=0.10)
    benefit_per_ton = g3.slider(
        "Выгода сокрытия за 1 т (условн.)", min_value=0.50, max_value=5.00, value=1.00, step=0.10
    )
    concealment_cost_factor = g4.slider(
        "Издержки манипуляции c", min_value=0.00, max_value=0.90, value=0.20, step=0.05
    )

    game = game_theory_payoff_for_row(
        row,
        audit_prob=audit_prob,
        fine_multiplier=fine_multiplier,
        benefit_per_ton=benefit_per_ton,
        concealment_cost_factor=concealment_cost_factor,
    )
    gm1, gm2, gm3, gm4 = st.columns(4)
    gm1.metric("Оптимальная доля сокрытия", f"{100.0 * game['best_delta']:.1f}%")
    gm2.metric("Ожид. полезность (opt)", f"{game['best_utility']:.1f}")
    gm3.metric("N после манипуляции", f"{game['best_reported_n_pct']:.2f}%")
    gm4.metric("Сдерживание", "Да" if game["is_deterred"] else "Нет")

    st.write(
        f"Порог сдерживания: p >= {game['deterrence_audit_threshold']:.2f} "
        f"или F >= {game['deterrence_fine_threshold']:.2f}."
    )

    scenario_rows = []
    for name, p_val, f_val in [
        ("Current", audit_prob, fine_multiplier),
        ("Higher audit", min(0.95, audit_prob + 0.20), fine_multiplier),
        ("Higher fine", audit_prob, min(5.0, fine_multiplier + 1.0)),
        ("Combined", min(0.95, audit_prob + 0.20), min(5.0, fine_multiplier + 1.0)),
    ]:
        g_alt = game_theory_payoff_for_row(
            row,
            audit_prob=p_val,
            fine_multiplier=f_val,
            benefit_per_ton=benefit_per_ton,
            concealment_cost_factor=concealment_cost_factor,
        )
        scenario_rows.append(
            {
                "Scenario": name,
                "Audit p": p_val,
                "Fine F": f_val,
                "Best hide, %": 100.0 * g_alt["best_delta"],
                "U(opt)": g_alt["best_utility"],
            }
        )
    scenario_df = pd.DataFrame(scenario_rows)
    fig_mech = px.bar(
        scenario_df,
        x="Scenario",
        y="U(opt)",
        color="Scenario",
        title="Сравнение политик механизма сдерживания",
    )
    st.plotly_chart(fig_mech, use_container_width=True)

    payoff_curve = game["payoff_curve"]
    fig_utility = px.line(
        payoff_curve,
        x="delta_hide",
        y="utility",
        title="Функция полезности нарушителя U(delta)",
        labels={"delta_hide": "Доля сокрытия delta", "utility": "U"},
    )
    st.plotly_chart(fig_utility, use_container_width=True)

    fig_reported = px.line(
        payoff_curve,
        x="delta_hide",
        y="reported_n_pct",
        title="Как манипуляция занижает наблюдаемое N",
        labels={"delta_hide": "Доля сокрытия delta", "reported_n_pct": "N_reported, %"},
    )
    st.plotly_chart(fig_reported, use_container_width=True)

    mech_rank = mechanism_screening_for_year(
        year_df,
        audit_prob=audit_prob,
        fine_multiplier=fine_multiplier,
        benefit_per_ton=benefit_per_ton,
        concealment_cost_factor=concealment_cost_factor,
    ).head(15)
    with st.expander("Показать таблицу антиманипуляционного скрининга", expanded=False):
        st.dataframe(
            mech_rank[
                [
                    "region_name",
                    "non_compliance_pdv_pct",
                    "strategic_utility_full_hide",
                    "strategic_incentive",
                    "required_audit_prob",
                ]
            ].rename(
                columns={
                    "region_name": "Регион",
                    "non_compliance_pdv_pct": "N ПДВ, %",
                    "strategic_utility_full_hide": "U(delta=1)",
                    "strategic_incentive": "Стимул к манипуляции",
                    "required_audit_prob": "Требуемый p для сдерживания",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Рейтинг доверия к отчетности (Trust Score)")
    trust_df = build_trust_ranking(
        year_df,
        sigma_e=sigma_e,
        sigma_q=sigma_q,
        audit_prob=audit_prob,
        fine_multiplier=fine_multiplier,
        benefit_per_ton=benefit_per_ton,
        concealment_cost_factor=concealment_cost_factor,
    )
    trust_row = trust_df[trust_df["region_name"] == region].iloc[0]

    def recommend_action(trust_score: float, p_non_compliance: float, strategic_utility: float) -> str:
        if trust_score < 35 or (p_non_compliance > 0.75 and strategic_utility > 100):
            return "URGENT AUDIT"
        if trust_score < 50 or p_non_compliance > 0.60:
            return "TARGETED AUDIT"
        if trust_score < 70 or p_non_compliance > 0.40:
            return "REQUEST CLARIFICATION"
        return "ROUTINE MONITORING"

    recommendation = recommend_action(
        float(trust_row["trust_score"]),
        float(trust_row["p_non_compliance"]),
        float(trust_row["strategic_utility_full_hide"]),
    )

    st.subheader("Executive Summary")
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Trust Score", f"{trust_row['trust_score']:.1f}/100")
    e2.metric("Trust Grade", str(trust_row["trust_grade"]))
    e3.metric("P(N>0)", f"{100.0 * prob['p_non_compliance']:.1f}%")
    e4.metric("CVaR95", f"{prob['cvar95_n_pct']:.2f}%")
    e5.metric("Decision", recommendation)

    t1, t2, t3 = st.columns(3)
    t1.metric("Trust score региона", f"{trust_row['trust_score']:.1f}/100")
    t2.metric("Trust grade", str(trust_row["trust_grade"]))
    t3.metric("P(N>0)", f"{100.0 * trust_row['p_non_compliance']:.1f}%")

    st.subheader("Risk Matrix: вероятность x стимул манипуляции")
    risk_fig_df = trust_df.copy()
    risk_fig_df["risk_zone"] = "Low"
    risk_fig_df.loc[
        (risk_fig_df["p_non_compliance"] > 0.4) & (risk_fig_df["strategic_utility_full_hide"] <= 0),
        "risk_zone",
    ] = "Compliance uncertainty"
    risk_fig_df.loc[
        (risk_fig_df["p_non_compliance"] <= 0.4) & (risk_fig_df["strategic_utility_full_hide"] > 0),
        "risk_zone",
    ] = "Manipulation risk"
    risk_fig_df.loc[
        (risk_fig_df["p_non_compliance"] > 0.4) & (risk_fig_df["strategic_utility_full_hide"] > 0),
        "risk_zone",
    ] = "Critical audit priority"
    fig_matrix = px.scatter(
        risk_fig_df,
        x="p_non_compliance",
        y="strategic_utility_full_hide",
        color="risk_zone",
        hover_name="region_name",
        title="Матрица приоритизации аудита",
        labels={
            "p_non_compliance": "Вероятность несоблюдения P(N>0)",
            "strategic_utility_full_hide": "Стратегический стимул U(delta=1)",
        },
    )
    fig_matrix.add_vline(x=0.4, line_dash="dash", line_color="gray")
    fig_matrix.add_hline(y=0.0, line_dash="dash", line_color="gray")
    fig_matrix.add_trace(
        go.Scatter(
            x=[float(trust_row["p_non_compliance"])],
            y=[float(trust_row["strategic_utility_full_hide"])],
            mode="markers+text",
            text=["Выбранный регион"],
            textposition="top center",
            marker={"size": 14, "color": "black", "symbol": "x"},
            name="Выбранный регион",
        )
    )
    st.plotly_chart(fig_matrix, use_container_width=True)

    st.subheader("Декомпозиция Trust Score")
    risk_prob = float(trust_row["risk_prob"])
    risk_non = float(trust_row["risk_non_compliance"])
    risk_strat = float(trust_row["risk_strategic"])
    penalty_prob = 100.0 * 0.45 * risk_prob
    penalty_non = 100.0 * 0.35 * risk_non
    penalty_strat = 100.0 * 0.20 * risk_strat
    fig_waterfall = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "total"],
            x=["Base", "Prob risk", "Non-compliance", "Strategic risk", "Trust score"],
            y=[100.0, -penalty_prob, -penalty_non, -penalty_strat, 0.0],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        )
    )
    fig_waterfall.update_layout(title="Вклад факторов в итоговый Trust Score")
    st.plotly_chart(fig_waterfall, use_container_width=True)

    with st.expander("Audit Priority Ranking (Top 20)", expanded=False):
        ranking_df = trust_df.copy()
        ranking_df["Рекомендация"] = ranking_df.apply(
            lambda r: recommend_action(
                float(r["trust_score"]),
                float(r["p_non_compliance"]),
                float(r["strategic_utility_full_hide"]),
            ),
            axis=1,
        )
        st.dataframe(
            ranking_df.head(20)[
                [
                    "region_name",
                    "non_compliance_pdv_pct",
                    "p_non_compliance",
                    "strategic_utility_full_hide",
                    "trust_score",
                    "trust_grade",
                    "Рекомендация",
                ]
            ].rename(
                columns={
                    "region_name": "Регион",
                    "non_compliance_pdv_pct": "N ПДВ, %",
                    "p_non_compliance": "P(N>0)",
                    "strategic_utility_full_hide": "Страт. полезность",
                    "trust_score": "Trust score",
                    "trust_grade": "Grade",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    trend = compute_region_timeseries(quota_df, region)
    fig_region = go.Figure()
    fig_region.add_trace(
        go.Scatter(
            x=trend["year"],
            y=trend["emission_total_t"],
            mode="lines+markers",
            name="E, т",
        )
    )
    fig_region.add_trace(
        go.Scatter(
            x=trend["year"],
            y=trend["quota_pdv_t"],
            mode="lines+markers",
            name="Q ПДВ, т",
        )
    )
    fig_region.update_layout(title=f"Динамика E и Q: {region}", xaxis_title="Год", yaxis_title="Тонны")
    st.plotly_chart(fig_region, use_container_width=True)

    fig_region_n = px.line(
        trend,
        x="year",
        y="non_compliance_pdv_pct",
        markers=True,
        title=f"Динамика N ПДВ: {region}",
        labels={"non_compliance_pdv_pct": "N ПДВ, %"},
    )
    st.plotly_chart(fig_region_n, use_container_width=True)

    top_n = st.slider("Сколько веществ включать в поквещественную модель", 5, 30, 12, 1)
    model = weighted_pollutant_model(pollutant_df, quota_df, region, year, top_n=top_n)
    if "error" in model:
        st.warning(model["error"])
    else:
        st.info(f"{model['assumption']} Basis={model['share_basis']}.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Weighted N, %", f"{model['model_pct']:.2f}")
        m2.metric("Max N, %", f"{model['max_pct']:.2f}")
        m3.metric("Masking risk", f"{model['risk_level']} ({model['risk_top1_share_pct']:.1f}% top1)")

        method_table = model["method_table"]
        fig_methods = px.bar(
            method_table,
            x="Метод",
            y="N, %",
            color="Тип",
            title="Сравнение альтернативных индикаторов несоблюдения",
        )
        st.plotly_chart(fig_methods, use_container_width=True)
        st.dataframe(method_table, use_container_width=True, hide_index=True)

        uncertainty = model["uncertainty"]
        u1, u2, u3 = st.columns(3)
        u1.metric("Monte Carlo P05", f"{uncertainty['p05']:.2f}%")
        u2.metric("Monte Carlo P50", f"{uncertainty['p50']:.2f}%")
        u3.metric("Monte Carlo P95", f"{uncertainty['p95']:.2f}%")

        stress_table = model["stress_table"]
        y_col = "N, %"
        if abs(float(stress_table["N, %"].sum())) < 1e-9:
            y_col = "Utilization gap, %"
        fig_stress = px.line(
            stress_table,
            x="Сценарий",
            y=y_col,
            markers=True,
            title=f"Стресс-тест устойчивости модели ({y_col})",
        )
        st.plotly_chart(fig_stress, use_container_width=True)
        st.dataframe(stress_table, use_container_width=True, hide_index=True)

        st.dataframe(model["rows"], use_container_width=True, hide_index=True)

    st.subheader("Юридически значимый аудит-отчет")
    report_md = build_legal_audit_report(
        row=row,
        model_result=model,
        prob_result=prob,
        game_result=game,
        trust_row=trust_row,
    )
    st.download_button(
        "Скачать экспертное заключение (.md)",
        data=report_md,
        file_name=f"audit_report_{region}_{year}.md".replace(" ", "_"),
        mime="text/markdown",
    )
    with st.expander("Предпросмотр заключения", expanded=False):
        st.markdown(report_md)

    st.subheader("Качество данных и ограничения модели")
    for note in data_quality_report(quota_df, pollutant_df):
        st.write(f"- {note}")

    st.subheader("Топ МО по выбросам (2024)")
    with st.expander("Показать таблицу МО", expanded=False):
        st.dataframe(
            mo_top_df.rename(
                columns={
                    "region_name": "Регион",
                    "object_name": "МО",
                    "emission_t": "E, т",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

with tab_synth:
    scenarios = load_scenarios(SCENARIOS_PATH)
    results = [verify_scenario(s) for s in scenarios]
    passed = sum(1 for r in results if r.checks_passed)

    c1, c2, c3 = st.columns(3)
    c1.metric("Сценариев", len(results))
    c2.metric("PASS", passed)
    c3.metric("FAIL", len(results) - passed)

    summary_rows = [
        {
            "Сценарий": r.scenario_name,
            "Статус": "PASS" if r.checks_passed else "FAIL",
            "Модель, %": round(r.model_percent, 2),
            "Max-индикатор, %": round(r.alt_percent, 2),
        }
        for r in results
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    note_text = render_expert_note(results)
    st.download_button(
        "Скачать синтетическое заключение (.md)",
        data=note_text,
        file_name="expert_note_synthetic.md",
        mime="text/markdown",
    )

with tab_math:
    st.subheader("Формальная постановка модели")
    st.markdown("### 1) Базовый индикатор несоблюдения квоты")
    st.latex(r"n_i = \frac{\max(0, E_i - Q_i)}{Q_i}")
    st.latex(r"N_{\text{weighted}} = 100 \cdot \frac{\sum_{i=1}^{m} w_i n_i}{\sum_{i=1}^{m} w_i}")
    st.markdown(
        "- $E_i$ — фактический выброс по веществу, $Q_i$ — квота по веществу, "
        "$w_i$ — вес значимости."
    )

    st.markdown("### 2) Альтернативные индикаторы")
    st.latex(r"N_{\max} = 100 \cdot \max_i(n_i)")
    st.latex(r"N_{\mathrm{RMS}} = 100 \cdot \sqrt{\sum_{i=1}^{m} w_i n_i^2}")
    st.latex(r"N_{\mathrm{bal}} = 100 \cdot \frac{\sum_{i=1}^{m}\max(0,E_i-Q_i)}{\sum_{i=1}^{m}Q_i}")
    st.latex(r"N_{\mathrm{util}} = 100 \cdot \left(\frac{\sum_i E_i}{\sum_i Q_i} - 1\right)")

    st.markdown("### 3) Вероятностная модель неопределенности")
    st.latex(r"E_i^{(s)} = E_i \cdot \xi_i^{(s)}, \qquad Q_i^{(s)} = Q_i \cdot \zeta_i^{(s)}")
    st.latex(r"\xi_i^{(s)} \sim \mathrm{LogNormal}\!\left(-\frac{\sigma_E^2}{2},\sigma_E\right), \quad "
             r"\zeta_i^{(s)} \sim \mathrm{LogNormal}\!\left(-\frac{\sigma_Q^2}{2},\sigma_Q\right)")
    st.latex(r"N^{(s)} = 100 \cdot \frac{\max(0,E^{(s)}-Q^{(s)})}{Q^{(s)}}")
    st.latex(r"P(N>\tau) \approx \frac{1}{S}\sum_{s=1}^{S}\mathbf{1}[N^{(s)}>\tau]")

    st.markdown("### 4) Риск-метрики хвоста")
    st.latex(r"\mathrm{VaR}_{\alpha}(N)=\inf\{x: F_N(x)\ge \alpha\}")
    st.latex(r"\mathrm{CVaR}_{\alpha}(N)=\mathbb{E}[N \mid N \ge \mathrm{VaR}_{\alpha}(N)]")

    st.markdown("### 5) Теория игр: стимулы к манипуляции")
    st.latex(r"\delta \in [0,1] \quad \text{— доля скрытого превышения}")
    st.latex(
        r"U(\delta)=B\cdot \delta X - p_{\mathrm{audit}}\cdot F\cdot \delta X - Bc\delta^2 X,\quad "
        r"X=\max(0,E-Q)"
    )
    st.latex(r"\delta^\*=\arg\max_{\delta\in[0,1]} U(\delta)")
    st.latex(r"N_{\mathrm{reported}}=(1-\delta)\,N")
    st.latex(r"p_{\mathrm{audit}}^\*=\frac{B(1-c)}{F}")

    st.markdown("### 6) Trust Score")
    st.latex(
        r"\mathrm{Trust}=100\cdot\Big(1-0.45\,r_{\mathrm{prob}}-0.35\,r_{\mathrm{comp}}-0.20\,r_{\mathrm{strat}}\Big)"
    )
    st.markdown(
        "- $r_{prob}$ — вероятностный риск, $r_{comp}$ — риск несоблюдения, "
        "$r_{strat}$ — риск стратегической манипуляции."
    )

with tab_manifest:
    st.subheader("Манифест Anti-Greenwash Compliance")
    st.write(
        "Мы строим платформу взаимодействия науки и промышленности в области экологической отчетности: "
        "математическая строгость, инженерная применимость и готовность к защите результатов перед заказчиком."
    )
    st.markdown("### Принципы")
    st.write("- Научная строгость: прозрачные формулы, вероятностная оценка, стресс-тесты.")
    st.write("- Инженерная практичность: расчет на реальных 2-ТП данных и воспроизводимые пайплайны.")
    st.write("- Регуляторная применимость: юридически значимые отчеты и трассируемые допущения.")
    st.write("- Антиманипуляционный дизайн: метрики риска и механизмы сдерживания.")

    st.markdown("### Для кого")
    st.write("- Промышленные предприятия и инженерные команды.")
    st.write("- Научные организации и университетские центры компетенций.")
    st.write("- Регуляторные и экспертные структуры, принимающие решения.")

    st.markdown("### Какую проблему решаем")
    st.write(
        "Разрыв между академическими моделями и производственной отчетностью: "
        "платформа объединяет методическую корректность и прикладную верификацию в одном контуре."
    )

    b1, b2, b3 = st.columns(3)
    b1.metric("Диагностический аудит", "2-4 недели")
    b2.metric("Диапазон чека", "600k-1.8M RUB")
    b3.metric("Формат", "SaaS + Expert + Science")

    st.markdown("### Что получает клиент")
    st.write("- Риск несоблюдения: P(N>0), VaR/CVaR, стресс-сценарии.")
    st.write("- Антиманипуляционный контур: теория игр + механизм-дизайн.")
    st.write("- Trust-score по регионам/объектам с понятной шкалой A-E.")
    st.write("- Юридически значимый отчет: методика, допущения, риски, рекомендации.")

    st.markdown("### Тарифные пакеты (прототип)")
    packages = pd.DataFrame(
        [
            {"Пакет": "Diagnostic Audit", "Срок": "2-4 недели", "Стоимость": "600k-1.8M RUB", "Назначение": "Разовый аудит методики"},
            {"Пакет": "Quarterly Monitoring", "Срок": "Подписка", "Стоимость": "250k-900k RUB/мес", "Назначение": "Мониторинг рисков и trust-score"},
            {"Пакет": "Enterprise On-Prem", "Срок": "Годовой контракт", "Стоимость": "от 2M RUB/год", "Назначение": "Интеграция в контур заказчика"},
        ]
    )
    st.dataframe(packages, use_container_width=True, hide_index=True)
