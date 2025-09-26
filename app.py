import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import chi2

from delphi import delphi_confidence_intervals, delphi_weighted_means, kendall_w_with_ties
from mai import enforce_reciprocal, priority_vector_geomean, consistency_ratio
from utils import to_ndarray
from examples import load_example_delphi_variant_1, load_example_delphi_variant_15, load_example_ahp_task_2

st.set_page_config(page_title="СППР — Дельфи и МАИ", layout="wide")
st.title("СППР: Экспертные методы — Дельфи и МАИ (Web UI)")

method = st.sidebar.radio("Метод", ["Дельфи", "МАИ"])

# ------------------- ДЕЛЬФИ -------------------
if method == "Дельфи":
    st.header("Метод Дельфи")
    m = st.number_input("Количество проектов (m)", min_value=2, max_value=50, value=5)
    n = st.number_input("Количество экспертов (n)", min_value=2, max_value=100, value=10)
    alpha = st.number_input("Уровень значимости α для χ²", min_value=0.01, max_value=0.20, value=0.05, step=0.01)

    if "delphi_evals" not in st.session_state:
        evals0, self0 = load_example_delphi_variant_1()
        st.session_state.delphi_evals = pd.DataFrame(evals0, index=[f"O{i+1}" for i in range(evals0.shape[0])], columns=[f"E{j+1}" for j in range(evals0.shape[1])])
        st.session_state.delphi_self = pd.DataFrame([self0], index=["веса E"], columns=[f"E{j+1}" for j in range(self0.shape[0])])

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Заполнить примером (Вариант 1)"):
            evals0, self0 = load_example_delphi_variant_1()
            st.session_state.delphi_evals = pd.DataFrame(evals0, index=[f"O{i+1}" for i in range(evals0.shape[0])], columns=[f"E{j+1}" for j in range(evals0.shape[1])])
            st.session_state.delphi_self = pd.DataFrame([self0], index=["веса E"], columns=[f"E{j+1}" for j in range(self0.shape[0])])
    with col2:
        if st.button("Заполнить примером (Вариант 15)"):
            evals0, self0 = load_example_delphi_variant_15()
            st.session_state.delphi_evals = pd.DataFrame(evals0, index=[f"O{i+1}" for i in range(evals0.shape[0])], columns=[f"E{j+1}" for j in range(evals0.shape[1])])
            st.session_state.delphi_self = pd.DataFrame([self0], index=["веса E"], columns=[f"E{j+1}" for j in range(self0.shape[0])])

    st.subheader("Оценки экспертов (m×n)")
    evals_df = st.data_editor(st.session_state.delphi_evals, num_rows="dynamic", use_container_width=True)

    st.subheader("Самооценки/веса экспертов (1×n)")
    self_df = st.data_editor(st.session_state.delphi_self, num_rows=1, use_container_width=True)

    if st.button("Рассчитать (Дельфи)"):
        evals = to_ndarray(evals_df)
        self_scores = to_ndarray(self_df)[0, :]

        st.markdown("### Шаг 1. Средние оценки")
        mean_simple = evals.mean(axis=1)
        mean_weighted = delphi_weighted_means(evals, self_scores)
        out1 = pd.DataFrame({
            "Проект": [f"O{i+1}" for i in range(evals.shape[0])],
            "Средняя (простая)": mean_simple,
            "Средняя (взвешенная)": mean_weighted,
        }).set_index("Проект")
        st.dataframe(out1)

        st.markdown("### Шаг 2. Доверительные интервалы")
        ci_df = delphi_confidence_intervals(evals)
        st.dataframe(ci_df.set_index("Проект"))

        st.markdown("### Шаг 3. Ранги, коэффициент конкордации W и χ²")
        W, Tsum, ranks, R = kendall_w_with_ties(evals)
        df_ranks = pd.DataFrame(ranks, index=[f"O{i+1}" for i in range(evals.shape[0])], columns=[f"E{j+1}" for j in range(evals.shape[1])])
        df_ranks["Σ рангов"] = R
        st.dataframe(df_ranks)

        df_chi = evals.shape[0] - 1
        chi2_emp = evals.shape[1] * df_chi * W
        chi2_crit = chi2.ppf(1 - alpha, df_chi)
        if chi2_emp > chi2_crit:
            st.success("Оценки согласованы")
        else:
            st.warning("Оценки НЕ согласованы")

        st.markdown("### Шаг 4. Итоговое ранжирование")
        ranking = pd.DataFrame({
            "Проект": [f"O{i+1}" for i in range(evals.shape[0])],
            "Средняя (взвешенная)": mean_weighted,
        }).sort_values("Средняя (взвешенная)", ascending=False)
        st.dataframe(ranking.set_index("Проект"))

# ------------------- МАИ -------------------
else:
    st.header("Метод анализа иерархий (МАИ)")

    if "ahp_criteria_names" not in st.session_state:
        cn, an, A_c, A_alt = load_example_ahp_task_2()
        st.session_state.ahp_criteria_names = cn
        st.session_state.ahp_alt_names = an
        st.session_state.ahp_Ac = pd.DataFrame(A_c, index=cn, columns=cn)
        st.session_state.ahp_Amats = {k: pd.DataFrame(v, index=an, columns=an) for k, v in A_alt.items()}

    if st.button("Заполнить примером (Задание 2)"):
        cn, an, A_c, A_alt = load_example_ahp_task_2()
        st.session_state.ahp_criteria_names = cn
        st.session_state.ahp_alt_names = an
        st.session_state.ahp_Ac = pd.DataFrame(A_c, index=cn, columns=cn)
        st.session_state.ahp_Amats = {k: pd.DataFrame(v, index=an, columns=an) for k, v in A_alt.items()}

    st.subheader("Матрица попарных сравнений критериев")
    Ac_df = st.data_editor(st.session_state.ahp_Ac, use_container_width=True)

    st.subheader("Матрицы попарных сравнений альтернатив")
    Amats_dfs = {}
    for k in st.session_state.ahp_Amats.keys():
        with st.expander(f"Критерий: {k}"):
            Amats_dfs[k] = st.data_editor(st.session_state.ahp_Amats[k], use_container_width=True)

    if st.button("Рассчитать (AHP)"):
        crit_names = list(Ac_df.index.astype(str))
        alt_names = list(next(iter(Amats_dfs.values())).index.astype(str))

        # --- Таблица 1: веса критериев ---
        Acrit = enforce_reciprocal(to_ndarray(Ac_df))
        w_crit = priority_vector_geomean(Acrit)
        CIc, CRc, lambdac = consistency_ratio(Acrit, w_crit)

        st.subheader("Таблица 1 — Веса критериев")
        df_wcrit = pd.DataFrame({"Критерий": crit_names, "Вес": w_crit}).set_index("Критерий")
        st.dataframe(df_wcrit.style.format({"Вес": "{:.3f}"}))
        st.caption(f"λ_max={lambdac:.3f}, CI={CIc:.3f}, CR={CRc:.3f}")

        # --- Таблица 2: локальные приоритеты ---
        st.subheader("Таблица 2 — Локальные приоритеты альтернатив по критериям")
        local_ws = {}
        for k, dfM in Amats_dfs.items():
            A = enforce_reciprocal(to_ndarray(dfM))
            w = priority_vector_geomean(A)
            CI, CR, lam = consistency_ratio(A, w)
            local_ws[k] = w

            df_walt = pd.DataFrame({"Альтернатива": alt_names, f"w({k})": w}).set_index("Альтернатива")
            st.write(f"**Критерий: {k}** (λ_max={lam:.3f}, CI={CI:.3f}, CR={CR:.3f})")
            st.dataframe(df_walt.style.format({f"w({k})": "{:.3f}"}))

        # --- Таблица 3: глобальные приоритеты ---
        st.subheader("Таблица 3 — Глобальные приоритеты альтернатив")
        Wloc = np.column_stack([local_ws[k] for k in crit_names])
        scores = Wloc @ w_crit
        df_scores = pd.DataFrame({"Альтернатива": alt_names, "Глобальный приоритет": scores}).set_index("Альтернатива")
        df_scores = df_scores.sort_values("Глобальный приоритет", ascending=False)
        st.dataframe(df_scores.style.format({"Глобальный приоритет": "{:.3f}"}))

        best_alt = df_scores.index[0]
        st.success(f"Лучшая альтернатива по методу МАИ: {best_alt}")


