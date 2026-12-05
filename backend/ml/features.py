"""
Domain feature engineering, leakage taxonomy, and schema contracts for the
Online Store Session Explorer ML pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

TARGET_COLUMN = "Revenue"

# Post-hoc checkout-funnel value proxy; MUST NEVER enter production scoring.
LEAKY_COLUMNS: tuple[str, ...] = ("PageValues",)

# Site-level historical Google Analytics page averages; excluded from strict
# live mid-session scoring (and audited separately in Tier 1 vs Tier 2).
HISTORICAL_GA_RATE_COLUMNS: tuple[str, ...] = ("BounceRates", "ExitRates")

# Session-start HTTP/analytics context available prior to page browsing.
SERVER_CONTEXT_COLUMNS: tuple[str, ...] = (
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
)

# Live mid-session inputs (14 columns = Tier 2a zero-leakage production schema).
PRODUCTION_INPUT_COLUMNS: tuple[str, ...] = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
)

# Minimal intuitive user-entered form inputs (10 columns = Tier 2b).
MINIMAL_FORM_COLUMNS: tuple[str, ...] = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "SpecialDay",
    "Month",
    "VisitorType",
    "Weekend",
)

# Actionable numeric levers for counterfactual guidance in explain_session().
ACTIONABLE_NUMERIC_COLUMNS: tuple[str, ...] = (
    "ProductRelated",
    "ProductRelated_Duration",
    "Administrative",
)

MONTH_TO_NUM: dict[str, int] = {
    "Feb": 2,
    "Mar": 3,
    "May": 5,
    "June": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

# Exact session-lifecycle availability audit for each raw dataset attribute.
INPUT_AVAILABILITY_METADATA: dict[str, dict[str, str]] = {
    "Administrative": {"stage": "live_mid_session", "status": "included", "reason": "Live clickstream counter of account/admin page views."},
    "Administrative_Duration": {"stage": "live_mid_session", "status": "included", "reason": "Cumulative live dwell seconds on admin pages."},
    "Informational": {"stage": "live_mid_session", "status": "included", "reason": "Live counter of policy/FAQ/about pages viewed."},
    "Informational_Duration": {"stage": "live_mid_session", "status": "included", "reason": "Cumulative live dwell seconds on informational pages."},
    "ProductRelated": {"stage": "live_mid_session", "status": "included", "reason": "Live counter of catalog/product detail pages viewed."},
    "ProductRelated_Duration": {"stage": "live_mid_session", "status": "included", "reason": "Cumulative live dwell seconds on product pages."},
    "SpecialDay": {"stage": "session_start", "status": "included", "reason": "Calendar proximity to retail holiday window; known before session."},
    "Month": {"stage": "session_start", "status": "included", "reason": "Calendar month of visit; known at session start."},
    "OperatingSystems": {"stage": "session_start", "status": "included", "reason": "Parsed from HTTP User-Agent header on first request."},
    "Browser": {"stage": "session_start", "status": "included", "reason": "Parsed from HTTP User-Agent header on first request."},
    "Region": {"stage": "session_start", "status": "included", "reason": "Geo-IP lookup at session start."},
    "TrafficType": {"stage": "session_start", "status": "included", "reason": "Referrer/UTM acquisition channel at session entry."},
    "VisitorType": {"stage": "session_start", "status": "included", "reason": "First-party cookie status (New vs Returning) at entry."},
    "Weekend": {"stage": "session_start", "status": "included", "reason": "Server timestamp weekday/weekend flag at session start."},
    "BounceRates": {"stage": "historical_ga_aggregate", "status": "excluded_prod_audited_tier1", "reason": "Historical site-level GA bounce average; not an intuitive live form input."},
    "ExitRates": {"stage": "historical_ga_aggregate", "status": "excluded_prod_audited_tier1", "reason": "Correlates r=0.793 with 1/TotalPages and leaks unlogged transitions/exit realization."},
    "PageValues": {"stage": "post_hoc_checkout_proxy", "status": "strictly_excluded", "reason": "Post-hoc GA e-commerce goal/transaction value proxy; direct target leakage."},
    "Revenue": {"stage": "post_session_outcome", "status": "target", "reason": "Binary purchase completion label."},
}


def sanitize_input_frame(df: pd.DataFrame, allowed_columns: tuple[str, ...]) -> pd.DataFrame:
    """Select only allowed columns in deterministic order and coerce missing/bool types."""
    cols = list(allowed_columns)
    if list(df.columns) == cols:
        return df
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {missing}")
    return df[cols]


class DomainFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Vectorized, leakage-safe domain feature transformer for online shopping sessions.

    Engineered signals grounded in e-commerce clickstream domain research:
      1. Log-normal / power-law dwell compression (log1p of counts & durations).
      2. Dwell-time cognitive pace (sec/page), inverted-U quadratic deviation &
         Gaussian optimal-pace kernel around ~45 s/page (e^3.83 - 1), and active
         dwell efficiency separating engaged reading from idle/AFK tabs.
      3. Universal Analytics zero-duration exit flags (pages > 0 & dur == 0).
      4. Compositional Data Analysis (CoDa): page & duration simplex shares,
         Aitchison additive log-ratios (ALR), normalized Shannon attention entropy,
         and Jensen-Shannon divergence between click share and time share.
      5. Seasonal harmonics (sin/cos month) and VisitorType x Administrative
         funnel interactions (capturing the opposite-sign new vs returning effect).
      6. Train-only cohort ECDF percentile ranks + nested out-of-fold Bayesian
         M-estimate target encodings and category frequencies.
    """

    def __init__(
        self,
        include_page_values: bool = False,
        include_bounce_exit: bool = False,
        include_server_cats: bool = True,
        m_smooth: float = 25.0,
        min_ohe_freq: int = 10,
        random_state: int = 42,
    ) -> None:
        self.include_page_values = include_page_values
        self.include_bounce_exit = include_bounce_exit
        self.include_server_cats = include_server_cats
        self.m_smooth = m_smooth
        self.min_ohe_freq = min_ohe_freq
        self.random_state = random_state

    def _compute_base_arrays(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
        adm = df["Administrative"].to_numpy(dtype=np.float64)
        adm_d = df["Administrative_Duration"].to_numpy(dtype=np.float64)
        inf = df["Informational"].to_numpy(dtype=np.float64)
        inf_d = df["Informational_Duration"].to_numpy(dtype=np.float64)
        prd = df["ProductRelated"].to_numpy(dtype=np.float64)
        prd_d = df["ProductRelated_Duration"].to_numpy(dtype=np.float64)
        spec = df["SpecialDay"].to_numpy(dtype=np.float64)
        wknd = df["Weekend"].to_numpy(dtype=np.float64)

        tp = adm + inf + prd
        td = adm_d + inf_d + prd_d
        sp = np.maximum(tp, 1.0)
        sprd = np.maximum(prd, 1.0)
        sadm = np.maximum(adm, 1.0)
        sd = np.maximum(td, 1e-3)

        log_adm = np.log1p(np.maximum(adm, 0.0))
        log_adm_d = np.log1p(np.maximum(adm_d, 0.0))
        log_inf = np.log1p(np.maximum(inf, 0.0))
        log_inf_d = np.log1p(np.maximum(inf_d, 0.0))
        log_prd = np.log1p(np.maximum(prd, 0.0))
        log_prd_d = np.log1p(np.maximum(prd_d, 0.0))
        log_tp = np.log1p(np.maximum(tp, 0.0))
        log_td = np.log1p(np.maximum(td, 0.0))

        prd_pace = np.where(prd > 0, prd_d / sprd, 0.0)
        adm_pace = np.where(adm > 0, adm_d / sadm, 0.0)
        tot_pace = td / sp
        log_prd_pace = np.log1p(np.maximum(prd_pace, 0.0))
        log_adm_pace = np.log1p(np.maximum(adm_pace, 0.0))
        log_tot_pace = np.log1p(np.maximum(tot_pace, 0.0))

        # Empirical peak cognitive engagement center ~45s/page (log1p(45) ~= 3.83)
        prd_pace_sq_dev = (log_prd_pace - 3.83) ** 2
        prd_pace_gauss = np.exp(-0.5 * ((log_prd_pace - 3.83) / 0.9) ** 2) * (prd > 0)
        effective_prd_eng = log_prd_d * prd_pace_gauss
        click_vel = tp / ((td / 60.0) + 0.1)
        pace_diff_adm_prd = log_adm_pace - log_prd_pace

        has_adm = (adm > 0).astype(np.float64)
        has_inf = (inf > 0).astype(np.float64)
        has_prd = (prd > 0).astype(np.float64)
        funnel_breadth = has_adm + has_inf + has_prd
        prd_zero_dur = ((prd > 0) & (prd_d == 0)).astype(np.float64)
        adm_zero_dur = ((adm > 0) & (adm_d == 0)).astype(np.float64)

        p_adm, p_inf, p_prd = adm / sp, inf / sp, prd / sp
        d_adm, d_inf, d_prd = adm_d / sd, inf_d / sd, prd_d / sd
        dur_minus_p_adm = d_adm - p_adm
        alr_p_adm_prd = np.log((adm + 0.5) / (prd + 0.5))
        alr_d_adm_prd = np.log((adm_d + 1.0) / (prd_d + 1.0))

        eps = 1e-12
        p_mat = np.column_stack([p_adm, p_inf, p_prd])
        d_mat = np.column_stack([d_adm, d_inf, d_prd])
        p_sm = (p_mat + 1e-6) / (p_mat.sum(axis=1, keepdims=True) + 3e-6)
        d_sm = (d_mat + 1e-6) / (d_mat.sum(axis=1, keepdims=True) + 3e-6)
        m_sm = 0.5 * (p_sm + d_sm)
        entropy_pages = -np.sum(p_sm * np.log(p_sm + eps), axis=1) / np.log(3.0)
        entropy_dur = -np.sum(d_sm * np.log(d_sm + eps), axis=1) / np.log(3.0)
        jsd_p_d = 0.5 * (
            np.sum(p_sm * np.log((p_sm + eps) / (m_sm + eps)), axis=1)
            + np.sum(d_sm * np.log((d_sm + eps) / (m_sm + eps)), axis=1)
        )

        months = [str(x) for x in df["Month"].tolist()]
        visitors = [str(x) for x in df["VisitorType"].tolist()]
        m_num = np.array([MONTH_TO_NUM.get(m, 5) for m in months], dtype=np.float64)
        month_sin = np.sin(2.0 * np.pi * m_num / 12.0)
        month_cos = np.cos(2.0 * np.pi * m_num / 12.0)
        is_nov = np.array([1.0 if m == "Nov" else 0.0 for m in months], dtype=np.float64)
        is_q4 = np.isin(m_num, [10, 11, 12]).astype(np.float64)
        is_sep_oct = np.isin(m_num, [9, 10]).astype(np.float64)
        is_may = np.array([1.0 if m == "May" else 0.0 for m in months], dtype=np.float64)
        is_new_vis = np.array([1.0 if v == "New_Visitor" else 0.0 for v in visitors], dtype=np.float64)
        is_ret_vis = np.array([1.0 if v == "Returning_Visitor" else 0.0 for v in visitors], dtype=np.float64)

        cols = [
            adm, adm_d, inf, inf_d, prd, prd_d, spec, wknd,
            tp, td, log_adm, log_adm_d, log_inf, log_inf_d, log_prd, log_prd_d, log_tp, log_td, 1.0 / sp,
            prd_pace, adm_pace, tot_pace, log_prd_pace, log_adm_pace, log_tot_pace,
            prd_pace_sq_dev, prd_pace_gauss, effective_prd_eng, click_vel, pace_diff_adm_prd,
            funnel_breadth, prd_zero_dur, adm_zero_dur,
            p_adm, p_prd, d_adm, d_prd, dur_minus_p_adm, alr_p_adm_prd, alr_d_adm_prd,
            entropy_pages, entropy_dur, jsd_p_d,
            m_num, month_sin, month_cos, is_nov, is_q4, is_sep_oct,
            is_new_vis, is_ret_vis, is_ret_vis * has_adm, is_ret_vis * log_adm, is_new_vis * log_adm, spec * is_may,
        ]
        names = [
            "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "SpecialDay", "Weekend",
            "total_pages", "total_duration", "log_adm", "log_adm_d", "log_inf", "log_inf_d",
            "log_prd", "log_prd_d", "log_tp", "log_td", "inv_total_pages",
            "prd_pace", "adm_pace", "tot_pace", "log_prd_pace", "log_adm_pace", "log_tot_pace",
            "prd_pace_sq_dev", "prd_pace_gauss", "effective_prd_eng", "click_vel", "pace_diff_adm_prd",
            "funnel_breadth", "prd_zero_dur", "adm_zero_dur",
            "share_p_adm", "share_p_prd", "share_d_adm", "share_d_prd", "dur_minus_p_adm",
            "alr_p_adm_prd", "alr_d_adm_prd", "entropy_pages", "entropy_dur", "jsd_p_d",
            "month_num", "month_sin", "month_cos", "is_nov", "is_q4", "is_sep_oct",
            "is_new_vis", "is_ret_vis", "ret_vis_x_has_adm", "ret_vis_x_log_adm", "new_vis_x_log_adm", "special_x_may",
        ]

        if self.include_bounce_exit:
            br = df["BounceRates"].to_numpy(dtype=np.float64)
            er = df["ExitRates"].to_numpy(dtype=np.float64)
            cols += [br, er, er * sp, er - (0.2 / sp), er - br, np.sqrt(np.maximum(br, 0.0) * np.maximum(er, 0.0))]
            names += ["BounceRates", "ExitRates", "er_x_pages", "er_res_invN", "er_minus_br", "diseng_geo"]

        if self.include_page_values:
            pv = df["PageValues"].to_numpy(dtype=np.float64)
            cols += [pv, np.log1p(np.maximum(pv, 0.0)), (pv > 0).astype(np.float64)]
            names += ["PageValues", "log_pv", "has_pv"]

        X_base = np.column_stack(cols)
        cat_dict: dict[str, list[str]] = {
            "Month": months,
            "VisitorType": visitors,
            "Month_Visitor": [f"{m}__{v}" for m, v in zip(months, visitors)],
        }
        if self.include_server_cats:
            os_v = [str(x) for x in df["OperatingSystems"].tolist()]
            br_v = [str(x) for x in df["Browser"].tolist()]
            rg_v = [str(x) for x in df["Region"].tolist()]
            tr_v = [str(x) for x in df["TrafficType"].tolist()]
            cat_dict["OperatingSystems"] = os_v
            cat_dict["Browser"] = br_v
            cat_dict["Region"] = rg_v
            cat_dict["TrafficType"] = tr_v
            cat_dict["Traffic_Visitor"] = [f"{t}__{v}" for t, v in zip(tr_v, visitors)]
            cat_dict["OS_Browser"] = [f"{o}__{b}" for o, b in zip(os_v, br_v)]
        return X_base, names, cat_dict

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DomainFeatureTransformer":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.int64)
        X_base, base_names, cat_dict = self._compute_base_arrays(X)
        name_to_idx = {n: i for i, n in enumerate(base_names)}
        self.base_name_to_idx_ = name_to_idx
        self.prior_ = float(np.mean(y_arr))

        self.cohort_specs_: list[tuple[str, list[str]]] = [
            ("Month", ["log_prd", "log_prd_d", "log_adm", "log_prd_pace", "log_tp"]),
            ("Month_Visitor", ["log_prd_d", "log_adm", "log_prd_pace"]),
        ]
        if self.include_server_cats:
            self.cohort_specs_.append(("TrafficType", ["log_prd_d", "log_adm"]))

        self.cohort_arrays_: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self.global_arrays_ = {
            t: np.sort(X_base[:, name_to_idx[t]])
            for t in ["log_prd", "log_prd_d", "log_adm", "log_prd_pace", "log_tp"]
        }

        extra_cols: list[np.ndarray] = []
        extra_names: list[str] = []
        for ck, targets in self.cohort_specs_:
            vals_k = cat_dict[ck]
            grp_indices: dict[str, list[int]] = {}
            for i, kv in enumerate(vals_k):
                grp_indices.setdefault(kv, []).append(i)
            self.cohort_arrays_[ck] = {}
            for kv, idxs in grp_indices.items():
                if len(idxs) >= 20:
                    self.cohort_arrays_[ck][kv] = {
                        t: np.sort(X_base[idxs, name_to_idx[t]]) for t in targets
                    }
            for t in targets:
                extra_cols.append(self._map_pct(vals_k, X_base[:, name_to_idx[t]], ck, t))
                extra_names.append(f"pct_{t}_by_{ck}")

        self.te_cols_ = ["Month", "VisitorType", "Month_Visitor"]
        if self.include_server_cats:
            self.te_cols_ += [
                "TrafficType",
                "Browser",
                "OperatingSystems",
                "Region",
                "Traffic_Visitor",
                "OS_Browser",
            ]

        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.te_maps_: dict[str, dict[str, float]] = {}
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        n_rows = len(y_arr)

        for cc in self.te_cols_:
            vals_c = cat_dict[cc]
            counts: dict[str, int] = {}
            for kv in vals_c:
                counts[kv] = counts.get(kv, 0) + 1
            freq = {kv: cnt / n_rows for kv, cnt in counts.items()}
            self.freq_maps_[cc] = freq
            extra_cols.append(np.array([freq.get(kv, 0.0) for kv in vals_c], dtype=np.float64))
            extra_names.append(f"freq_{cc}")

            oof_te = np.full(n_rows, self.prior_, dtype=np.float64)
            s_c = np.array(vals_c, dtype=object)
            for itr, iva in inner.split(X_base, y_arr):
                sums, cnts = {}, {}
                for kv, yy in zip(s_c[itr], y_arr[itr]):
                    cnts[kv] = cnts.get(kv, 0) + 1
                    sums[kv] = sums.get(kv, 0) + int(yy)
                mp = {
                    kv: (sums[kv] + self.m_smooth * self.prior_) / (cnts[kv] + self.m_smooth)
                    for kv in cnts
                }
                oof_te[iva] = [mp.get(kv, self.prior_) for kv in s_c[iva]]
            extra_cols.append(oof_te)
            extra_names.append(f"te_{cc}")

            sums_f, cnts_f = {}, {}
            for kv, yy in zip(vals_c, y_arr):
                cnts_f[kv] = cnts_f.get(kv, 0) + 1
                sums_f[kv] = sums_f.get(kv, 0) + int(yy)
            self.te_maps_[cc] = {
                kv: (sums_f[kv] + self.m_smooth * self.prior_) / (cnts_f[kv] + self.m_smooth)
                for kv in cnts_f
            }

        self.ohe_cols_ = ["Month", "VisitorType"]
        if self.include_server_cats:
            self.ohe_cols_ += ["OperatingSystems", "Browser", "Region", "TrafficType"]
        self.ohe_vocab_: dict[str, list[str]] = {}
        ohe_cols: list[np.ndarray] = []
        ohe_names: list[str] = []
        for oc in self.ohe_cols_:
            vals_o = cat_dict[oc]
            counts = {}
            for kv in vals_o:
                counts[kv] = counts.get(kv, 0) + 1
            kept = sorted(kv for kv, cnt in counts.items() if cnt >= self.min_ohe_freq)
            self.ohe_vocab_[oc] = kept
            for kv in kept:
                ohe_cols.append(np.array([1.0 if x == kv else 0.0 for x in vals_o], dtype=np.float64))
                ohe_names.append(f"ohe_{oc}_{kv}")

        self.feature_names_ = base_names + extra_names + ohe_names
        return np.column_stack([X_base] + extra_cols + ohe_cols)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_base, _, cat_dict = self._compute_base_arrays(X)
        extra_cols: list[np.ndarray] = []
        for ck, targets in self.cohort_specs_:
            vals_k = cat_dict[ck]
            for t in targets:
                extra_cols.append(self._map_pct(vals_k, X_base[:, self.base_name_to_idx_[t]], ck, t))

        for cc in self.te_cols_:
            vals_c = cat_dict[cc]
            fm = self.freq_maps_[cc]
            tm = self.te_maps_[cc]
            pr = self.prior_
            extra_cols.append(np.array([fm.get(kv, 0.0) for kv in vals_c], dtype=np.float64))
            extra_cols.append(np.array([tm.get(kv, pr) for kv in vals_c], dtype=np.float64))

        ohe_cols: list[np.ndarray] = []
        for oc in self.ohe_cols_:
            vals_o = cat_dict[oc]
            for kv in self.ohe_vocab_[oc]:
                ohe_cols.append(np.array([1.0 if x == kv else 0.0 for x in vals_o], dtype=np.float64))
        return np.column_stack([X_base] + extra_cols + ohe_cols)

    def _map_pct(
        self, keys: list[str], vals: np.ndarray, ck: str, target: str
    ) -> np.ndarray:
        grp_map = self.cohort_arrays_[ck]
        g_arr = self.global_arrays_[target]
        n = len(vals)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        # Fast vectorized baseline path: compute for keys[0] across all rows,
        # then patch only rows whose cohort key differs (e.g., 1-2 rows in explain_session).
        k0 = keys[0]
        arr0 = grp_map.get(k0, {}).get(target, g_arr)
        out = np.searchsorted(arr0, vals, side="right") / len(arr0)
        for i, kv in enumerate(keys):
            if kv != k0:
                arr = grp_map.get(kv, {}).get(target, g_arr)
                out[i] = float(np.searchsorted(arr, vals[i], side="right")) / len(arr)
        return out
