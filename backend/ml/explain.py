"""
Fast (<20 ms), dependency-free local session explainability and single-feature
counterfactual generation for Online Store Session Explorer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit

from backend.ml.features import ACTIONABLE_NUMERIC_COLUMNS, PRODUCTION_INPUT_COLUMNS

INTEGER_ACTIONABLE_COLUMNS = {"ProductRelated", "Administrative"}
ACTIONABLE_SCALES = {
    "ProductRelated": 18.0,
    "ProductRelated_Duration": 600.0,
    "Administrative": 2.0,
}


def _build_counterfactual_candidates(
    row: pd.Series,
    want_increase: bool,
) -> list[tuple[str, float]]:
    """Generate a compact, domain-valid grid of single-feature counterfactual tweaks."""
    candidates: list[tuple[str, float]] = []
    seen: set[tuple[str, float]] = set()

    def add(col: str, val: float) -> None:
        if col in INTEGER_ACTIONABLE_COLUMNS:
            v: float = float(max(0, int(round(val))))
        else:
            v = float(round(max(0.0, val), 2))
        cur = float(row[col])
        if abs(v - cur) > 1e-6 and (col, v) not in seen:
            seen.add((col, v))
            candidates.append((col, v))

    prd = float(row["ProductRelated"])
    prd_d = float(row["ProductRelated_Duration"])
    adm = float(row["Administrative"])

    if want_increase:
        for step in (2, 4, 8, 15, 25, 45, 80):
            add("ProductRelated", prd + step)
        for step in (60.0, 150.0, 300.0, 600.0, 1200.0, 2400.0, 3600.0):
            add("ProductRelated_Duration", prd_d + step)
        for step in (1, 2, 3, 5, 8):
            add("Administrative", adm + step)
        if prd_d > 120.0 and prd > 0:
            add("ProductRelated_Duration", prd * 45.0)
        if prd > 5:
            add("ProductRelated", max(1, round(prd * 0.5)))
    else:
        for frac in (0.8, 0.6, 0.4, 0.25, 0.1, 0.05):
            add("ProductRelated", prd * frac)
            add("ProductRelated_Duration", prd_d * frac)
        for step in (1, 2, 4):
            add("ProductRelated", prd - step)
            add("Administrative", adm - step)
        add("ProductRelated", 0)
        add("ProductRelated_Duration", 0.0)
        add("Administrative", 0)

    return candidates


def explain_session(
    pipeline: Any,
    input_df: pd.DataFrame,
    threshold: float | None = None,
) -> dict[str, Any]:
    """
    Compute lightweight local perturbation drivers and a minimal single-feature
    counterfactual hint for one session in ONE batched forward pass (<20 ms).
    """
    if len(input_df) != 1:
        raise ValueError(f"explain_session expects a 1-row DataFrame, got {len(input_df)} rows.")

    thresh = float(getattr(pipeline, "threshold_", 0.5) if threshold is None else threshold)
    input_cols: tuple[str, ...] = tuple(getattr(pipeline, "input_columns_", PRODUCTION_INPUT_COLUMNS))
    baseline: dict[str, dict[str, Any]] = getattr(pipeline, "reference_baseline_", {})

    row = input_df.iloc[0]
    base_dict = {c: row[c] for c in input_cols}

    # Build batch: [0] original, [1..K] single-feature perturbations, [K+1..] counterfactuals.
    batch_rows: list[dict[str, Any]] = [dict(base_dict)]
    pert_meta: list[tuple[str, Any, Any]] = []

    for col in input_cols:
        cur_val = base_dict[col]
        ref_info = baseline.get(col, {})
        primary_ref = ref_info.get("primary", cur_val)
        secondary_ref = ref_info.get("secondary", cur_val)

        if isinstance(cur_val, (bool, np.bool_)):
            pert_val = not bool(cur_val) if bool(cur_val) == bool(primary_ref) else bool(primary_ref)
        elif isinstance(cur_val, (int, float, np.integer, np.floating)):
            is_same = abs(float(cur_val) - float(primary_ref)) <= 1e-9
            pert_val = secondary_ref if is_same else primary_ref
        else:
            pert_val = secondary_ref if str(cur_val) == str(primary_ref) else primary_ref

        d = dict(base_dict)
        d[col] = pert_val
        batch_rows.append(d)
        pert_meta.append((col, cur_val, pert_val))

    cf_inc = _build_counterfactual_candidates(row, want_increase=True)
    cf_dec = _build_counterfactual_candidates(row, want_increase=False)
    all_cf = [("inc", col, v) for col, v in cf_inc] + [("dec", col, v) for col, v in cf_dec]
    for _, col, val in all_cf:
        d = dict(base_dict)
        d[col] = val
        batch_rows.append(d)

    probs = pipeline.predict_proba(pd.DataFrame(batch_rows))[:, 1]
    p_orig = float(probs[0])
    logit_orig = float(logit(np.clip(p_orig, 1e-6, 1.0 - 1e-6)))

    n_pert = len(pert_meta)
    pert_probs = probs[1 : 1 + n_pert]
    drivers: list[dict[str, Any]] = []
    for (col, cur_val, _), p_pert in zip(pert_meta, pert_probs):
        logit_pert = float(logit(np.clip(float(p_pert), 1e-6, 1.0 - 1e-6)))
        ref_primary = baseline.get(col, {}).get("primary", cur_val)
        at_primary = (
            str(cur_val) == str(ref_primary)
            if isinstance(cur_val, str) or isinstance(cur_val, (bool, np.bool_))
            else abs(float(cur_val) - float(ref_primary)) <= 1e-9
        )
        if at_primary:
            delta_prob = 0.0
            delta_lo = 0.0
        else:
            delta_prob = float(p_orig - float(p_pert))
            delta_lo = float(logit_orig - logit_pert)

        direction = "up" if delta_lo >= 0.0 else "down"
        clean_val = (
            bool(cur_val)
            if isinstance(cur_val, (bool, np.bool_))
            else int(cur_val)
            if isinstance(cur_val, (int, np.integer))
            else round(float(cur_val), 2)
            if isinstance(cur_val, (float, np.floating))
            else str(cur_val)
        )
        drivers.append(
            {
                "feature": col,
                "value": clean_val,
                "direction": direction,
                "prob_impact": round(delta_prob, 4),
                "log_odds_impact": round(delta_lo, 4),
                "description": (
                    f"{col}={clean_val} pushes purchase odds "
                    f"{'UP' if direction == 'up' else 'DOWN'} "
                    f"({delta_prob:+.3f} prob vs baseline)"
                ),
            }
        )

    drivers.sort(key=lambda item: abs(item["log_odds_impact"]), reverse=True)
    top_drivers = drivers[:3]

    want_increase = p_orig < thresh
    dir_tag = "inc" if want_increase else "dec"
    cf_probs = probs[1 + n_pert :]

    flipping: list[tuple[float, str, float, float]] = []
    for (tag, col, cand_val), cand_prob in zip(all_cf, cf_probs):
        if tag != dir_tag or col not in ACTIONABLE_NUMERIC_COLUMNS:
            continue
        is_flipped = (cand_prob >= thresh) if want_increase else (cand_prob < thresh)
        if is_flipped:
            cur_num = float(base_dict[col])
            norm_cost = abs(cand_val - cur_num) / max(ACTIONABLE_SCALES[col], abs(cur_num), 1.0)
            flipping.append((norm_cost, col, float(cand_val), float(cand_prob)))

    if flipping:
        flipping.sort(key=lambda item: item[0])
        _, win_col, win_val, win_prob = flipping[0]
        cur_num = float(base_dict[win_col])
        if win_col in INTEGER_ACTIONABLE_COLUMNS:
            cur_out: int | float = int(round(cur_num))
            tgt_out: int | float = int(round(win_val))
            delta_out: int | float = tgt_out - cur_out
        else:
            cur_out = round(cur_num, 2)
            tgt_out = round(win_val, 2)
            delta_out = round(tgt_out - cur_out, 2)
        verb = "Increase" if delta_out > 0 else "Decrease"
        target_state = "Purchase" if want_increase else "No Purchase"
        counterfactual_hint = {
            "flipped": True,
            "feature": win_col,
            "current_value": cur_out,
            "target_value": tgt_out,
            "delta": delta_out,
            "new_prob": round(float(win_prob), 4),
            "message": (
                f"{verb} {win_col} from {cur_out} to {tgt_out} "
                f"({delta_out:+}) to flip prediction to {target_state} "
                f"({round(win_prob, 4):.4f} vs threshold {thresh:.2f})."
            ),
        }
    else:
        counterfactual_hint = {
            "flipped": False,
            "feature": None,
            "current_value": None,
            "target_value": None,
            "delta": None,
            "new_prob": None,
            "message": (
                "No single-feature tweak to ProductRelated, ProductRelated_Duration, "
                f"or Administrative flips the prediction across threshold {thresh:.2f}."
            ),
        }

    return {
        "probability": round(p_orig, 4),
        "threshold": round(thresh, 4),
        "predicted_label": int(p_orig >= thresh),
        "top_drivers": top_drivers,
        "counterfactual_hint": counterfactual_hint,
    }
