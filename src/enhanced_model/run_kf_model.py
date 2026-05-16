from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_spec(spec_path: Path | None = None) -> pd.DataFrame:
    path = spec_path or (_project_root() / "docs" / "model_vari.xlsx")
    return pd.read_excel(path)


def _model_columns(spec: pd.DataFrame, model_key: str) -> List[str]:
    mask = spec["modell"].astype(str).str.contains(model_key, case=False, regex=False)
    cols = spec.loc[mask, "variabel"].tolist()
    return cols


def _kf_decision(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Definiera förbättringsfall
    kf_positive_case = (
        (df["forandring_i_kalp"] > 0)
        & (df["forandring_i_manadskostnad"] < 0)
        & (df["kalp_efter"] > 0)
    )

    kf_moderate_case = (
        (
            (df["forandring_i_kalp"] > 0)
            | (df["forandring_i_manadskostnad"] < 0)
        )
        & (df["kalp_efter"] > -1000)
    )

    # 2. Hårda stopp: bara extrema fall
    hard_decline = (
        (df["betalningsanmarkning"] == 1)
        | (df["belaningsgrad_efter"] > 0.95)
        | (df["kalp_efter"] < -4000)
        | (df["skuldkvot_efter"] > 9.0)
    )

    # 3. Förhöjd risk: ska oftast ge review, inte automatiskt avslag
    elevated_risk = (
        (df["skuldkvot_efter"] > 6.0)
        | (df["belaningsgrad_efter"] > 0.90)
        | (df["kalp_efter"] < 1500)
    )

    weaker_employment = df["sysselsattningsstatus"].isin(
        ["student", "arbetslos", "visstidsanstalld", "provanstalld"]
    )
    unemployed = df["sysselsattningsstatus"] == "arbetslos"
    probationary = df["sysselsattningsstatus"] == "provanstalld"

    decision = np.full(len(df), "avslag", dtype=object)
    reason = np.full(len(df), "avslag_standard", dtype=object)

    # Hårda avslag
    hard_mask = hard_decline
    decision = np.where(hard_mask, "avslag", decision)
    reason = np.where(
        hard_mask & (df["betalningsanmarkning"] == 1),
        "hard_stop_betalningsanmarkning",
        reason,
    )
    reason = np.where(
        hard_mask & (df["belaningsgrad_efter"] > 0.95),
        "hard_stop_extrem_belaningsgrad",
        reason,
    )
    reason = np.where(
        hard_mask & (df["kalp_efter"] < -4000),
        "hard_stop_extremt_lag_kalp_efter",
        reason,
    )
    reason = np.where(
        hard_mask & (df["skuldkvot_efter"] > 9.0),
        "hard_stop_extrem_skuldkvot",
        reason,
    )

    # Starka förbättringsfall utan förhöjd risk -> bevilja
    # Arbetslös undantas här för att inte kunna få bevilja i KF.
    approve_mask = (
        (~hard_decline)
        & kf_positive_case
        & (~elevated_risk)
        & (~unemployed)
        & (~probationary)
    )
    decision = np.where(approve_mask, "bevilja", decision)
    reason = np.where(approve_mask, "beviljad_stark_forbattring", reason)

    # Starka förbättringsfall med risk -> manuell
    review_positive_mask = (
        (~hard_decline)
        & kf_positive_case
        & elevated_risk
        & (~unemployed)
        & (~probationary)
    )
    decision = np.where(review_positive_mask, "manuell_granskning", decision)
    reason = np.where(
        review_positive_mask,
        "manuell_stark_forbattring_men_forhojd_risk",
        reason,
    )

    # Måttliga förbättringsfall -> manuell
    review_moderate_mask = (
        (~hard_decline)
        & (~kf_positive_case)
        & kf_moderate_case
        & (~unemployed)
        & (~probationary)
    )
    decision = np.where(review_moderate_mask, "manuell_granskning", decision)
    reason = np.where(review_moderate_mask, "manuell_mattlig_forbattring", reason)

    # Acceptabla fall utan tydlig förbättring -> manuell, särskilt för svag sysselsättning
    review_stable_mask = (
        (~hard_decline)
        & (~kf_positive_case)
        & (~kf_moderate_case)
        & (df["kalp_efter"] >= 0)
        & (df["skuldkvot_efter"] <= 6.0)
        & (df["belaningsgrad_efter"] <= 0.90)
        & (~unemployed)
        & (~probationary)
    )
    decision = np.where(review_stable_mask, "manuell_granskning", decision)
    reason = np.where(
        review_stable_mask & weaker_employment,
        "manuell_acceptabelt_men_osaker_sysselsattning",
        reason,
    )
    reason = np.where(
        review_stable_mask & (~weaker_employment),
        "manuell_stabilt_fall",
        reason,
    )

    # Arbetslös ska inte kunna få bevilja i KF.
    unemployed_review_mask = (
        unemployed
        & (~hard_decline)
        & kf_positive_case
        & (~elevated_risk)
        & (df["kalp_efter"] > 2500)
        & (df["skuldkvot_efter"] <= 5.0)
        & (df["belaningsgrad_efter"] <= 0.80)
    )
    decision = np.where(unemployed_review_mask, "manuell_granskning", decision)
    reason = np.where(
        unemployed_review_mask,
        "manuell_arbetslos_starkt_forbattringsfall",
        reason,
    )

    unemployed_decline_mask = unemployed & (~unemployed_review_mask)
    decision = np.where(unemployed_decline_mask, "avslag", decision)
    reason = np.where(unemployed_decline_mask, "avslag_arbetslos", reason)

    # Provanställd ska vara mer restriktiv i KF, men inte automatiskt avslag.
    # Starkt förbättringsfall + starkt efterläge -> bevilja
    probationary_approve_mask = (
        probationary
        & (~hard_decline)
        & kf_positive_case
        & (~elevated_risk)
        & (df["kalp_efter"] > 3000)
        & (df["skuldkvot_efter"] <= 4.8)
        & (df["belaningsgrad_efter"] <= 0.80)
    )
    decision = np.where(probationary_approve_mask, "bevilja", decision)
    reason = np.where(
        probationary_approve_mask,
        "bevilja_provanstalld_starkt_forbattringsfall",
        reason,
    )

    # Stark förbättring men lite svagare efterläge -> manuell granskning
    probationary_review_mask = (
        probationary
        & (~hard_decline)
        & kf_positive_case
        & (~probationary_approve_mask)
        & (df["kalp_efter"] > 1800)
        & (df["skuldkvot_efter"] <= 5.6)
        & (df["belaningsgrad_efter"] <= 0.88)
    )
    decision = np.where(probationary_review_mask, "manuell_granskning", decision)
    reason = np.where(
        probationary_review_mask,
        "manuell_provanstalld_forbattringsfall",
        reason,
    )

    # Måttlig förbättring -> manuell granskning
    probationary_moderate_review_mask = (
        probationary
        & (~hard_decline)
        & (~probationary_approve_mask)
        & (~probationary_review_mask)
        & kf_moderate_case
        & (df["kalp_efter"] > 1000)
        & (df["skuldkvot_efter"] <= 6.0)
        & (df["belaningsgrad_efter"] <= 0.90)
    )
    decision = np.where(probationary_moderate_review_mask, "manuell_granskning", decision)
    reason = np.where(
        probationary_moderate_review_mask,
        "manuell_provanstalld_mattlig_forbattring",
        reason,
    )

    # Övriga provanställda -> avslag
    probationary_decline_mask = (
        probationary
        & (~probationary_approve_mask)
        & (~probationary_review_mask)
        & (~probationary_moderate_review_mask)
    )
    decision = np.where(probationary_decline_mask, "avslag", decision)
    reason = np.where(probationary_decline_mask, "avslag_provanstalld", reason)

    # Riskpoäng
    riskpoang = (
        100
        * (
            0.20 * np.clip(df["skuldkvot_efter"] / 9.0, 0, 1)
            + 0.20 * np.clip(df["belaningsgrad_efter"], 0, 1)
            + 0.20 * df["betalningsanmarkning"]
            + 0.20 * np.clip((-df["kalp_efter"]) / 12000, 0, 1)
            + 0.10 * np.clip((-df["forandring_i_kalp"]) / 10000, 0, 1)
            + 0.10 * np.clip((df["forandring_i_manadskostnad"]) / 10000, 0, 1)
        )
    )

    # Extra riskpåslag för provanställd
    riskpoang = np.where(probationary, riskpoang + 4, riskpoang)

    # Bonus för förbättringsfall
    riskpoang = np.where(kf_positive_case, riskpoang - 15, riskpoang)
    riskpoang = np.where(kf_moderate_case & (~kf_positive_case), riskpoang - 7, riskpoang)
    riskpoang = np.clip(riskpoang, 0, 100)

    return pd.DataFrame(
        {
            "scenario_id": np.arange(1, len(df) + 1),
            "kf_beslut": decision,
            "kf_riskpoang": riskpoang.round(1),
            "kf_hard_decline": hard_decline.astype(int),
            "kf_positive_case": kf_positive_case.astype(int),
            "kf_moderate_case": kf_moderate_case.astype(int),
            "kf_reason": reason,
        }
    )


def run_kf_model(
    data_path: Path | None = None,
    spec_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict[str, object]:
    root = _project_root()
    input_path = data_path or (root / "data" / "processed" / "customer_scenarios.parquet")
    out_path = output_path or (root / "models" / "enhanced" / "kf_results.parquet")

    scenarios = pd.read_parquet(input_path)
    spec = _load_spec(spec_path)
    kf_cols = _model_columns(spec, "kf")
    kf_input = scenarios[kf_cols].copy()

    decisions = _kf_decision(scenarios)
    result = pd.concat([decisions, kf_input], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)

    counts = result["kf_beslut"].value_counts(dropna=False).to_dict()
    reasons = result["kf_reason"].value_counts(dropna=False).to_dict()

    return {
        "rows": len(result),
        "output_path": str(out_path),
        "decision_counts": counts,
        "reason_counts": reasons,
    }


if __name__ == "__main__":
    summary = run_kf_model()
    print("KF-modell klar.")
    print(summary)