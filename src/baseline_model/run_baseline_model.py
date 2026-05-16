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


def _baseline_decision(df: pd.DataFrame) -> pd.DataFrame:
    # Employment is a central signal in this traditional/restrictive baseline.
    student = df["sysselsattningsstatus"] == "student"
    unemployed = df["sysselsattningsstatus"] == "arbetslos"
    pensioner = df["sysselsattningsstatus"] == "pensionar"
    probationary = df["sysselsattningsstatus"] == "provanstalld"
    fixed_term = df["sysselsattningsstatus"] == "visstidsanstalld"
    stable_employment = df["sysselsattningsstatus"] == "tillsvidareanstalld"

    # Hard decline: classic risk breaches + strong restrictions for weak employment groups.
    is_decline = (
        (df["betalningsanmarkning"] == 1)
        | (df["skuldkvot_efter"] > 7.5)
        | (df["belaningsgrad_efter"] > 0.90)
        | (df["kalp_efter"] < -2500)
        | student
        | (unemployed & ((df["skuldkvot_efter"] > 4.5) | (df["kalp_efter"] < 1500)))
        | (
            probationary
            & (
                (df["skuldkvot_efter"] > 4.4)
                | (df["kalp_efter"] < 2600)
                | (df["belaningsgrad_efter"] > 0.78)
            )
        )
        | (
            pensioner
            & (
                (df["skuldkvot_efter"] > 6.2)
                | (df["belaningsgrad_efter"] > 0.86)
                | (df["inkomst"] < 17000)
            )
        )
    )

    # Review: employment-first caution layer for non-hard-decline cases.
    is_review = (
        (~is_decline)
        & (
            (df["skuldkvot_efter"] > 5.0)
            | (df["belaningsgrad_efter"] > 0.75)
            | (df["amorteringskrav_efter"] >= 0.03)
            | (df["kalp_efter"] < 3000)
            | unemployed
            | probationary
            | (pensioner & ((df["inkomst"] < 22000) | (df["skuldkvot_efter"] > 5.2)))
            | (fixed_term & ((df["skuldkvot_efter"] > 4.8) | (df["kalp_efter"] < 2500)))
            | ((df["sysselsattningsstatus"] == "foraldraledig") & (df["kalp_efter"] < 2000))
        )
    )

    decision = np.where(is_decline, "avslag", np.where(is_review, "manuell_granskning", "bevilja"))

    return pd.DataFrame(
        {
            "scenario_id": np.arange(1, len(df) + 1),
            "baseline_beslut": decision,
            "baseline_riskpoang": (
                100
                * (
                    0.30 * np.clip(df["skuldkvot_efter"] / 8.0, 0, 1)
                    + 0.22 * np.clip(df["belaningsgrad_efter"], 0, 1)
                    + 0.18 * df["betalningsanmarkning"]
                    + 0.20 * np.clip((-df["kalp_efter"]) / 10000, 0, 1)
                    + 0.10
                    * (
                        np.where(student, 1.00, 0.0)
                        + np.where(unemployed, 0.95, 0.0)
                        + np.where(probationary, 0.85, 0.0)
                        + np.where(pensioner, 0.55, 0.0)
                        + np.where(fixed_term, 0.35, 0.0)
                        - np.where(stable_employment, 0.25, 0.0)
                    )
                )
            ).round(1),
        }
    )


def run_baseline_model(
    data_path: Path | None = None,
    spec_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict[str, object]:
    root = _project_root()
    input_path = data_path or (root / "data" / "processed" / "customer_scenarios.parquet")
    out_path = output_path or (root / "models" / "baseline" / "baseline_results.parquet")

    scenarios = pd.read_parquet(input_path)
    spec = _load_spec(spec_path)
    baseline_cols = _model_columns(spec, "bas")
    baseline_input = scenarios[baseline_cols].copy()

    decisions = _baseline_decision(scenarios)
    result = pd.concat([decisions, baseline_input], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)

    counts = result["baseline_beslut"].value_counts(dropna=False).to_dict()
    return {"rows": len(result), "output_path": str(out_path), "decision_counts": counts}


if __name__ == "__main__":
    summary = run_baseline_model()
    print("Baseline klar.")
    print(summary)