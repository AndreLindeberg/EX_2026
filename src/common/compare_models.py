from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_inputs(
    baseline_path: Path | None = None,
    kf_path: Path | None = None,
    scenarios_path: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = _project_root()
    baseline = pd.read_parquet(
        baseline_path or (root / "models" / "baseline" / "baseline_results.parquet")
    )
    kf = pd.read_parquet(kf_path or (root / "models" / "enhanced" / "kf_results.parquet"))
    scenarios = pd.read_parquet(
        scenarios_path or (root / "data" / "processed" / "customer_scenarios.parquet")
    )
    return baseline, kf, scenarios


def _save_fig(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _approval_flag(series: pd.Series) -> pd.Series:
    return (series == "bevilja").astype(int)


def analyze_model_differences(
    baseline_path: Path | None = None,
    kf_path: Path | None = None,
    scenarios_path: Path | None = None,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> Dict[str, object]:
    root = _project_root()
    metrics_out = metrics_dir or (root / "reports" / "metrics")
    figures_out = figures_dir or (root / "reports" / "figures")
    metrics_out.mkdir(parents=True, exist_ok=True)
    figures_out.mkdir(parents=True, exist_ok=True)

    baseline, kf, scenarios = _load_inputs(baseline_path, kf_path, scenarios_path)

    merged = (
        scenarios.reset_index(drop=True)
        .assign(scenario_id=lambda df: df.index + 1)
        .merge(
            baseline[["scenario_id", "baseline_beslut"]],
            on="scenario_id",
            how="inner",
        )
        .merge(
            kf[["scenario_id", "kf_beslut"]],
            on="scenario_id",
            how="inner",
        )
    )

    merged["baseline_beviljad"] = _approval_flag(merged["baseline_beslut"])
    merged["kf_beviljad"] = _approval_flag(merged["kf_beslut"])

    n_total = len(merged)

    # 1) Andel beviljade lån per modell
    approvals = pd.DataFrame(
        {
            "modell": ["baseline", "kf"],
            "antal_beviljade": [
                int(merged["baseline_beviljad"].sum()),
                int(merged["kf_beviljad"].sum()),
            ],
        }
    )
    approvals["antal_scenarier"] = n_total
    approvals["andel_beviljade"] = approvals["antal_beviljade"] / approvals["antal_scenarier"]
    approvals.to_csv(metrics_out / "andel_beviljade_per_modell.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(approvals["modell"], approvals["andel_beviljade"], color=["#4C78A8", "#F58518"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Andel beviljade")
    ax.set_title("Andel beviljade lån per modell")
    _save_fig(fig, figures_out / "andel_beviljade_per_modell.png")

    # 2) Andel olika beslut + fyra kombinationer
    decision_pairs = pd.DataFrame(
        {
            "kategori": [
                "bas=bevilja, kf=bevilja",
                "bas=avslag, kf=avslag",
                "bara bas beviljar",
                "bara kf beviljar",
            ],
            "antal": [
                int(((merged["baseline_beviljad"] == 1) & (merged["kf_beviljad"] == 1)).sum()),
                int(((merged["baseline_beslut"] == "avslag") & (merged["kf_beslut"] == "avslag")).sum()),
                int(((merged["baseline_beviljad"] == 1) & (merged["kf_beviljad"] == 0)).sum()),
                int(((merged["baseline_beviljad"] == 0) & (merged["kf_beviljad"] == 1)).sum()),
            ],
        }
    )
    decision_pairs["andel"] = decision_pairs["antal"] / n_total
    decision_pairs.to_csv(metrics_out / "beslutskombinationer.csv", index=False)

    different_decisions_share = (merged["baseline_beslut"] != merged["kf_beslut"]).mean()
    pd.DataFrame(
        [{"antal_scenarier": n_total, "andel_olika_beslut": different_decisions_share}]
    ).to_csv(metrics_out / "andel_olika_beslut.csv", index=False)

    confusion_like = pd.crosstab(
        merged["baseline_beslut"], merged["kf_beslut"], rownames=["baseline"], colnames=["kf"]
    )
    confusion_like.to_csv(metrics_out / "beslutsmatris_baseline_vs_kf.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(decision_pairs["kategori"], decision_pairs["antal"], color="#54A24B")
    ax.set_ylabel("Antal scenarier")
    ax.set_title("Beslutskombinationer mellan modeller")
    ax.tick_params(axis="x", rotation=20)
    _save_fig(fig, figures_out / "beslutskombinationer.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(confusion_like.values, cmap="Blues")
    ax.set_xticks(range(confusion_like.shape[1]), confusion_like.columns, rotation=25, ha="right")
    ax.set_yticks(range(confusion_like.shape[0]), confusion_like.index)
    ax.set_title("Beslutsmatris baseline vs kf")
    for i in range(confusion_like.shape[0]):
        for j in range(confusion_like.shape[1]):
            ax.text(j, i, int(confusion_like.values[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, shrink=0.9)
    _save_fig(fig, figures_out / "beslutsmatris_baseline_vs_kf.png")

    # 3) KF-positiva förbättringsfall
    improved_mask = (merged["forandring_i_manadskostnad"] < 0) | (merged["forandring_i_kalp"] > 0)
    improved = merged.loc[improved_mask].copy()
    improved_metrics = pd.DataFrame(
        {
            "modell": ["baseline", "kf"],
            "antal_beviljade": [
                int(improved["baseline_beviljad"].sum()),
                int(improved["kf_beviljad"].sum()),
            ],
            "antal_i_forbattringsfall": len(improved),
        }
    )
    improved_metrics["andel_beviljade"] = (
        improved_metrics["antal_beviljade"] / improved_metrics["antal_i_forbattringsfall"]
    )
    improved_metrics.to_csv(metrics_out / "forbattringsfall_beviljandegrad.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(improved_metrics["modell"], improved_metrics["andel_beviljade"], color=["#4C78A8", "#F58518"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Andel beviljade")
    ax.set_title("Beviljandegrad i KF-positiva förbättringsfall")
    _save_fig(fig, figures_out / "forbattringsfall_beviljandegrad.png")

    # 4) Genomsnittlig förändring i månadskostnad/KALP bland beviljade
    approved_stats = pd.DataFrame(
        {
            "modell": ["baseline", "kf"],
            "medel_forandring_i_manadskostnad": [
                merged.loc[merged["baseline_beviljad"] == 1, "forandring_i_manadskostnad"].mean(),
                merged.loc[merged["kf_beviljad"] == 1, "forandring_i_manadskostnad"].mean(),
            ],
            "medel_forandring_i_kalp": [
                merged.loc[merged["baseline_beviljad"] == 1, "forandring_i_kalp"].mean(),
                merged.loc[merged["kf_beviljad"] == 1, "forandring_i_kalp"].mean(),
            ],
        }
    )
    approved_stats.to_csv(metrics_out / "medel_forandring_bland_beviljade.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(approved_stats))
    width = 0.35
    ax.bar(
        [i - width / 2 for i in x],
        approved_stats["medel_forandring_i_manadskostnad"],
        width=width,
        label="forandring_i_manadskostnad",
    )
    ax.bar(
        [i + width / 2 for i in x],
        approved_stats["medel_forandring_i_kalp"],
        width=width,
        label="forandring_i_kalp",
    )
    ax.set_xticks(list(x), approved_stats["modell"])
    ax.set_ylabel("Medelvärde")
    ax.set_title("Medelförändring bland beviljade fall")
    ax.legend()
    _save_fig(fig, figures_out / "medel_forandring_bland_beviljade.png")

    # 5) Beviljandegrad per kundtyp (sysselsättningsstatus)
    by_status = (
        merged.groupby("sysselsattningsstatus", dropna=False)
        .agg(
            antal=("scenario_id", "count"),
            baseline_beviljandegrad=("baseline_beviljad", "mean"),
            kf_beviljandegrad=("kf_beviljad", "mean"),
        )
        .reset_index()
        .sort_values("sysselsattningsstatus")
    )
    by_status.to_csv(metrics_out / "beviljandegrad_per_sysselsattningsstatus.csv", index=False)

    by_status_long = by_status.melt(
        id_vars=["sysselsattningsstatus", "antal"],
        value_vars=["baseline_beviljandegrad", "kf_beviljandegrad"],
        var_name="modell",
        value_name="beviljandegrad",
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    statuses = by_status["sysselsattningsstatus"].tolist()
    idx = range(len(statuses))
    width = 0.4
    baseline_vals = by_status["baseline_beviljandegrad"].tolist()
    kf_vals = by_status["kf_beviljandegrad"].tolist()
    ax.bar([i - width / 2 for i in idx], baseline_vals, width=width, label="baseline")
    ax.bar([i + width / 2 for i in idx], kf_vals, width=width, label="kf")
    ax.set_xticks(list(idx), statuses, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Andel beviljade")
    ax.set_title("Beviljandegrad per sysselsättningsstatus")
    ax.legend()
    _save_fig(fig, figures_out / "beviljandegrad_per_sysselsattningsstatus.png")

    # 6) Beviljandegrad i intervall av förbättring (månadskostnad)
    bins = [-float("inf"), -2000, -500, 500, float("inf")]
    labels = [
        "kraftigt_sankt_manadskostnad",
        "mattligt_sankt_manadskostnad",
        "oforandrad_manadskostnad",
        "hogre_manadskostnad",
    ]
    merged["forbattringsintervall"] = pd.cut(
        merged["forandring_i_manadskostnad"], bins=bins, labels=labels
    )

    by_interval = (
        merged.groupby("forbattringsintervall", dropna=False)
        .agg(
            antal=("scenario_id", "count"),
            baseline_beviljandegrad=("baseline_beviljad", "mean"),
            kf_beviljandegrad=("kf_beviljad", "mean"),
        )
        .reset_index()
    )
    by_interval.to_csv(metrics_out / "beviljandegrad_per_forbattringsintervall.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    intervals = by_interval["forbattringsintervall"].astype(str).tolist()
    idx = range(len(intervals))
    width = 0.4
    ax.bar(
        [i - width / 2 for i in idx],
        by_interval["baseline_beviljandegrad"],
        width=width,
        label="baseline",
    )
    ax.bar(
        [i + width / 2 for i in idx],
        by_interval["kf_beviljandegrad"],
        width=width,
        label="kf",
    )
    ax.set_xticks(list(idx), intervals, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Andel beviljade")
    ax.set_title("Beviljandegrad per förbättringsintervall")
    ax.legend()
    _save_fig(fig, figures_out / "beviljandegrad_per_forbattringsintervall.png")

    merged.to_parquet(metrics_out / "model_comparison_joined.parquet", index=False)

    return {
        "antal_scenarier": n_total,
        "andel_beviljade_baseline": float(approvals.loc[approvals["modell"] == "baseline", "andel_beviljade"].iloc[0]),
        "andel_beviljade_kf": float(approvals.loc[approvals["modell"] == "kf", "andel_beviljade"].iloc[0]),
        "andel_olika_beslut": float(different_decisions_share),
        "forbattringsfall_antal": int(len(improved)),
    }


if __name__ == "__main__":
    summary = analyze_model_differences()
    print("Jämförelse klar.")
    print(summary)
