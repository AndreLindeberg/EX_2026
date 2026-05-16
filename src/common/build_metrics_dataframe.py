from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_metrics_dataframe(metrics_dir: Path | None = None) -> Dict[str, str]:
    root = _project_root()
    base = metrics_dir or (root / "reports" / "metrics")

    files = {
        "andel_beviljade_per_modell": base / "andel_beviljade_per_modell.csv",
        "andel_olika_beslut": base / "andel_olika_beslut.csv",
        "beslutskombinationer": base / "beslutskombinationer.csv",
        "beslutsmatris_baseline_vs_kf": base / "beslutsmatris_baseline_vs_kf.csv",
        "forbattringsfall_beviljandegrad": base / "forbattringsfall_beviljandegrad.csv",
        "medel_forandring_bland_beviljade": base / "medel_forandring_bland_beviljade.csv",
        "beviljandegrad_per_sysselsattningsstatus": base / "beviljandegrad_per_sysselsattningsstatus.csv",
        "beviljandegrad_per_forbattringsintervall": base / "beviljandegrad_per_forbattringsintervall.csv",
    }

    frames = []
    for metric_name, file_path in files.items():
        df = pd.read_csv(file_path)
        df.insert(0, "metric_name", metric_name)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)

    csv_out = base / "metrics_presentation_dataframe.csv"
    xlsx_out = base / "metrics_presentation_dataframe.xlsx"

    combined.to_csv(csv_out, index=False)

    with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="all_metrics", index=False)
        for metric_name, file_path in files.items():
            pd.read_csv(file_path).to_excel(writer, sheet_name=metric_name[:31], index=False)

    return {"csv": str(csv_out), "xlsx": str(xlsx_out), "rows": str(len(combined))}


if __name__ == "__main__":
    outputs = build_metrics_dataframe()
    print("Skapade samlad metrics-dataframe.")
    print(outputs)
