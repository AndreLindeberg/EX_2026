from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MIN_KALP_EFTER = 4000


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _pensionar_demografi(df: pd.DataFrame) -> pd.Series:
    return (
        (df["sysselsattningsstatus"] == "pensionar")
        & (df["inkomst"].between(12000, 30000))
        & (df["boendekostnad"].between(2500, 9000))
        & (df["skuldkvot_efter"] < 4.5)
        & (df["belaningsgrad_efter"] < 0.70)
    )


def main() -> None:
    root = _project_root()
    input_path = root / "reports" / "metrics" / "model_comparison_joined.parquet"
    out_dir = root / "reports" / "figures" / "representativa_scenarier"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)

    # Scenarierna tolkas som refinansieringsscenarier.
    # Befintliga lån antas lösas och ersättas av det nya lånet.
    # Därför jämförs nuvarande total lånekostnad med ny total lånekostnad.
    #
    # För att scenariot ska vara mer realistiskt krävs också en tydlig
    # marginal efter refinansiering. Det räcker alltså inte att KALP efter
    # bara är svagt positiv.
    candidates = df[
        (df["baseline_beslut"] == "avslag")
        & (df["kf_beslut"] == "bevilja")
        & (df["kalp_fore"] < 0)
        & (df["kalp_efter"] >= MIN_KALP_EFTER)
        & (df["forandring_i_manadskostnad"] < 0)
    ].copy()

    keys = [
        "scenario_id",
        "sysselsattningsstatus",
        "inkomst",
        "utgifter",
        "boendekostnad",
        "antal_befintliga_lan",
        "summa_befintliga_lan",
        "lanebelopp",
        "aterbetalningstid",
        "nuvarande_bostadsvarde",
        "nytt_bostadsvarde",
        "skuldkvot_fore",
        "skuldkvot_efter",
        "belaningsgrad_fore",
        "belaningsgrad_efter",
        "amorteringskrav_fore",
        "amorteringskrav_efter",
        "nuvarande_total_manadskostnad_lan",
        "ny_total_manadskostnad_lan",
        "forandring_i_manadskostnad",
        "kalp_fore",
        "kalp_efter",
        "forandring_i_kalp",
        "baseline_beslut",
        "kf_beslut",
    ]

    student_candidates = candidates[
        (candidates["sysselsattningsstatus"] == "student")
        & (candidates["inkomst"].between(12000, 25000))
        & (candidates["boendekostnad"].between(2500, 8000))
        & (candidates["skuldkvot_efter"] < 4.5)
        & (candidates["belaningsgrad_efter"] < 0.70)
    ].copy()

    pensioner_candidates = candidates[_pensionar_demografi(candidates)].copy()
    pensioner_relaxed_note = None

    if pensioner_candidates.empty:
        # I simulerade data kan ingen pensionär uppfylla både KALP före < 0 och
        # KALP efter ≥ MIN_KALP_EFTER. Då behålls minimikravet efter samt lägre
        # lånekostnad, men kravet på negativ KALP före släpps för pensionär.
        loose = df[
            (df["baseline_beslut"] == "avslag")
            & (df["kf_beslut"] == "bevilja")
            & (df["kalp_efter"] >= MIN_KALP_EFTER)
            & (df["forandring_i_manadskostnad"] < 0)
        ]
        pensioner_candidates = loose[_pensionar_demografi(loose)].copy()
        if not pensioner_candidates.empty:
            pensioner_candidates = (
                pensioner_candidates.assign(
                    _prio=(pensioner_candidates["kalp_fore"] < 0).astype(int)
                )
                .sort_values(["_prio", "forandring_i_kalp"], ascending=[False, False])
                .drop(columns=["_prio"])
            )
            pensioner_relaxed_note = (
                "Pensionär: inget scenario med KALP före < 0 uppfyllde "
                f"KALP efter >= {MIN_KALP_EFTER}; väljer pensionär med "
                "samma minimikrav efter och lägre lånekostnad."
            )

    if student_candidates.empty:
        raise ValueError("Inga rimliga studentscenarier hittades. Justera filtren.")

    if pensioner_candidates.empty:
        raise ValueError("Inga rimliga pensionärsscenarier hittades. Justera filtren.")

    student = (
        student_candidates.sort_values("forandring_i_kalp", ascending=False).iloc[0]
    )
    pensioner = pensioner_candidates.iloc[0]

    if pensioner_relaxed_note:
        print(pensioner_relaxed_note)

    selected = pd.DataFrame([student[keys], pensioner[keys]])
    selected.to_csv(out_dir / "utvalda_scenarier.csv", index=False)

    for row, name in [(student, "student"), (pensioner, "pensionar")]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))

        axes[0].bar(
            ["Före", "Efter"],
            [
                row["nuvarande_total_manadskostnad_lan"],
                row["ny_total_manadskostnad_lan"],
            ],
            color=["#4C78A8", "#F58518"],
        )
        axes[0].set_title("Total manadskostnad lan")
        axes[0].set_ylabel("SEK/manad")

        axes[1].bar(
            ["Före", "Efter"],
            [
                row["kalp_fore"],
                row["kalp_efter"],
            ],
            color=["#54A24B", "#E45756"],
        )
        axes[1].set_title("KALP")
        axes[1].set_ylabel("SEK/manad")

        scenario_id = int(row["scenario_id"])
        fig.suptitle(f"Scenario {scenario_id} ({name})")
        fig.tight_layout()
        fig.savefig(out_dir / f"scenario_{name}_{scenario_id}.png", dpi=150)
        plt.close(fig)

    print("STUDENT")
    print(student[keys].to_string())

    print("\nPENSIONÄR")
    print(pensioner[keys].to_string())

    print(f"\nFiler sparade i: {out_dir}")


if __name__ == "__main__":
    main()
