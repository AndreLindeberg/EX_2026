# EXkod — beslutsmodeller för lånescenarier

Kodbas för examensarbete som jämför en **baseline**-kreditmodell med en **KF-förbättrad** modell på syntetiska kundscenarier (refinansiering). Resultat sparas som Parquet och CSV/PNG under `reports/`.

## Projektstruktur

```
EXkod/
├── src/
│   ├── baseline_model/          # Regelbaserad baseline
│   ├── enhanced_model/          # KF-inspirerad modell
│   └── common/                  # Jämförelse, metrics och illustrativa scenarier
├── tests/                       # Ad hoc-analys / diagnostik
├── data/
│   └── processed/               # customer_scenarios.parquet (ingår ej i repo om gitignored)
├── docs/                        # model_vari.xlsx — variabelspec per modell
├── models/
│   ├── baseline/                # baseline_results.parquet
│   └── enhanced/                # kf_results.parquet
├── reports/
│   ├── metrics/                 # CSV + model_comparison_joined.parquet
│   └── figures/                 # Grafer och representativa_scenarier/
├── requirements.txt
└── README.md
```

## Moduler (`src/`)

### `baseline_model/run_baseline_model.py`

Läser `data/processed/customer_scenarios.parquet` och `docs/model_vari.xlsx`, väljer kolumner för baseline enligt specifikationen (`modell` innehåller `"bas"`), och tillämpar **regelbaserade beslut** (`bevilja`, `manuell_granskning`, `avslag`) med tyngdpunkt på sysselsättning, skuldkvot, belåningsgrad, KALP och betalningsanmärkning. Beräknar en **baseline_riskpoang**. Skriver `models/baseline/baseline_results.parquet`.

### `enhanced_model/run_kf_model.py`

Samma indata och mönster som baseline, men med KF-kolumner från spec (`"kf"`). Beslutslogiken bygger på **förbättringsfall** (KALP/månadskostnad före–efter), **hårda stopp** för extrema risker, och differentierad hantering av t.ex. arbetslös och provanställd. Utdata inkluderar `kf_beslut`, `kf_riskpoang`, flaggor för hårt avslag/förbättringsfall och `kf_reason`. Skriver `models/enhanced/kf_results.parquet`.

### `common/compare_models.py`

Funktionen `analyze_model_differences` slår ihop scenarier med baseline- och KF-resultat, räknar **andel beviljade**, **beslutskombinationer**, **beslutsmatris**, mått för **KF-positiva förbättringsfall**, medelförändringar bland beviljade, beviljandegrad per **sysselsättningsstatus** och per **förbättringsintervall** (månadskostnad). Sparar CSV under `reports/metrics/`, PNG under `reports/figures/` och en sammanslagen Parquet `model_comparison_joined.parquet` för vidare analys.

### `common/build_metrics_dataframe.py`

Samlar befintliga metrics-CSV från `reports/metrics/` till en **end presentationstabell** (`metrics_presentation_dataframe.csv` och motsvarande `.xlsx` med flikar).

### `common/extract_representative_scenarios.py` och `common/generate_scenarios.py`

Väljer **exempelscenarier** (student och pensionär) där baseline säger avslag men KF beviljar, med krav på tydlig KALP efter refinansiering och lägre total lånekostnad. Exporterar `utvalda_scenarier.csv` och stapeldiagram (KALP och månadskostnad före/efter) under `reports/figures/representativa_scenarier/`. Kräver att `compare_models` redan har skapat `model_comparison_joined.parquet`.

*(De två filerna har i praktiken samma innehåll — använd den du vill som entrépunkt, eller städa bort en dubblett vid tillfälle.)*

## Tester / skript (`tests/`)

### `tests/diagnose_kf_vs_basline.py`

Enkel **utforskande diagnostik**: läser scenarier och modellresultat, bygger indikatorer för förbättringsfall och skriver ut korsstabeller och vanligaste `kf_reason`. Körs som vanligt Python-skript från projektroten (sökvägar är relativa).

## Rekommenderad körordning

Kör skripten från **projektroten** (mappen där `README.md` ligger).

1. Säkerställ `data/processed/customer_scenarios.parquet` och `docs/model_vari.xlsx`.
2. `python src/baseline_model/run_baseline_model.py`
3. `python src/enhanced_model/run_kf_model.py`
4. `python src/common/compare_models.py`
5. Valfritt: `python src/common/build_metrics_dataframe.py`
6. Valfritt: `python src/common/extract_representative_scenarios.py` (eller `generate_scenarios.py` — samma logik)

## Miljö

Installera beroenden med:

```bash
pip install -r requirements.txt
```

Huvudberoenden: pandas, numpy, openpyxl, pyarrow, matplotlib, jupyter.
