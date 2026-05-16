import pandas as pd

# Läs in data
scenarios = pd.read_parquet("data/processed/customer_scenarios.parquet")
baseline = pd.read_parquet("models/baseline/baseline_results.parquet")
kf = pd.read_parquet("models/enhanced/kf_results.parquet")

df = scenarios.copy()
df = df.join(baseline[["baseline_beslut"]])
df = df.join(kf[["kf_beslut", "kf_hard_decline", "kf_reason"]])

# Grundläggande förbättringsgrupper
df["improved_kalp"] = df["forandring_i_kalp"] > 0
df["reduced_monthly_cost"] = df["forandring_i_manadskostnad"] < 0
df["positive_kalp_after"] = df["kalp_efter"] > 0

df["kf_positive_case"] = (
    df["improved_kalp"]
    & df["reduced_monthly_cost"]
    & df["positive_kalp_after"]
)

print("Antal scenarier:", len(df))
print("Andel improved_kalp:", df["improved_kalp"].mean())
print("Andel reduced_monthly_cost:", df["reduced_monthly_cost"].mean())
print("Andel positive_kalp_after:", df["positive_kalp_after"].mean())
print("Andel kf_positive_case:", df["kf_positive_case"].mean())

print("\nKF-beslut för kf_positive_case:")
print(pd.crosstab(df["kf_positive_case"], df["kf_beslut"], normalize="index"))

print("\nBaseline vs KF för kf_positive_case:")
print(pd.crosstab(
    df.loc[df["kf_positive_case"], "baseline_beslut"],
    df.loc[df["kf_positive_case"], "kf_beslut"],
    normalize="index"
))

print("\nStudenter med kf_positive_case:")
student_mask = df["sysselsattningsstatus"] == "student"
print(df.loc[student_mask, "kf_positive_case"].mean())

print("\nBeslut för studenter med kf_positive_case:")
student_positive = student_mask & df["kf_positive_case"]
print(pd.crosstab(
    df.loc[student_positive, "baseline_beslut"],
    df.loc[student_positive, "kf_beslut"],
    normalize="index"
))

print("\nVanligaste kf_reason:")
print(df["kf_reason"].value_counts(dropna=False).head(20))