import os
import time
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, Bucketizer, QuantileDiscretizer
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.fpm import FPGrowth

t_start = time.time()

spark = SparkSession.builder \
    .appName("Final_Validation_SeasonalRQ1_TemporalStability") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# ==============================================================================
# 1. PREPROCESSING AUDIT: DUPLICATES, MISSING HOURS & ANOMALY VERIFICATION
# ==============================================================================
pdf_raw = pd.read_parquet("data/processed/homeA_hourly_clean.parquet")
appliance_cols = [
    "FurnaceHRV", "CellarOutlets", "WashingMachine", "FridgeRange",
    "DisposalDishwasher", "KitchenLights", "BedroomOutlets",
    "BedroomLights", "MasterOutlets", "MasterLights", "DuctHeaterHRV"
]

n_loaded = len(pdf_raw)
n_dup_ts = int(pdf_raw.duplicated(subset=["hour_ts"]).sum())
n_dup_rows = int(pdf_raw.duplicated().sum())
n_nulls = int(pdf_raw.isna().sum().sum())

spike_mask = np.zeros(len(pdf_raw), dtype=bool)
for c in appliance_cols:
    spike_mask |= (pdf_raw[c] < 0.0) | (pdf_raw[c] > 50.0)
n_spikes = int(spike_mask.sum())

pdf = pdf_raw[~spike_mask].copy().sort_values("hour_ts").reset_index(drop=True)
pdf["total_kw"] = pdf[appliance_cols].sum(axis=1)
pdf["year"] = pd.to_datetime(pdf["hour_ts"]).dt.year
pdf["month"] = pd.to_datetime(pdf["hour_ts"]).dt.month
pdf["hour"] = pd.to_datetime(pdf["hour_ts"]).dt.hour

print("=== 1. PREPROCESSING & DATA HYGIENE AUDIT ===")
print(f"Theoretical 3-Year Hours (2014-2016) : 26,304")
print(f"Merged Clean Hourly Records Loaded   : {n_loaded:,} (Missing hours dropped: {26304 - n_loaded})")
print(f"Duplicate Timestamps Found           : {n_dup_ts}")
print(f"Exact Duplicate Rows Found           : {n_dup_rows}")
print(f"Remaining Missing/Null Cells         : {n_nulls}")
print(f"Corrupted Sensor Spike Rows (>50 kW) : {n_spikes} (Filtered -> {len(pdf):,} valid rows retained)")

df = spark.createDataFrame(pdf) \
    .withColumn("TimeOfDay",
        F.when((F.col("hour") >= 0) & (F.col("hour") <= 5), "Night")
         .when((F.col("hour") >= 6) & (F.col("hour") <= 11), "Morning")
         .when((F.col("hour") >= 12) & (F.col("hour") <= 17), "Afternoon")
         .otherwise("Evening")) \
    .withColumn("Season",
        F.when(F.col("month").isin([12, 1, 2]), "Winter")
         .when(F.col("month").isin([3, 4, 5]), "Spring")
         .when(F.col("month").isin([6, 7, 8]), "Summer")
         .otherwise("Autumn")) \
    .cache()

# Fit Standardization + K-Means++ strictly on Training Years (2014-2015) to guarantee ZERO LEAKAGE
df_train_raw = df.filter(F.col("year").isin([2014, 2015])).cache()
df_test_raw = df.filter(F.col("year") == 2016).cache()

assembler = VectorAssembler(inputCols=appliance_cols, outputCol="raw_vec")
scaler = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withStd=True, withMean=True)
km = KMeans(featuresCol="scaled_vec", predictionCol="cid", k=4, initMode="k-means||", maxIter=50, seed=42)

df_train_v = assembler.transform(df_train_raw)
scaler_model = scaler.fit(df_train_v)
df_train_s = scaler_model.transform(df_train_v)
km_model = km.fit(df_train_s)

df_train_c = km_model.transform(df_train_s) \
    .withColumn("LoadCluster", F.concat(F.lit("Load_C"), (F.col("cid") + 1).cast("string"))).cache()

df_test_c = km_model.transform(scaler_model.transform(assembler.transform(df_test_raw))) \
    .withColumn("LoadCluster", F.concat(F.lit("Load_C"), (F.col("cid") + 1).cast("string"))).cache()

df_all_c = df_train_c.unionByName(df_test_c).cache()

# ==============================================================================
# 2. HIGH-PRIORITY TASK 1: SEASON-CONDITIONED DISCRETIZATION COMPARISON (RQ1 + RQ3)
# Fits bin boundaries strictly on 2014-2015 training data, mines season-conditioned rules
# ==============================================================================
num_weather_cols = ["temperature", "humidity", "apparentTemperature", "pressure", "windSpeed", "dewPoint"]
n_bins = 4

def confidence_improvement_pruning(rules_df, min_improvement=0.02):
    if rules_df.empty:
        return rules_df, 0.0
    conf_map = {(frozenset(r["antecedent"]), r["consequent"][0]): r["confidence"] for _, r in rules_df.iterrows()}
    keep_mask = []
    for _, r in rules_df.iterrows():
        ant = frozenset(r["antecedent"])
        cons = r["consequent"][0]
        c_full = r["confidence"]
        if len(ant) <= 1:
            keep_mask.append(True)
            continue
        max_sub = 0.0
        for (o_ant, o_cons), o_conf in conf_map.items():
            if o_cons == cons and o_ant < ant and len(o_ant) > 0 and o_conf > max_sub:
                max_sub = o_conf
        keep_mask.append((c_full - max_sub) >= min_improvement)
    pruned = rules_df[keep_mask].copy()
    red_pct = (1.0 - len(pruned) / len(rules_df)) * 100.0
    return pruned, round(red_pct, 2)

def run_seasonal_discretization(method_name, df_tr, df_te):
    t0 = time.time()
    tr_tmp, te_tmp = df_tr, df_te
    item_cols = ["Season", "TimeOfDay", "LoadCluster"]

    if method_name == "Equal-Width":
        for col_name in num_weather_cols:
            stats = tr_tmp.select(F.min(col_name), F.max(col_name)).first()
            lo, hi = float(stats[0]) - 1e-4, float(stats[1]) + 1e-4
            splits = [-float("inf")] + np.linspace(lo, hi, n_bins + 1)[1:-1].tolist() + [float("inf")]
            b_col = f"{col_name}_ew"
            buck = Bucketizer(splits=splits, inputCol=col_name, outputCol=b_col)
            tr_tmp = buck.transform(tr_tmp).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EW"), F.col(b_col).cast("int").cast("string")))
            te_tmp = buck.transform(te_tmp).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EW"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    elif method_name == "Equal-Frequency":
        for col_name in num_weather_cols:
            b_col = f"{col_name}_ef"
            qd = QuantileDiscretizer(numBuckets=n_bins, inputCol=col_name, outputCol=b_col, relativeError=0.01).fit(tr_tmp)
            tr_tmp = qd.transform(tr_tmp).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EF"), F.col(b_col).cast("int").cast("string")))
            te_tmp = qd.transform(te_tmp).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EF"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    elif method_name == "Clustering-Based":
        for col_name in num_weather_cols:
            v_col, b_col = f"{col_name}_v", f"{col_name}_km"
            va = VectorAssembler(inputCols=[col_name], outputCol=v_col)
            tr_v = va.transform(tr_tmp)
            te_v = va.transform(te_tmp)
            km1d = KMeans(featuresCol=v_col, predictionCol=b_col, k=n_bins, maxIter=20, seed=42).fit(tr_v)
            tr_tmp = km1d.transform(tr_v).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_KM"), F.col(b_col).cast("int").cast("string")))
            te_tmp = km1d.transform(te_v).withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_KM"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    tr_tx = tr_tmp.withColumn("items", F.array(*item_cols))
    te_tx = te_tmp.withColumn("items", F.array(*item_cols))

    # Mine season-stratified rules across the 4 seasons
    all_season_rules = []
    for s_name in ["Winter", "Spring", "Summer", "Autumn"]:
        sub_s = tr_tx.filter(F.col("Season") == s_name)
        fp = FPGrowth(itemsCol="items", minSupport=0.08, minConfidence=0.75)
        r_s = fp.fit(sub_s).associationRules.filter(
            (F.size(F.col("consequent")) == 1) &
            (F.col("consequent")[0].startswith("Load_C")) &
            (F.col("lift") > 1.05)
        ).toPandas()
        if not r_s.empty:
            r_s["Season"] = s_name
            all_season_rules.append(r_s)

    r_combined = pd.concat(all_season_rules, ignore_index=True) if all_season_rules else pd.DataFrame()
    pruned_r, red_pct = confidence_improvement_pruning(r_combined, min_improvement=0.02)
    elapsed = time.time() - t0

    return {
        "Discretization_Method": method_name,
        "Raw_Seasonal_Rules": len(r_combined),
        "Pruned_Rules_Delta002": len(pruned_r),
        "Redundancy_Removed_Pct": red_pct,
        "Avg_Confidence": round(pruned_r["confidence"].mean(), 4) if len(pruned_r) > 0 else 0.0,
        "Max_Confidence": round(pruned_r["confidence"].max(), 4) if len(pruned_r) > 0 else 0.0,
        "Avg_Lift": round(pruned_r["lift"].mean(), 4) if len(pruned_r) > 0 else 0.0,
        "Runtime_s": round(elapsed, 2)
    }, tr_tx, te_tx

rq1_seasonal_rows = []
tr_tx_map, te_tx_map = {}, {}
for m in ["Equal-Width", "Equal-Frequency", "Clustering-Based"]:
    summary, tr_out, te_out = run_seasonal_discretization(m, df_train_c, df_test_c)
    rq1_seasonal_rows.append(summary)
    tr_tx_map[m] = tr_out
    te_tx_map[m] = te_out

df_rq1_seasonal = pd.DataFrame(rq1_seasonal_rows)
print("\n=== 2. RQ1 & RQ3: SEASON-CONDITIONED DISCRETIZATION COMPARISON (Zero-Leakage Train Fit) ===")
print(df_rq1_seasonal.to_string(index=False))

# ==============================================================================
# 3. HIGH-PRIORITY TASK 2: TEMPORAL STABILITY ANALYSIS ACROSS 2014, 2015, AND 2016
# Measures rule persistence (Jaccard overlap) & confidence drift across consecutive years
# ==============================================================================
df_ef_all = tr_tx_map["Equal-Frequency"].unionByName(te_tx_map["Equal-Frequency"]).cache()

yearly_rule_sets = {}
yearly_conf_maps = {}
for yr in [2014, 2015, 2016]:
    sub_yr = df_ef_all.filter(F.col("year") == yr)
    fp_yr = FPGrowth(itemsCol="items", minSupport=0.05, minConfidence=0.70)
    r_yr = fp_yr.fit(sub_yr).associationRules.filter(
        (F.size(F.col("consequent")) == 1) &
        (F.col("consequent")[0].startswith("Load_C")) &
        (F.col("lift") > 1.05)
    ).toPandas()
    r_keys = set((tuple(sorted(r["antecedent"])), r["consequent"][0]) for _, r in r_yr.iterrows())
    c_map = {(tuple(sorted(r["antecedent"])), r["consequent"][0]): r["confidence"] for _, r in r_yr.iterrows()}
    yearly_rule_sets[yr] = r_keys
    yearly_conf_maps[yr] = c_map

stability_rows = []
for y1, y2 in [(2014, 2015), (2015, 2016), (2014, 2016)]:
    s1, s2 = yearly_rule_sets[y1], yearly_rule_sets[y2]
    inter = s1 & s2
    union = s1 | s2
    jaccard = (len(inter) / len(union) * 100.0) if len(union) > 0 else 0.0
    if len(inter) > 0:
        drifts = [abs(yearly_conf_maps[y1][k] - yearly_conf_maps[y2][k]) for k in inter]
        mean_drift = float(np.mean(drifts))
    else:
        mean_drift = 0.0
    stability_rows.append({
        "Year_Comparison": f"{y1} -> {y2}",
        f"Rules_{y1}": len(s1),
        f"Rules_{y2}": len(s2),
        "Shared_Persistent_Rules": len(inter),
        "Jaccard_Stability_Pct": round(jaccard, 2),
        "Mean_Confidence_Drift": round(mean_drift, 4)
    })

df_stability = pd.DataFrame(stability_rows)
print("\n=== 3. TEMPORAL STABILITY ANALYSIS ACROSS 2014, 2015, AND 2016 ===")
print(df_stability.to_string(index=False))

# ==============================================================================
# 4. ZERO-LEAKAGE NEXT-DAY DEMAND FORECAST VERIFICATION (COVERED VS FALLBACK BREAKDOWN)
# ==============================================================================
pdf_tr_daily = tr_tx_map["Equal-Frequency"].select("hour_ts", "total_kw", "items").toPandas()
pdf_te_daily = te_tx_map["Equal-Frequency"].select("hour_ts", "total_kw", "items").toPandas()

def build_daily_df(p_in, q33_val, q66_val):
    p_in["date"] = pd.to_datetime(p_in["hour_ts"]).dt.date
    d = p_in.groupby("date").agg(
        daily_kw=("total_kw", "sum"),
        day_items=("items", lambda lists: sorted(list(set(i for sub in lists for i in sub if not i.startswith("Load_C")))))
    ).reset_index().sort_values("date").reset_index(drop=True)
    d["next_day_kw"] = d["daily_kw"].shift(-1)
    d = d.dropna(subset=["next_day_kw"]).reset_index(drop=True)
    d["target"] = d["next_day_kw"].apply(lambda v: "Low" if v <= q33_val else ("Med" if v <= q66_val else "High"))
    return d

# Compute demand thresholds strictly on 2014-2015 training data
tmp_tr_dates = pdf_tr_daily.copy()
tmp_tr_dates["date"] = pd.to_datetime(tmp_tr_dates["hour_ts"]).dt.date
tr_daily_sums = tmp_tr_dates.groupby("date")["total_kw"].sum()
q33_train, q66_train = np.quantile(tr_daily_sums, [0.333, 0.667])

train_daily = build_daily_df(pdf_tr_daily, q33_train, q66_train)
test_daily = build_daily_df(pdf_te_daily, q33_train, q66_train)

age_days = np.arange(len(train_daily) - 1, -1, -1)

def mine_forecast_rules(df_tr, decay_lambda=0.003, min_sup=0.08, min_conf=0.55, prune_delta=0.02):
    weights = np.exp(-decay_lambda * age_days)
    total_w = np.sum(weights)
    ant_w, pair_w = {}, {}
    for idx, row in df_tr.iterrows():
        w = weights[idx]
        items = row["day_items"]
        tgt = row["target"]
        cands = [(it,) for it in items] + list(combinations(items, 2))
        for c in cands:
            ant_w[c] = ant_w.get(c, 0.0) + w
            pair_w[(c, tgt)] = pair_w.get((c, tgt), 0.0) + w
    rows = []
    for (ant, tgt), pw in pair_w.items():
        sup, conf = pw / total_w, pw / ant_w[ant]
        if sup >= min_sup and conf >= min_conf:
            rows.append({"ant": ant, "tgt": tgt, "sup": sup, "conf": conf})
    r_df = pd.DataFrame(rows)
    if r_df.empty or prune_delta <= 0:
        return r_df
    c_lookup = {(r["ant"], r["tgt"]): r["conf"] for _, r in r_df.iterrows()}
    keep = []
    for _, r in r_df.iterrows():
        ant, tgt, c_full = r["ant"], r["tgt"], r["conf"]
        if len(ant) == 1:
            keep.append(True)
        else:
            sub_max = max(c_lookup.get(((it,), tgt), 0.0) for it in ant)
            keep.append((c_full - sub_max) >= prune_delta)
    return r_df[keep].reset_index(drop=True)

def detailed_forecast_eval(r_df, df_te, default_cls):
    r_sorted = r_df.sort_values(by=["conf", "sup"], ascending=False) if not r_df.empty else pd.DataFrame()
    cov_total, cov_correct = 0, 0
    fb_total, fb_correct = 0, 0
    for _, row in df_te.iterrows():
        d_set = set(row["day_items"])
        pred = None
        if not r_sorted.empty:
            for _, r in r_sorted.iterrows():
                if set(r["ant"]).issubset(d_set):
                    pred = r["tgt"]
                    break
        if pred is not None:
            cov_total += 1
            if pred == row["target"]:
                cov_correct += 1
        else:
            fb_total += 1
            if default_cls == row["target"]:
                fb_correct += 1
    n_te = len(df_te)
    return {
        "Rules": len(r_df),
        "Covered_Days": f"{cov_total}/{n_te} ({cov_total/n_te*100:.1f}%)",
        "Rule_Matched_Acc_Pct": round(cov_correct / cov_total * 100, 2) if cov_total > 0 else 0.0,
        "Fallback_Days": f"{fb_total}/{n_te} ({fb_total/n_te*100:.1f}%)",
        "Fallback_Acc_Pct": round(fb_correct / fb_total * 100, 2) if fb_total > 0 else 0.0,
        "Overall_Accuracy_Pct": round((cov_correct + fb_correct) / n_te * 100, 2)
    }

majority_train = train_daily["target"].mode()[0]
forecast_audit = []
for name, lam, delta in [
    ("1. Uniform (No Recency, No Pruning)", 0.0, 0.0),
    ("2. Uniform + Pruning [3]", 0.0, 0.02),
    ("3. Recency-Weighted Only [4]", 0.003, 0.0),
    ("4. Combined: Recency + Pruning [3]+[4]", 0.003, 0.02)
]:
    r_m = mine_forecast_rules(train_daily, decay_lambda=lam, prune_delta=delta)
    metrics = detailed_forecast_eval(r_m, test_daily, majority_train)
    forecast_audit.append({"Model_Variant": name, **metrics})

df_forecast_audit = pd.DataFrame(forecast_audit)
print("\n=== 4. ZERO-LEAKAGE 2016 NEXT-DAY FORECAST AUDIT (Covered vs. Fallback Breakdown) ===")
print(f"Training Majority Fallback Class (2014-2015): '{majority_train}' (q33={q33_train:.2f} kWh, q66={q66_train:.2f} kWh)")
print(df_forecast_audit.to_string(index=False))

# Save all validation tables & figure
os.makedirs("results/validation", exist_ok=True)
df_rq1_seasonal.to_csv("results/validation/rq1_seasonal_discretization.csv", index=False)
df_stability.to_csv("results/validation/temporal_stability_2014_2016.csv", index=False)
df_forecast_audit.to_csv("results/validation/nextday_forecast_breakdown.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
x = np.arange(len(df_rq1_seasonal))
w = 0.35
axes[0].bar(x - w/2, df_rq1_seasonal["Raw_Seasonal_Rules"], width=w, label="Before Pruning", color="#95a5a6")
axes[0].bar(x + w/2, df_rq1_seasonal["Pruned_Rules_Delta002"], width=w, label="After Conf-Pruning [3]", color="#2ecc71")
axes[0].set_xticks(x)
axes[0].set_xticklabels(df_rq1_seasonal["Discretization_Method"])
axes[0].set_title("RQ1 (Season-Conditioned): Rules Before vs. After Pruning", fontsize=10.5, fontweight="bold")
axes[0].set_ylabel("Mined Rules Count")
axes[0].legend()

axes[1].bar(df_stability["Year_Comparison"], df_stability["Jaccard_Stability_Pct"], color=["#3498db", "#9b59b6", "#e67e22"], width=0.45)
axes[1].set_title("Temporal Rule Stability Across Years (Jaccard Similarity %)", fontsize=10.5, fontweight="bold")
axes[1].set_ylabel("Rule Persistence (%)")
axes[1].set_ylim(0, 100)
for idx, val in enumerate(df_stability["Jaccard_Stability_Pct"]):
    axes[1].text(idx, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("results/figures/fig4_seasonal_rq1_and_stability.png", dpi=300)
plt.close()

print(f"\nAll Validation & Stability Experiments Complete in {time.time() - t_start:.2f}s!")
spark.stop()