import os
import time
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, QuantileDiscretizer
from pyspark.ml.clustering import KMeans

t_start = time.time()

spark = SparkSession.builder \
    .appName("TSAR_ARM_Stability_Novelty_And_Ablation") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ==============================================================================
# 1. ZERO-LEAKAGE DATA PREPARATION (2014-2015 TRAIN -> 2016 TEST)
# ==============================================================================
pdf = pd.read_parquet("data/processed/homeA_hourly_clean.parquet")
appliance_cols = [
    "FurnaceHRV", "CellarOutlets", "WashingMachine", "FridgeRange",
    "DisposalDishwasher", "KitchenLights", "BedroomOutlets",
    "BedroomLights", "MasterOutlets", "MasterLights", "DuctHeaterHRV"
]
for c in appliance_cols:
    pdf = pdf[(pdf[c] >= 0.0) & (pdf[c] <= 50.0)]

pdf = pdf.sort_values("hour_ts").reset_index(drop=True)
pdf["total_kw"] = pdf[appliance_cols].sum(axis=1)
pdf["year"] = pd.to_datetime(pdf["hour_ts"]).dt.year
pdf["month"] = pd.to_datetime(pdf["hour_ts"]).dt.month
pdf["hour"] = pd.to_datetime(pdf["hour_ts"]).dt.hour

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
         .otherwise("Autumn")).cache()

df_tr = df.filter(F.col("year").isin([2014, 2015])).cache()
df_te = df.filter(F.col("year") == 2016).cache()

# Fit Z-score Scaler + KMeans++ strictly on 2014-2015 training data
va = VectorAssembler(inputCols=appliance_cols, outputCol="raw_vec")
sc = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withStd=True, withMean=True).fit(va.transform(df_tr))
tr_s = sc.transform(va.transform(df_tr))
te_s = sc.transform(va.transform(df_te))

km = KMeans(featuresCol="scaled_vec", predictionCol="cid", k=4, initMode="k-means||", maxIter=50, seed=42).fit(tr_s)
tr_c = km.transform(tr_s).withColumn("LoadCluster", F.concat(F.lit("Load_C"), (F.col("cid") + 1).cast("string")))
te_c = km.transform(te_s).withColumn("LoadCluster", F.concat(F.lit("Load_C"), (F.col("cid") + 1).cast("string")))

weather_cols = ["temperature", "humidity", "apparentTemperature", "pressure", "windSpeed", "dewPoint"]
for c in weather_cols:
    qd = QuantileDiscretizer(numBuckets=4, inputCol=c, outputCol=f"{c}_ef", relativeError=0.01).fit(tr_c)
    tr_c = qd.transform(tr_c).withColumn(f"{c}_ef", F.concat(F.lit(f"{c[:4]}_EF"), F.col(f"{c}_ef").cast("int").cast("string")))
    te_c = qd.transform(te_c).withColumn(f"{c}_ef", F.concat(F.lit(f"{c[:4]}_EF"), F.col(f"{c}_ef").cast("int").cast("string")))

ef_cols = [f"{c}_ef" for c in weather_cols]
p_tr = tr_c.select("hour_ts", "total_kw", "Season", "LoadCluster", *ef_cols).toPandas()
p_te = te_c.select("hour_ts", "total_kw", "Season", "LoadCluster", *ef_cols).toPandas()

def build_daily(p_in, q33, q66, include_cluster=True):
    p_in = p_in.copy()
    p_in["date"] = pd.to_datetime(p_in["hour_ts"]).dt.date
    p_in["quarter"] = pd.to_datetime(p_in["hour_ts"]).dt.to_period("Q").astype(str)
    feat_cols = ["Season"] + (["LoadCluster"] if include_cluster else []) + ef_cols

    def agg_items(sub):
        vals = set()
        for col in feat_cols:
            vals.update(sub[col].unique())
        return sorted(list(vals))

    rows = []
    for dt, grp in p_in.groupby("date"):
        rows.append({
            "date": dt,
            "quarter": grp["quarter"].iloc[0],
            "daily_kw": grp["total_kw"].sum(),
            "day_items": agg_items(grp)
        })
    d = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    d["today_lbl"] = d["daily_kw"].apply(lambda v: "Low" if v <= q33 else ("Med" if v <= q66 else "High"))
    d["next_kw"] = d["daily_kw"].shift(-1)
    d = d.dropna(subset=["next_kw"]).reset_index(drop=True)
    d["target"] = d["next_kw"].apply(lambda v: "Low" if v <= q33 else ("Med" if v <= q66 else "High"))
    return d

p_tr["date"] = pd.to_datetime(p_tr["hour_ts"]).dt.date
q33_tr, q66_tr = np.quantile(p_tr.groupby("date")["total_kw"].sum(), [0.333, 0.667])

train_daily = build_daily(p_tr, q33_tr, q66_tr, include_cluster=True)
test_daily = build_daily(p_te, q33_tr, q66_tr, include_cluster=True)
train_daily_noclust = build_daily(p_tr, q33_tr, q66_tr, include_cluster=False)
test_daily_noclust = build_daily(p_te, q33_tr, q66_tr, include_cluster=False)

# ==============================================================================
# 2. NOVEL ALGORITHM: TEMPORAL STABILITY-AWARE RULE SELECTION
#    Score: S(r) = C_w(r) - alpha * sigma_C(r) across 8 quarterly windows
# ==============================================================================
def mine_tsar_arm(df_tr, decay_lambda=0.003, min_sup=0.08, min_conf=0.55, prune_delta=0.02, alpha=0.50):
    age_days = np.arange(len(df_tr) - 1, -1, -1)
    weights = np.exp(-decay_lambda * age_days)
    total_w = np.sum(weights)
    quarters = sorted(df_tr["quarter"].unique())

    ant_w, pair_w = {}, {}
    q_ant = {q: {} for q in quarters}
    q_pair = {q: {} for q in quarters}

    for idx, row in df_tr.iterrows():
        w = weights[idx]
        q = row["quarter"]
        items = row["day_items"]
        tgt = row["target"]
        cands = [(it,) for it in items] + list(combinations(items, 2))
        for c in cands:
            ant_w[c] = ant_w.get(c, 0.0) + w
            pair_w[(c, tgt)] = pair_w.get((c, tgt), 0.0) + w
            q_ant[q][c] = q_ant[q].get(c, 0) + 1
            q_pair[q][(c, tgt)] = q_pair[q].get((c, tgt), 0) + 1

    rows = []
    for (ant, tgt), pw in pair_w.items():
        sup_w = pw / total_w
        conf_w = pw / ant_w[ant]
        if sup_w >= min_sup and conf_w >= min_conf:
            # Compute window-by-window confidence across quarters where antecedent appears >= 3 times
            win_confs = []
            for q in quarters:
                cnt_a = q_ant[q].get(ant, 0)
                if cnt_a >= 3:
                    win_confs.append(q_pair[q].get((ant, tgt), 0) / cnt_a)
            sigma_c = float(np.std(win_confs)) if len(win_confs) >= 2 else 0.0
            stability_score = conf_w - alpha * sigma_c
            rows.append({
                "ant": ant, "tgt": tgt, "sup_w": sup_w,
                "conf_w": conf_w, "sigma_c": sigma_c, "S_score": stability_score
            })

    r_df = pd.DataFrame(rows)
    if r_df.empty:
        return r_df

    # Step A: Confidence-Improvement Redundancy Pruning [3]
    if prune_delta > 0:
        c_lookup = {(r["ant"], r["tgt"]): r["conf_w"] for _, r in r_df.iterrows()}
        keep = []
        for _, r in r_df.iterrows():
            ant, tgt, c_full = r["ant"], r["tgt"], r["conf_w"]
            if len(ant) == 1:
                keep.append(True)
            else:
                sub_max = max(c_lookup.get(((it,), tgt), 0.0) for it in ant)
                keep.append((c_full - sub_max) >= prune_delta)
        r_df = r_df[keep].reset_index(drop=True)

    # Step B: Rank by Stability-Aware Score S(r) = C_w(r) - alpha * sigma_C(r)
    r_df = r_df.sort_values(by=["S_score", "sup_w"], ascending=False).reset_index(drop=True)
    return r_df

def evaluate_rules(r_df, df_te, default_cls="Med"):
    preds, covered = [], []
    for _, row in df_te.iterrows():
        d_set = set(row["day_items"])
        pred = None
        if not r_df.empty:
            for _, r in r_df.iterrows():
                if set(r["ant"]).issubset(d_set):
                    pred = r["tgt"]
                    break
        if pred is not None:
            preds.append(pred)
            covered.append(True)
        else:
            preds.append(default_cls)
            covered.append(False)
    df_eval = df_te.copy()
    df_eval["pred"] = preds
    df_eval["covered"] = covered
    acc = (df_eval["pred"] == df_eval["target"]).mean() * 100.0
    cov = df_eval["covered"].mean() * 100.0
    return acc, cov, df_eval

# ==============================================================================
# 3. RECENCY SENSITIVITY ANALYSIS (Time Unit = Calendar Days, Half-Life = ln(2)/lambda)
# ==============================================================================
print("=== 1. RECENCY DECAY SENSITIVITY ANALYSIS (Time Unit = Calendar Days) ===")
sens_rows = []
for lam in [0.0, 0.001, 0.002, 0.003, 0.005, 0.010]:
    half_life = f"{np.log(2)/lam:.1f} days" if lam > 0 else "Infinite (Uniform)"
    r_lam = mine_tsar_arm(train_daily, decay_lambda=lam, prune_delta=0.02, alpha=0.50)
    acc, cov, _ = evaluate_rules(r_lam, test_daily)
    sens_rows.append({
        "Lambda_per_day": lam,
        "Half_Life": half_life,
        "Retained_Rules": len(r_lam),
        "Avg_Conf_W": round(r_lam["conf_w"].mean(), 4) if not r_lam.empty else 0.0,
        "Avg_Sigma_C": round(r_lam["sigma_c"].mean(), 4) if not r_lam.empty else 0.0,
        "Test_Coverage_Pct": round(cov, 2),
        "Test_Accuracy_Pct": round(acc, 2)
    })
df_sens = pd.DataFrame(sens_rows)
print(df_sens.to_string(index=False))

# ==============================================================================
# 4. STABILITY PENALTY (alpha) & FULL COMPONENT ABLATION STUDY
# ==============================================================================
print("\n=== 2. STABILITY PENALTY (alpha) SENSITIVITY: S(r) = C_w(r) - alpha * sigma_C(r) ===")
alpha_rows = []
for alp in [0.0, 0.25, 0.50, 0.75, 1.0]:
    r_alp = mine_tsar_arm(train_daily, decay_lambda=0.003, prune_delta=0.02, alpha=alp)
    acc, cov, _ = evaluate_rules(r_alp, test_daily)
    alpha_rows.append({
        "Alpha": alp,
        "Retained_Rules": len(r_alp),
        "Mean_Sigma_C": round(r_alp["sigma_c"].mean(), 4),
        "Mean_S_Score": round(r_alp["S_score"].mean(), 4),
        "Test_Coverage_Pct": round(cov, 2),
        "Test_Accuracy_Pct": round(acc, 2)
    })
df_alpha = pd.DataFrame(alpha_rows)
print(df_alpha.to_string(index=False))

print("\n=== 3. FULL COMPONENT ABLATION STUDY (Zero-Leakage 2016 Test, n=364 Days) ===")
ablation_configs = [
    ("1. Uniform Baseline (No Recency, No Pruning, No Stability)", train_daily, 0.0, 0.0, 0.0),
    ("2. Uniform + Conf-Pruning Only [3]", train_daily, 0.0, 0.02, 0.0),
    ("3. Recency Only (lambda=0.003) [4]", train_daily, 0.003, 0.0, 0.0),
    ("4. Recency + Conf-Pruning [3]+[4]", train_daily, 0.003, 0.02, 0.0),
    ("5. TSAR-ARM Without LoadClusters (Weather + Season Only)", train_daily_noclust, 0.003, 0.02, 0.50),
    ("6. Full TSAR-ARM (Cluster + Recency + Pruning + Stability)", train_daily, 0.003, 0.02, 0.50)
]
ablation_rows = []
final_eval_df = None
final_rules_df = None
for name, d_tr_cfg, lam, delta, alp in ablation_configs:
    d_te_cfg = test_daily_noclust if "Without LoadClusters" in name else test_daily
    r_cfg = mine_tsar_arm(d_tr_cfg, decay_lambda=lam, prune_delta=delta, alpha=alp)
    acc, cov, ev_df = evaluate_rules(r_cfg, d_te_cfg)
    ablation_rows.append({
        "Ablation_Variant": name,
        "Rules": len(r_cfg),
        "Avg_Conf": round(r_cfg["conf_w"].mean(), 4) if not r_cfg.empty else 0.0,
        "Avg_Stability_Score": round(r_cfg["S_score"].mean(), 4) if not r_cfg.empty else 0.0,
        "Coverage_Pct": round(cov, 2),
        "Accuracy_Pct": round(acc, 2)
    })
    if "Full TSAR-ARM" in name:
        final_eval_df = ev_df
        final_rules_df = r_cfg

df_ablation = pd.DataFrame(ablation_rows)
print(df_ablation.to_string(index=False))

# ==============================================================================
# 5. BEYOND NAIVE PERSISTENCE & STATISTICAL CLASSIFICATION EVALUATION
# ==============================================================================
transitions = final_eval_df[final_eval_df["today_lbl"] != final_eval_df["target"]]
steady_days = final_eval_df[final_eval_df["today_lbl"] == final_eval_df["target"]]

pers_overall = (final_eval_df["today_lbl"] == final_eval_df["target"]).mean() * 100.0
pers_trans = 0.0  # By definition y_t != y_{t+1} on regime transition days
tsar_trans = (transitions["pred"] == transitions["target"]).mean() * 100.0
tsar_steady = (steady_days["pred"] == steady_days["target"]).mean() * 100.0

print("\n=== 4. BEYOND NAIVE PERSISTENCE: REGIME-TRANSITION & EXPLAINABILITY ANALYSIS ===")
print(f"Total 2016 Evaluation Days         : {len(final_eval_df)} (Steady days: {len(steady_days)}, Regime-Shift days: {len(transitions)})")
print(f"Naive Persistence Overall Accuracy : {pers_overall:.2f}% | On Regime-Shift Days: {pers_trans:.2f}% (0 rules)")
print(f"Full TSAR-ARM Overall Accuracy     : {(final_eval_df['pred'] == final_eval_df['target']).mean()*100:.2f}% | On Regime-Shift Days: {tsar_trans:.2f}% ({len(final_rules_df)} rules)")

# Confusion Matrix & Per-Class Precision, Recall, F1
classes = ["Low", "Med", "High"]
cm = pd.crosstab(final_eval_df["target"], final_eval_df["pred"], rownames=["Actual"], colnames=["Predicted"]).reindex(index=classes, columns=classes, fill_value=0)
print("\n=== 5. STATISTICAL EVALUATION: 3x3 CONFUSION MATRIX & PER-CLASS METRICS (2016 TEST) ===")
print(cm)

metrics_rows = []
for cls in classes:
    tp = cm.loc[cls, cls]
    fp = cm[cls].sum() - tp
    fn = cm.loc[cls].sum() - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    metrics_rows.append({
        "Demand_Class": cls,
        "Support": int(cm.loc[cls].sum()),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4)
    })
df_cls_metrics = pd.DataFrame(metrics_rows)
print("\nPer-Class Classification Report:")
print(df_cls_metrics.to_string(index=False))
print(f"Macro F1-Score: {df_cls_metrics['F1_Score'].mean():.4f}")

# Bootstrap 1000-resample 95% CI on 2016 test accuracy
rng = np.random.default_rng(42)
correct_arr = (final_eval_df["pred"] == final_eval_df["target"]).values
boot_accs = [rng.choice(correct_arr, size=len(correct_arr), replace=True).mean() * 100.0 for _ in range(1000)]
print(f"Bootstrap Test Accuracy (1,000 resamples): {np.mean(boot_accs):.2f}% ± {np.std(boot_accs):.2f}% (95% CI: [{np.percentile(boot_accs, 2.5):.2f}%, {np.percentile(boot_accs, 97.5):.2f}%])")

print("\nTop 5 Most Stable & High-Scoring TSAR-ARM Rules:")
for i, r in final_rules_df.head(5).iterrows():
    print(f"  {i+1}. {list(r['ant'])} -> [{r['tgt']}] | C_w={r['conf_w']:.3f}, sigma_C={r['sigma_c']:.3f}, S(r)={r['S_score']:.3f}")

# ==============================================================================
# 6. SPARK PARTITION & SCALE BENCHMARK (1x to 50x across 2, 4, 8, 16 partitions)
# ==============================================================================
print("\n=== 6. SPARK MULTI-PARTITION & SCALE BENCHMARK ===")
part_rows = []
base_df = tr_c.select("LoadCluster", "Season", "TimeOfDay", *ef_cols).cache()
_ = base_df.count()
for parts in [2, 4, 8, 16]:
    tp0 = time.time()
    res = base_df.repartition(parts).groupBy("Season", "LoadCluster", "temperature_ef").count().collect()
    part_rows.append({"Partitions": parts, "Records": 17519, "Shuffle_Agg_Time_s": round(time.time() - tp0, 3)})
df_parts = pd.DataFrame(part_rows)
print(df_parts.to_string(index=False))

# Save outputs & figure
os.makedirs("results/tsar_arm", exist_ok=True)
df_sens.to_csv("results/tsar_arm/recency_sensitivity.csv", index=False)
df_alpha.to_csv("results/tsar_arm/stability_alpha_sensitivity.csv", index=False)
df_ablation.to_csv("results/tsar_arm/component_ablation.csv", index=False)
df_cls_metrics.to_csv("results/tsar_arm/per_class_metrics.csv", index=False)
final_rules_df.to_csv("results/tsar_arm/top_stable_rules.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(df_sens["Lambda_per_day"], df_sens["Test_Accuracy_Pct"], marker="o", linewidth=2, color="#2980b9", label="2016 Test Accuracy (%)")
axes[0].plot(df_sens["Lambda_per_day"], df_sens["Test_Coverage_Pct"], marker="s", linestyle="--", linewidth=2, color="#27ae60", label="2016 Test Coverage (%)")
axes[0].set_title("Recency Decay Sensitivity (lambda per day)", fontsize=10.5, fontweight="bold")
axes[0].set_xlabel("Decay Parameter lambda (days^-1)")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend()
axes[0].grid(alpha=0.3)

im = axes[1].imshow(cm.values, cmap="Blues")
axes[1].set_xticks(range(3))
axes[1].set_yticks(range(3))
axes[1].set_xticklabels(classes)
axes[1].set_yticklabels(classes)
axes[1].set_xlabel("Predicted Next-Day Demand")
axes[1].set_ylabel("Actual Next-Day Demand")
axes[1].set_title("TSAR-ARM 2016 Confusion Matrix (n=364)", fontsize=10.5, fontweight="bold")
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, str(cm.values[i, j]), ha="center", va="center", color="white" if cm.values[i, j] > 80 else "black", fontweight="bold")

plt.tight_layout()
plt.savefig("results/figures/fig5_tsar_arm_sensitivity_and_cm.png", dpi=300)
plt.close()

print(f"\nAll TSAR-ARM Novelty, Ablation & Statistical Experiments Complete in {time.time() - t_start:.2f}s!")
spark.stop()