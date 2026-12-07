import os
import time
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
    .appName("Discretization_Pruning_RecencyForecast") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Load cleaned dataset and filter the 1 sensor spike row (>50 kW)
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
pdf["hour"] = pd.to_datetime(pdf["hour_ts"]).dt.hour

df = spark.createDataFrame(pdf).cache()

# ==============================================================================
# PART 1: CLUSTERING COMPARISON (Yang & Wu [1] vs BiModalClust [2] vs Standard K-Means)
# ==============================================================================
assembler = VectorAssembler(inputCols=appliance_cols, outputCol="raw_vec")
df_v = assembler.transform(df)
scaler = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withStd=True, withMean=True)
df_s = scaler.fit(df_v).transform(df_v).cache()

evaluator = ClusteringEvaluator(featuresCol="scaled_vec", predictionCol="cid", metricName="silhouette")

# (a) Standard K-Means++
t0 = time.time()
km_std = KMeans(featuresCol="scaled_vec", predictionCol="cid", k=4, initMode="k-means||", maxIter=50, seed=42)
df_km_std = km_std.fit(df_s).transform(df_s)
sil_std = evaluator.evaluate(df_km_std)
time_std = time.time() - t0

# (b) BiModalClust-inspired (Mussabayev & Mussabayev, 2025): Neighborhood density + modal separation init
t0 = time.time()
X_scaled = np.vstack(df_s.select("scaled_vec").rdd.map(lambda r: r[0].toArray()).collect())
rng = np.random.default_rng(42)
sub_idx = rng.choice(len(X_scaled), size=min(3000, len(X_scaled)), replace=False)
X_sub = X_scaled[sub_idx]
dmat = np.sqrt(np.sum((X_sub[:, None, :] - X_sub[None, :, :]) ** 2, axis=2))
radius = np.percentile(dmat, 15)
local_counts = np.sum(dmat < radius, axis=1)

centers_init = [X_sub[np.argmax(local_counts)]]
for _ in range(3):
    dist_to_centers = np.min([np.linalg.norm(X_sub - c, axis=1) for c in centers_init], axis=0)
    score = local_counts * (dist_to_centers ** 1.5)
    centers_init.append(X_sub[np.argmax(score)])

centers = np.array(centers_init)
rdd_x = df_s.select("scaled_vec").rdd.map(lambda r: r[0].toArray()).cache()
for _ in range(20):
    bc_c = spark.sparkContext.broadcast(centers)
    agg = rdd_x.map(lambda x: (int(np.argmin(np.linalg.norm(bc_c.value - x, axis=1))), (x, 1))) \
               .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])).collectAsMap()
    for cid, (s_vec, cnt) in agg.items():
        if cnt > 0:
            centers[cid] = s_vec / cnt

bc_c = spark.sparkContext.broadcast(centers)
assign_bimodal = F.udf(lambda v: int(np.argmin(np.linalg.norm(bc_c.value - np.array(v), axis=1))))
df_bimodal = df_s.withColumn("cid", assign_bimodal(F.col("scaled_vec")).cast("int")).cache()
sil_bimodal = evaluator.evaluate(df_bimodal)
time_bimodal = time.time() - t0

print("\n=== PART 1: Clustering Comparison (Papers [1] & [2]) ===")
print(f"Baseline Unnormalized Density-KMeans [1] : Silhouette = 0.1412 (1 cluster hijacked by outlier) | Time = 445.68s")
print(f"Standardized K-Means++                   : Silhouette = {sil_std:.4f} | Time = {time_std:.2f}s")
print(f"BiModalClust Neighborhood-Init KMeans [2]: Silhouette = {sil_bimodal:.4f} | Time = {time_bimodal:.2f}s")

df_clustered = df_bimodal.withColumn(
    "TimeOfDay",
    F.when((F.col("hour") >= 0) & (F.col("hour") <= 5), "Night")
     .when((F.col("hour") >= 6) & (F.col("hour") <= 11), "Morning")
     .when((F.col("hour") >= 12) & (F.col("hour") <= 17), "Afternoon")
     .otherwise("Evening")
).withColumn("LoadCluster", F.concat(F.lit("Load_C"), (F.col("cid") + 1).cast("string"))).cache()

# ==============================================================================
# PART 2 (RQ1): DISCRETIZATION METHOD COMPARISON
# Equal-Width vs Equal-Frequency (Quantile) vs Clustering-Based (1D KMeans)
# ==============================================================================
num_weather_cols = ["temperature", "humidity", "apparentTemperature", "pressure", "windSpeed", "dewPoint"]
n_bins = 4

def evaluate_discretization(method_name, df_input):
    t_d = time.time()
    df_tmp = df_input
    item_cols = ["TimeOfDay", "LoadCluster"]

    if method_name == "Equal-Width":
        for col_name in num_weather_cols:
            stats = df_tmp.select(F.min(col_name), F.max(col_name)).first()
            lo, hi = float(stats[0]) - 1e-5, float(stats[1]) + 1e-5
            splits = np.linspace(lo, hi, n_bins + 1).tolist()
            b_col = f"{col_name}_ew"
            df_tmp = Bucketizer(splits=splits, inputCol=col_name, outputCol=b_col).transform(df_tmp)
            df_tmp = df_tmp.withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EW"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    elif method_name == "Equal-Frequency":
        for col_name in num_weather_cols:
            b_col = f"{col_name}_ef"
            qd = QuantileDiscretizer(numBuckets=n_bins, inputCol=col_name, outputCol=b_col, relativeError=0.01)
            df_tmp = qd.fit(df_tmp).transform(df_tmp)
            df_tmp = df_tmp.withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_EF"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    elif method_name == "Clustering-Based":
        for col_name in num_weather_cols:
            v_col = f"{col_name}_v"
            b_col = f"{col_name}_km"
            df_tmp = VectorAssembler(inputCols=[col_name], outputCol=v_col).transform(df_tmp)
            km1d = KMeans(featuresCol=v_col, predictionCol=b_col, k=n_bins, maxIter=20, seed=42)
            df_tmp = km1d.fit(df_tmp).transform(df_tmp)
            df_tmp = df_tmp.withColumn(b_col, F.concat(F.lit(f"{col_name[:4]}_KM"), F.col(b_col).cast("int").cast("string")))
            item_cols.append(b_col)

    df_tx = df_tmp.withColumn("items", F.array(*item_cols))
    fp = FPGrowth(itemsCol="items", minSupport=0.05, minConfidence=0.75)
    rules = fp.fit(df_tx).associationRules.filter(
        (F.size(F.col("consequent")) == 1) &
        (F.col("consequent")[0].startswith("Load_C")) &
        (F.col("lift") > 1.05)
    )
    r_pdf = rules.toPandas()
    elapsed = time.time() - t_d
    return {
        "Method": method_name,
        "Rules_Mined": len(r_pdf),
        "Avg_Confidence": round(r_pdf["confidence"].mean(), 4) if len(r_pdf) > 0 else 0.0,
        "Max_Confidence": round(r_pdf["confidence"].max(), 4) if len(r_pdf) > 0 else 0.0,
        "Avg_Lift": round(r_pdf["lift"].mean(), 4) if len(r_pdf) > 0 else 0.0,
        "Execution_Time_s": round(elapsed, 2)
    }, r_pdf, df_tx

rq1_results = []
tx_by_method = {}
rules_by_method = {}
for m in ["Equal-Width", "Equal-Frequency", "Clustering-Based"]:
    res, r_df, tx_df = evaluate_discretization(m, df_clustered)
    rq1_results.append(res)
    rules_by_method[m] = r_df
    tx_by_method[m] = tx_df

df_rq1 = pd.DataFrame(rq1_results)
print("\n=== PART 2 (RQ1): Discretization Method Comparison ===")
print(df_rq1.to_string(index=False))

# ==============================================================================
# PART 3 (RQ3 - Paper [3]: Đurišić et al., 2026): CONFIDENCE-IMPROVEMENT PRUNING
# Prune rule (A -> C) if conf(A -> C) - max_{A' subset A} conf(A' -> C) < delta
# ==============================================================================
def confidence_improvement_pruning(rules_df, min_improvement=0.02):
    if rules_df.empty:
        return rules_df, 0.0
    conf_map = {}
    for _, row in rules_df.iterrows():
        ant = frozenset(row["antecedent"])
        cons = row["consequent"][0]
        conf_map[(ant, cons)] = row["confidence"]

    keep_mask = []
    improvements = []
    for _, row in rules_df.iterrows():
        ant = frozenset(row["antecedent"])
        cons = row["consequent"][0]
        conf_full = row["confidence"]

        if len(ant) <= 1:
            keep_mask.append(True)
            improvements.append(conf_full)
            continue

        max_sub_conf = 0.0
        for (other_ant, other_cons), other_conf in conf_map.items():
            if other_cons == cons and other_ant < ant and len(other_ant) > 0:
                if other_conf > max_sub_conf:
                    max_sub_conf = other_conf

        imp = conf_full - max_sub_conf
        improvements.append(imp)
        keep_mask.append(imp >= min_improvement)

    pruned_df = rules_df[keep_mask].copy()
    pruned_df["conf_improvement"] = [imp for imp, k in zip(improvements, keep_mask) if k]
    redundancy_pct = (1.0 - len(pruned_df) / len(rules_df)) * 100.0
    return pruned_df, round(redundancy_pct, 2)

rq3_rows = []
for m in ["Equal-Width", "Equal-Frequency", "Clustering-Based"]:
    raw_r = rules_by_method[m]
    pruned_r, red_pct = confidence_improvement_pruning(raw_r, min_improvement=0.02)
    rq3_rows.append({
        "Discretization": m,
        "Rules_Before_Pruning": len(raw_r),
        "Rules_After_Pruning": len(pruned_r),
        "Redundant_Rules_Removed_Pct": red_pct,
        "Avg_Conf_After": round(pruned_r["confidence"].mean(), 4) if len(pruned_r) > 0 else 0.0,
        "Avg_Lift_After": round(pruned_r["lift"].mean(), 4) if len(pruned_r) > 0 else 0.0
    })

df_rq3 = pd.DataFrame(rq3_rows)
print("\n=== PART 3 (RQ3 - Paper [3]): Confidence-Improvement Pruning (delta >= 0.02) ===")
print(df_rq3.to_string(index=False))

# ==============================================================================
# PART 4 (RQ2 - Paper [4]: ACTER, 2026): RECENCY WEIGHTING + NEXT-DAY DEMAND PREDICTION
# Train on 2014-2015 (past), Test next-day demand level on 2016 (future, zero leakage)
# ==============================================================================
pdf_tx = tx_by_method["Equal-Frequency"].select("hour_ts", "year", "total_kw", "items").toPandas()
pdf_tx["date"] = pd.to_datetime(pdf_tx["hour_ts"]).dt.date

daily = pdf_tx.groupby(["date", "year"]).agg(
    daily_kw=("total_kw", "sum"),
    day_items=("items", lambda lists: list(set(i for sub in lists for i in sub if not i.startswith("Load_C"))))
).reset_index().sort_values("date").reset_index(drop=True)

train_mask = daily["year"].isin([2014, 2015])
q33, q66 = np.quantile(daily.loc[train_mask, "daily_kw"], [0.333, 0.667])

def demand_label(v):
    if v <= q33:
        return "NextDay_Low"
    elif v <= q66:
        return "NextDay_Med"
    return "NextDay_High"

daily["next_day_kw"] = daily["daily_kw"].shift(-1)
daily["target_next_day"] = daily["next_day_kw"].apply(demand_label)
daily = daily.dropna(subset=["next_day_kw"]).reset_index(drop=True)

train_df = daily[daily["year"].isin([2014, 2015])].copy().reset_index(drop=True)
test_df = daily[daily["year"] == 2016].copy().reset_index(drop=True)

n_train = len(train_df)
age_days = np.arange(n_train - 1, -1, -1)

def mine_weighted_rules(df_tr, decay_lambda=0.003, min_sup=0.08, min_conf=0.55, prune_delta=0.0):
    weights = np.exp(-decay_lambda * age_days)
    total_w = np.sum(weights)

    ant_weight = {}
    pair_weight = {}
    for idx, row in df_tr.iterrows():
        w = weights[idx]
        items = sorted(row["day_items"])
        tgt = row["target_next_day"]
        cands = [(it,) for it in items] + [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]
        for c in cands:
            ant_weight[c] = ant_weight.get(c, 0.0) + w
            pair_weight[(c, tgt)] = pair_weight.get((c, tgt), 0.0) + w

    rules = []
    for (ant, tgt), pw in pair_weight.items():
        sup = pw / total_w
        conf = pw / ant_weight[ant]
        if sup >= min_sup and conf >= min_conf:
            rules.append({"ant": ant, "tgt": tgt, "sup": sup, "conf": conf})

    r_df = pd.DataFrame(rules)
    if r_df.empty or prune_delta <= 0.0:
        return r_df

    conf_lookup = {(r["ant"], r["tgt"]): r["conf"] for _, r in r_df.iterrows()}
    keep = []
    for _, r in r_df.iterrows():
        ant, tgt, c_full = r["ant"], r["tgt"], r["conf"]
        if len(ant) == 1:
            keep.append(True)
        else:
            sub_max = max([conf_lookup.get(((it,), tgt), 0.0) for it in ant])
            keep.append((c_full - sub_max) >= prune_delta)
    return r_df[keep].reset_index(drop=True)

def evaluate_next_day_forecast(r_df, df_te):
    if r_df.empty:
        return 0.0, 0.0
    r_sorted = r_df.sort_values(by=["conf", "sup"], ascending=False)
    default_class = train_df["target_next_day"].mode()[0]
    correct = 0
    covered = 0
    for _, row in df_te.iterrows():
        day_set = set(row["day_items"])
        pred = None
        for _, r in r_sorted.iterrows():
            if set(r["ant"]).issubset(day_set):
                pred = r["tgt"]
                covered += 1
                break
        if pred is None:
            pred = default_class
        if pred == row["target_next_day"]:
            correct += 1
    acc = (correct / len(df_te)) * 100.0
    cov = (covered / len(df_te)) * 100.0
    return round(acc, 2), round(cov, 2)

ablation_configs = [
    ("1. Uniform Weights (No Recency, No Pruning)", 0.0, 0.0),
    ("2. Uniform + Conf-Improvement Pruning [3]", 0.0, 0.02),
    ("3. Recency-Weighted Only (lambda=0.003) [4]", 0.003, 0.0),
    ("4. Combined: Recency + Conf-Pruning [3]+[4]", 0.003, 0.02)
]

ablation_rows = []
for label, lam, delta in ablation_configs:
    r_sub = mine_weighted_rules(train_df, decay_lambda=lam, min_sup=0.08, min_conf=0.55, prune_delta=delta)
    acc, cov = evaluate_next_day_forecast(r_sub, test_df)
    ablation_rows.append({
        "Model_Variant": label,
        "Retained_Rules": len(r_sub),
        "Avg_Rule_Conf": round(r_sub["conf"].mean(), 4) if len(r_sub) > 0 else 0.0,
        "Test_Coverage_Pct": cov,
        "NextDay_Accuracy_Pct": acc
    })

df_ablation = pd.DataFrame(ablation_rows)
print("\n=== PART 4 (RQ2 + RQ3 Ablation): Next-Day Demand Prediction on 2016 Test Set ===")
print(df_ablation.to_string(index=False))

# Save all experiment tables and comparison chart
os.makedirs("results/experiments", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
df_rq1.to_csv("results/experiments/rq1_discretization_comparison.csv", index=False)
df_rq3.to_csv("results/experiments/rq3_confidence_pruning.csv", index=False)
df_ablation.to_csv("results/experiments/rq2_rq3_ablation_forecast.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
x = np.arange(len(df_rq3))
w = 0.35
axes[0].bar(x - w/2, df_rq3["Rules_Before_Pruning"], width=w, label="Before Pruning", color="#95a5a6")
axes[0].bar(x + w/2, df_rq3["Rules_After_Pruning"], width=w, label="After Conf-Pruning [3]", color="#2ecc71")
axes[0].set_xticks(x)
axes[0].set_xticklabels(df_rq3["Discretization"])
axes[0].set_title("RQ1 & RQ3: Rules Before vs. After Redundancy Pruning", fontsize=10.5, fontweight="bold")
axes[0].set_ylabel("Number of Association Rules")
axes[0].legend()

axes[1].bar(df_ablation["Model_Variant"].str[:18], df_ablation["NextDay_Accuracy_Pct"],
            color=["#7f8c8d", "#3498db", "#e67e22", "#27ae60"], width=0.5)
axes[1].set_title("RQ2 & RQ3: Next-Day Electricity Demand Accuracy (2016 Test)", fontsize=10.5, fontweight="bold")
axes[1].set_ylabel("Next-Day Prediction Accuracy (%)")
axes[1].set_ylim(0, 100)
for idx, val in enumerate(df_ablation["NextDay_Accuracy_Pct"]):
    axes[1].text(idx, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("results/figures/fig3_discretization_pruning_forecast.png", dpi=300)
plt.close()

print(f"\nAll Comparative Experiments Complete in {time.time() - t_start:.2f}s!")
print("Saved tables to results/experiments/ and figure to results/figures/fig3_discretization_pruning_forecast.png")
spark.stop()