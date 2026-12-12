import os
from config import HADOOP_HOME, HOURLY_CLEAN_PARQUET, ENHANCED_CLUSTERED_PARQUET
import time
import numpy as np
import pandas as pd

os.environ["HADOOP_HOME"] = HADOOP_HOME

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.fpm import FPGrowth

from tsar_common import confidence_improvement_pruning

t_start = time.time()

spark = SparkSession.builder \
    .appName("YangWu2025_Temporal_Adaptive_Extension") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Load preprocessed 2014-2016 hourly merged dataset[cite: 1]
pdf = pd.read_parquet(HOURLY_CLEAN_PARQUET)
df_raw = spark.createDataFrame(pdf)

appliance_cols = [
    "FurnaceHRV", "CellarOutlets", "WashingMachine", "FridgeRange",
    "DisposalDishwasher", "KitchenLights", "BedroomOutlets",
    "BedroomLights", "MasterOutlets", "MasterLights", "DuctHeaterHRV"
]

# ==============================================================================
# IMPROVEMENT 1: SENSOR SPIKE REPAIR + Z-SCORE STANDARDIZATION
# Fixes the baseline anomaly where 1 glitched row (>3490 kW) hijacked Cluster2.
# The spike is now repaired (interpolated) in 01_preprocess.py, so no row is dropped.
# ==============================================================================
df_clean = df_raw.cache()
clean_count = df_clean.count()
print(f"Loaded {clean_count} hourly rows (corrupted sensor spike repaired in preprocessing).")

assembler = VectorAssembler(inputCols=appliance_cols, outputCol="raw_features")
df_vec = assembler.transform(df_clean)

scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withStd=True, withMean=True)
scaler_model = scaler.fit(df_vec)
df_scaled = scaler_model.transform(df_vec)

# ==============================================================================
# IMPROVEMENT 2: TEMPORAL & BEHAVIORAL FEATURE ENGINEERING
# Captures occupancy & diurnal cycles missing from static weather-only mining
# ==============================================================================
df_temporal = df_scaled \
    .withColumn("hour", F.hour("hour_ts")) \
    .withColumn("month", F.month("hour_ts")) \
    .withColumn("dayofweek", F.dayofweek("hour_ts")) \
    .withColumn("TimeOfDay",
        F.when((F.col("hour") >= 0) & (F.col("hour") <= 5), "Night_00_05")
         .when((F.col("hour") >= 6) & (F.col("hour") <= 11), "Morning_06_11")
         .when((F.col("hour") >= 12) & (F.col("hour") <= 17), "Afternoon_12_17")
         .otherwise("Evening_18_23")) \
    .withColumn("DayType",
        F.when(F.col("dayofweek").isin([1, 7]), "Weekend").otherwise("Weekday")) \
    .withColumn("Season",
        F.when(F.col("month").isin([12, 1, 2]), "Winter")
         .when(F.col("month").isin([3, 4, 5]), "Spring")
         .when(F.col("month").isin([6, 7, 8]), "Summer")
         .otherwise("Autumn"))

# ==============================================================================
# STAGE 1 (ENHANCED): STANDARDIZED K-MEANS CLUSTERING (K=4) + SILHOUETTE SCORE
# ==============================================================================
t_km = time.time()
kmeans = KMeans(featuresCol="scaled_features", predictionCol="cluster_id", k=4, maxIter=50, seed=42)
km_model = kmeans.fit(df_temporal)
df_clustered = km_model.transform(df_temporal) \
    .withColumn("Cluster", F.concat(F.lit("LoadCluster"), (F.col("cluster_id") + 1).cast("string"))) \
    .cache()

evaluator = ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster_id", metricName="silhouette")
silhouette = evaluator.evaluate(df_clustered)

print(f"\n--- Enhanced Clustering Complete ({time.time() - t_km:.2f}s) | Silhouette Score: {silhouette:.4f} ---")
cluster_profiles = df_clustered.groupBy("Cluster").agg(
    F.count("*").alias("Hours"),
    F.round(F.count("*") / clean_count * 100, 2).alias("Pct_Hours"),
    *[F.round(F.avg(c), 4).alias(c) for c in appliance_cols]
).orderBy("Cluster")
cluster_profiles.show(truncate=False)

# ==============================================================================
# STAGE 2 (ENHANCED): WEATHER + TEMPORAL DISCRETIZATION
# ==============================================================================
w1_set = ["Clear", "Breezy"]
w2_set = ["Partly Cloudy", "Breezy and Partly Cloudy", "Mostly Cloudy", "Breezy and Mostly Cloudy", "Overcast", "Breezy and Overcast"]
w3_set = ["Foggy", "Drizzle", "Drizzle and Breezy", "Light Rain", "Light Rain and Breezy"]
w4_set = ["Rain", "Rain and Breezy", "Heavy Rain", "Heavy Rain and Breezy"]

df_disc = df_clustered \
    .withColumn("T_bin",
        F.when(F.col("temperature") <= 14, "T1")
         .when(F.col("temperature") <= 30, "T2")
         .when(F.col("temperature") <= 48, "T3")
         .when(F.col("temperature") <= 80, "T4")
         .when(F.col("temperature") <= 95, "T5")
         .otherwise("T6")) \
    .withColumn("H_bin",
        F.when(F.col("humidity") <= 0.2, "H1")
         .when(F.col("humidity") <= 0.3, "H2")
         .when(F.col("humidity") <= 0.4, "H3")
         .when(F.col("humidity") <= 0.5, "H4")
         .when(F.col("humidity") <= 0.6, "H5")
         .when(F.col("humidity") <= 0.7, "H6")
         .when(F.col("humidity") <= 0.8, "H7")
         .otherwise("H8")) \
    .withColumn("W_bin",
        F.when(F.col("summary").isin(w1_set), "W1")
         .when(F.col("summary").isin(w2_set), "W2")
         .when(F.col("summary").isin(w3_set), "W3")
         .when(F.col("summary").isin(w4_set), "W4")
         .when(F.col("summary") == "Dry", "W5")
         .otherwise("W6")) \
    .withColumn("aT_bin",
        F.when(F.col("apparentTemperature") <= 5, "aT1")
         .when(F.col("apparentTemperature") <= 23, "aT2")
         .when(F.col("apparentTemperature") <= 41, "aT3")
         .when(F.col("apparentTemperature") <= 59, "aT4")
         .when(F.col("apparentTemperature") <= 77, "aT5")
         .when(F.col("apparentTemperature") <= 86, "aT6")
         .otherwise("aT7")) \
    .withColumn("P_bin",
        F.when(F.col("pressure") <= 1013, "P1")
         .when(F.col("pressure") <= 1015, "P2")
         .when(F.col("pressure") <= 1028, "P3")
         .otherwise("P4")) \
    .withColumn("S_bin",
        F.when(F.col("windSpeed") <= 0.2, "S1")
         .when(F.col("windSpeed") <= 3.3, "S2")
         .when(F.col("windSpeed") <= 7.9, "S3")
         .when(F.col("windSpeed") <= 13.8, "S4")
         .otherwise("S5")) \
    .withColumn("I_bin",
        F.when(F.col("precipIntensity") <= 0.0001, "I1")
         .when(F.col("precipIntensity") <= 0.0249, "I2")
         .when(F.col("precipIntensity") <= 0.0449, "I3")
         .when(F.col("precipIntensity") <= 0.0999, "I4")
         .when(F.col("precipIntensity") <= 0.2499, "I5")
         .otherwise("I6")) \
    .withColumn("D_bin",
        F.when(F.col("dewPoint") <= 15, "D1")
         .when(F.col("dewPoint") <= 35, "D2")
         .when(F.col("dewPoint") <= 50, "D3")
         .when(F.col("dewPoint") <= 65, "D4")
         .otherwise("D5"))

# Build transactions: 8 Weather + 3 Temporal context items, with the LoadCluster kept as the label.
CONTEXT_COLS = ["T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin",
                "TimeOfDay", "DayType", "Season"]
df_tx = df_disc.withColumn("items", F.array(*CONTEXT_COLS, "Cluster")) \
               .withColumn("ctx", F.array(*CONTEXT_COLS)).cache()

# ==============================================================================
# STAGE 3 (ENHANCED): CLASS-AWARE GLOBAL & SEASON-ADAPTIVE ASSOCIATION RULE MINING
#
# Problem with one global threshold set (sup>=0.05, conf>=0.80): LoadCluster1 covers
# ~71% of hours, so conf>=0.80 means "lift >= 1.12" for it, but "lift >= 19" for the
# 4% and 1% clusters. Only majority-class rules ever survive.
#
# Fix: thresholds are set per consequent cluster c with base rate p_c = P(c):
#   * class-relative support  sup(X -> c) / p_c >= REL_SUPPORT   (rule covers >= 10% of
#     the cluster's own hours) and at least MIN_RULE_HOURS hours,
#   * confidence              conf >= min(MIN_CONF, MIN_LIFT_REL * p_c), i.e. the
#     majority cluster keeps the original 0.80 floor and a minority cluster must be at
#     least MIN_LIFT_REL times more likely than its base rate,
#   * lift > MIN_LIFT, then confidence-improvement pruning (delta >= MIN_IMPROVEMENT).
# Antecedents are mined with FP-Growth inside each cluster's own hours; their exact
# global coverage is then counted in Spark, so confidence and lift are exact.
# ==============================================================================
REL_SUPPORT = 0.10            # rule must cover >= 10% of its cluster's hours
MIN_RULE_HOURS = 30           # ...and at least this many hours in absolute terms
MIN_CONF = 0.80               # confidence floor (binding for the majority cluster)
MIN_LIFT_REL = 1.5            # minority clusters: conf >= 1.5 x base rate
MIN_LIFT = 1.05
MIN_IMPROVEMENT = 0.02        # confidence-improvement pruning, as in RQ3
MIN_CLASS_HOURS = 50          # skip a cluster inside a season with fewer hours than this
DOMINANT_ITEM_SUPPORT = 0.80  # context items present in >= 80% of hours are dropped

RULE_COLS = ["antecedent", "consequent", "confidence", "lift", "support",
             "class_support", "base_rate", "min_conf", "rule_hours"]

# Near-constant items (I1 = "no precipitation", ~83% of hours) carry almost no information
# and only add "X + I1 -> c" twins of every rule "X -> c". Rain is still described by I2-I6
# and the W bins.
n_tx = df_tx.count()
item_freq = df_tx.select(F.explode("ctx").alias("item")).groupBy("item").count() \
    .withColumn("support", F.col("count") / n_tx)
dominant_items = sorted(r["item"] for r in item_freq.filter(F.col("support") >= DOMINANT_ITEM_SUPPORT).collect())
print(f"\nDropping near-constant context items (support >= {DOMINANT_ITEM_SUPPORT}): {dominant_items or 'none'}")
for it in dominant_items:
    df_tx = df_tx.withColumn("ctx", F.array_remove("ctx", it))


def mine_class_aware_rules(df_ctx, label_col="Cluster", tag=""):
    """Context -> cluster rules with per-cluster thresholds. Returns a pandas DataFrame."""
    df_ctx = df_ctx.select("ctx", label_col).cache()
    n_total = df_ctx.count()
    class_counts = {r[label_col]: r["count"] for r in df_ctx.groupBy(label_col).count().collect()}

    cands = []
    for cls, n_c in sorted(class_counts.items()):
        if n_c < MIN_CLASS_HOURS:
            print(f"  {tag}{cls}: only {n_c} hours, skipped")
            continue
        min_sup_c = max(REL_SUPPORT, MIN_RULE_HOURS / n_c)
        fi = FPGrowth(itemsCol="ctx", minSupport=min_sup_c) \
            .fit(df_ctx.filter(F.col(label_col) == cls)).freqItemsets
        cands.append(fi.select(F.array_sort("items").alias("antecedent"),
                               F.col("freq").alias("rule_hours"),
                               F.lit(cls).alias("cls")))
    if not cands:
        df_ctx.unpersist()
        return pd.DataFrame(columns=RULE_COLS)

    df_cand = cands[0]
    for c in cands[1:]:
        df_cand = df_cand.unionByName(c)
    df_cand = df_cand.cache()

    # Exact global coverage n(X) of every candidate antecedent X.
    ants = df_cand.select("antecedent").distinct()
    n_x = df_ctx.select("ctx").crossJoin(F.broadcast(ants)) \
        .filter(F.forall("antecedent", lambda it: F.array_contains(F.col("ctx"), it))) \
        .groupBy("antecedent").agg(F.count("*").alias("n_x"))
    r = df_cand.join(n_x, "antecedent").toPandas()
    df_cand.unpersist()
    df_ctx.unpersist()

    r["antecedent"] = r["antecedent"].apply(list)
    r["consequent"] = r["cls"].apply(lambda c: [c])
    r["base_rate"] = r["cls"].map(class_counts) / n_total
    r["confidence"] = r["rule_hours"] / r["n_x"]
    r["lift"] = r["confidence"] / r["base_rate"]
    r["support"] = r["rule_hours"] / n_total
    r["class_support"] = r["rule_hours"] / r["cls"].map(class_counts)
    r["min_conf"] = np.minimum(MIN_CONF, MIN_LIFT_REL * r["base_rate"])
    r = r[(r["confidence"] >= r["min_conf"]) & (r["lift"] > MIN_LIFT)].reset_index(drop=True)
    n_before = len(r)
    r, pct = confidence_improvement_pruning(r, min_improvement=MIN_IMPROVEMENT)
    print(f"  {tag}{n_before} rules pass the class-aware thresholds, "
          f"{len(r)} remain after confidence-improvement pruning ({pct}% removed)")
    r["_c"] = r["consequent"].str[0]
    r = r.sort_values(["_c", "lift", "confidence"], ascending=[True, False, False])
    return r[RULE_COLS].reset_index(drop=True)


def per_cluster_summary(rules, group_cols=("Cluster",)):
    if rules.empty:
        return pd.DataFrame()
    t = rules.assign(Cluster=rules["consequent"].str[0])
    return t.groupby(list(group_cols)).agg(
        Rules=("lift", "size"), Base_Rate=("base_rate", "first"), Min_Conf=("min_conf", "first"),
        Max_Lift=("lift", "max"), Median_Lift=("lift", "median"),
        Max_Conf=("confidence", "max"), Max_Class_Support=("class_support", "max")).round(4).reset_index()


def show_top(rules, k=5, extra=()):
    cols = ["antecedent", "confidence", "lift", "class_support", "rule_hours", *extra]
    for cls, g in rules.groupby(rules["consequent"].str[0]):
        print(f"\n  -> {cls}  (base rate {g['base_rate'].iloc[0]:.3f}, min conf {g['min_conf'].iloc[0]:.3f})")
        print(g.head(k)[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


t_arm = time.time()

# Reference: the old uniform setting (kept only for the before/after comparison).
uniform = FPGrowth(itemsCol="items", minSupport=0.05, minConfidence=0.80).fit(df_tx).associationRules.filter(
    (F.size("consequent") == 1) & F.col("consequent")[0].startswith("LoadCluster") & (F.col("lift") > 1.05))
uniform_by_cluster = uniform.groupBy(F.col("consequent")[0].alias("Cluster")).count().toPandas()
print(f"\nUniform thresholds (sup>=0.05, conf>=0.80, lift>1.05): {uniform.count()} rules, by cluster: "
      f"{dict(zip(uniform_by_cluster['Cluster'], uniform_by_cluster['count']))}")

print("\nClass-aware global mining:")
rules_cluster = mine_class_aware_rules(df_tx)
summary_global = per_cluster_summary(rules_cluster)
print(f"\n--- Global Class-Aware Mining Complete ({time.time() - t_arm:.2f}s) ---")
print(f"Context -> LoadCluster rules: {len(rules_cluster)}")
print(summary_global.to_string(index=False))
show_top(rules_cluster)
all_clusters = set(df_tx.select("Cluster").distinct().toPandas()["Cluster"])
missing = sorted(all_clusters - set(rules_cluster["consequent"].str[0]))
if missing:
    print(f"\nWARNING: no rules for {missing}; lower REL_SUPPORT or MIN_LIFT_REL.")

# Adaptive season-stratified mining (base rates are recomputed inside each season)
print("\nClass-aware season-stratified mining:")
seasonal_rules_list = []
for season_name in ["Winter", "Spring", "Summer", "Autumn"]:
    # Drop the Season item inside its own stratum (support 1.0 there).
    df_s = df_tx.filter(F.col("Season") == season_name) \
        .withColumn("ctx", F.array_remove("ctx", season_name))
    r_s = mine_class_aware_rules(df_s, tag=f"[{season_name}] ")
    r_s["Regime"] = season_name
    seasonal_rules_list.append(r_s)

df_seasonal_rules = pd.concat(seasonal_rules_list, ignore_index=True)
summary_seasonal = per_cluster_summary(df_seasonal_rules, ("Regime", "Cluster"))
print(f"\nAdaptive Season-Stratified Rules Discovered: {len(df_seasonal_rules)}")
print(summary_seasonal.to_string(index=False))
if not df_seasonal_rules.empty:
    show_top(df_seasonal_rules.sort_values("lift", ascending=False), k=3, extra=("Regime",))

# Save all enhanced results (column order of the first five columns unchanged for 04)
os.makedirs("results/enhanced", exist_ok=True)
cluster_profiles.toPandas().to_csv("results/enhanced/enhanced_cluster_profiles.csv", index=False)
rules_cluster.to_csv("results/enhanced/temporal_weather_cluster_rules.csv", index=False)
df_seasonal_rules.to_csv("results/enhanced/adaptive_seasonal_rules.csv", index=False)
summary_global.assign(Regime="Global").to_csv("results/enhanced/class_aware_rule_summary.csv", index=False)
summary_seasonal.to_csv("results/enhanced/class_aware_rule_summary_seasonal.csv", index=False)
uniform.toPandas().to_csv("results/enhanced/temporal_weather_cluster_rules_uniform.csv", index=False)
df_disc.select("hour_ts", "Cluster", "TimeOfDay", "DayType", "Season",
               "T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin") \
       .toPandas().to_parquet(ENHANCED_CLUSTERED_PARQUET, index=False)

t_total = time.time() - t_start
print(f"\nTotal Enhanced Pipeline Execution Time: {t_total:.2f}s")
pd.DataFrame([{"Metric": "Silhouette_zscored", "Value": round(silhouette, 4)},
              {"Metric": "Total_Time_s", "Value": round(t_total, 2)},
              {"Metric": "Context_to_Cluster_Rules", "Value": len(rules_cluster)},
              {"Metric": "Uniform_Threshold_Rules", "Value": int(uniform_by_cluster["count"].sum()) if len(uniform_by_cluster) else 0},
              {"Metric": "Clusters_With_Rules", "Value": int(rules_cluster["consequent"].str[0].nunique())}]) \
  .to_csv("results/enhanced/run_summary.csv", index=False)
spark.stop()

