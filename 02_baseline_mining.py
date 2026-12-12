import os
from config import HADOOP_HOME, HOURLY_RAW_PARQUET, DISCRETIZED_CLUSTERED_PARQUET
import time
import numpy as np
import pandas as pd

os.environ["HADOOP_HOME"] = HADOOP_HOME

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, ArrayType, StringType
from pyspark.ml.fpm import FPGrowth

t_start = time.time()

spark = SparkSession.builder \
    .appName("YangWu2025_PySpark_Baseline") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Load the UNREPAIRED 2014-2016 hourly merged dataset. The baseline deliberately
# keeps the corrupted 2015-06-01 20:00 spike so it reproduces the base paper as
# published (including its 1-row outlier cluster). All other scripts use the
# repaired HOURLY_CLEAN_PARQUET.
pdf = pd.read_parquet(HOURLY_RAW_PARQUET)
df = spark.createDataFrame(pdf)
total_rows = df.count()
print(f"Loaded {total_rows} hourly observations for baseline mining.")

appliance_cols = [
    "FurnaceHRV", "CellarOutlets", "WashingMachine", "FridgeRange",
    "DisposalDishwasher", "KitchenLights", "BedroomOutlets",
    "BedroomLights", "MasterOutlets", "MasterLights", "DuctHeaterHRV"
]

# ==============================================================================
# STAGE 1: DENSITY-BASED K-MEANS CLUSTERING (Yang & Wu, 2025; Density.java + KMeans.java)
# ==============================================================================
t_kmeans_start = time.time()
X = pdf[appliance_cols].to_numpy(dtype=np.float64)

# Compute density within radius < 1.9 (exact threshold from Density.java line 54)
# Vectorized in chunks to compute exact pairwise Euclidean counts cleanly
n = X.shape[0]
densities = np.zeros(n, dtype=np.int32)
chunk_size = 2000
for start in range(0, n, chunk_size):
    end = min(start + chunk_size, n)
    diff = X[start:end, None, :] - X[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    densities[start:end] = np.sum(dists < 1.9, axis=1)

# Select K=4 initial centroids using density + mean pairwise distance separation (Algorithm 1)
K = 4
sample_idx = np.linspace(0, n - 1, min(n, 3000), dtype=int)
mean_dist = np.mean(np.sqrt(np.sum((X[sample_idx, None, :] - X[None, sample_idx, :]) ** 2, axis=2)))

sorted_indices = np.argsort(-densities)
selected_indices = [sorted_indices[0]]

for idx in sorted_indices[1:]:
    if len(selected_indices) == K:
        break
    cand = X[idx]
    min_dist_to_selected = min(np.linalg.norm(cand - X[s]) for s in selected_indices)
    if min_dist_to_selected > mean_dist:
        selected_indices.append(idx)

# Fallback if fewer than K points exceed mean_dist
for idx in sorted_indices:
    if len(selected_indices) == K:
        break
    if idx not in selected_indices:
        selected_indices.append(idx)

centroids = X[selected_indices].copy()
bc_centroids = spark.sparkContext.broadcast(centroids)

# Distributed PySpark MapReduce K-Means iterations (iterationNum = 20 as in KMeansDriver.java)
def assign_cluster(row_vals):
    pt = np.array(row_vals, dtype=np.float64)
    dists = np.linalg.norm(bc_centroids.value - pt, axis=1)
    return int(np.argmin(dists))

rdd_points = df.select(appliance_cols).rdd.map(lambda r: np.array([r[c] for c in appliance_cols], dtype=np.float64)).cache()

for iteration in range(20):
    bc_centroids = spark.sparkContext.broadcast(centroids)
    stats = rdd_points.map(lambda pt: (int(np.argmin(np.linalg.norm(bc_centroids.value - pt, axis=1))), (pt, 1))) \
                      .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])) \
                      .collectAsMap()
    new_centroids = centroids.copy()
    for cid, (vec_sum, cnt) in stats.items():
        if cnt > 0:
            new_centroids[cid] = vec_sum / cnt
    if np.allclose(centroids, new_centroids, atol=1e-7):
        print(f"K-Means converged at iteration {iteration + 1}")
        centroids = new_centroids
        break
    centroids = new_centroids

bc_centroids = spark.sparkContext.broadcast(centroids)
assign_udf = F.udf(lambda *cols: f"Cluster{int(np.argmin(np.linalg.norm(bc_centroids.value - np.array(cols, dtype=np.float64), axis=1))) + 1}", StringType())

df_clustered = df.withColumn("Cluster", assign_udf(*[F.col(c) for c in appliance_cols])).cache()
t_kmeans_end = time.time()

print(f"\n--- Stage 1 Complete ({t_kmeans_end - t_kmeans_start:.2f}s): Cluster Distribution & Mean Appliance Usage (kW) ---")
cluster_summary = df_clustered.groupBy("Cluster").agg(
    F.count("*").alias("Hours"),
    *[F.round(F.avg(c), 4).alias(c) for c in appliance_cols]
).orderBy("Cluster")
cluster_summary.show(truncate=False)

# Silhouette in the same raw-kW space the baseline clusters in (saved for 07; not hard-coded)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import ClusteringEvaluator
_sil_df = VectorAssembler(inputCols=appliance_cols, outputCol="raw_vec").transform(df_clustered) \
    .withColumn("cid", F.regexp_extract("Cluster", r"(\d+)", 1).cast("int"))
baseline_silhouette = ClusteringEvaluator(featuresCol="raw_vec", predictionCol="cid", metricName="silhouette").evaluate(_sil_df)
print(f"Baseline silhouette (raw kW space): {baseline_silhouette:.4f}")

# ==============================================================================
# STAGE 2: WEATHER DISCRETIZATION (Exact rules from Discretize.java)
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

df_tx = df_disc.withColumn(
    "items",
    F.array("T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin", "Cluster")
).select("hour_ts", "Cluster", "items")

# ==============================================================================
# STAGE 3: ASSOCIATION RULE MINING (minSupport=0.1, minConfidence=0.9)
# ==============================================================================
t_arm_start = time.time()
fp = FPGrowth(itemsCol="items", minSupport=0.1, minConfidence=0.9)
model = fp.fit(df_tx)

rules_all = model.associationRules.orderBy(F.desc("confidence"), F.desc("support"))
# Filter rules where consequent is a Cluster label (Weather -> Electricity Cluster)
rules_cluster = rules_all.filter(
    (F.size(F.col("consequent")) == 1) &
    (F.col("consequent")[0].startswith("Cluster"))
).orderBy(F.desc("confidence"), F.desc("support"))

t_arm_end = time.time()

print(f"\n--- Stage 3 Complete ({t_arm_end - t_arm_start:.2f}s) ---")
print(f"Total Association Rules (minSup=0.1, minConf=0.9): {rules_all.count()}")
print(f"Weather -> Cluster Rules (consequent = Cluster1..4): {rules_cluster.count()}")
rules_cluster.show(25, truncate=False)

# Save baseline outputs for comparison against our temporal-aware & adaptive model
os.makedirs("results/baseline", exist_ok=True)
cluster_summary.toPandas().to_csv("results/baseline/cluster_profiles.csv", index=False)
pd.DataFrame([
    {"Metric": "Silhouette_raw_kW", "Value": round(baseline_silhouette, 4)},
    {"Metric": "Stage1_Clustering_Time_s", "Value": round(t_kmeans_end - t_kmeans_start, 2)},
]).to_csv("results/baseline/run_summary.csv", index=False)
rules_all.toPandas().to_csv("results/baseline/all_rules_sup01_conf09.csv", index=False)
rules_cluster.toPandas().to_csv("results/baseline/weather_to_cluster_rules.csv", index=False)
df_disc.select("hour_ts", "Cluster", "T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin") \
       .toPandas().to_parquet(DISCRETIZED_CLUSTERED_PARQUET, index=False)

t_total = time.time() - t_start
print(f"\nTotal PySpark Baseline Execution Time: {t_total:.2f}s")   
pd.concat([pd.read_csv("results/baseline/run_summary.csv"),
           pd.DataFrame([{"Metric": "Total_Time_s", "Value": round(t_total, 2)}])]) \
  .to_csv("results/baseline/run_summary.csv", index=False)
spark.stop()
