import os
import time
import numpy as np
import pandas as pd

os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.fpm import FPGrowth

t_start = time.time()

spark = SparkSession.builder \
    .appName("YangWu2025_Temporal_Adaptive_Extension") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Load preprocessed 2014-2016 hourly merged dataset[cite: 1]
pdf = pd.read_parquet("data/processed/homeA_hourly_clean.parquet")
df_raw = spark.createDataFrame(pdf)

appliance_cols = [
    "FurnaceHRV", "CellarOutlets", "WashingMachine", "FridgeRange",
    "DisposalDishwasher", "KitchenLights", "BedroomOutlets",
    "BedroomLights", "MasterOutlets", "MasterLights", "DuctHeaterHRV"
]

# ==============================================================================
# IMPROVEMENT 1: SENSOR SPIKE FILTERING + Z-SCORE STANDARDIZATION
# Fixes the baseline anomaly where 1 glitched row (>3490 kW) hijacked Cluster2
# ==============================================================================
spike_condition = F.lit(False)
for c in appliance_cols:
    spike_condition = spike_condition | (F.col(c) > 50.0) | (F.col(c) < 0.0)

outliers_count = df_raw.filter(spike_condition).count()
df_clean = df_raw.filter(~spike_condition).cache()
clean_count = df_clean.count()
print(f"Filtered {outliers_count} corrupted sensor spike row(s); {clean_count} valid rows retained.")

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

# Build 12-item transactions: 8 Weather + 3 Temporal + 1 LoadCluster
df_tx = df_disc.withColumn(
    "items",
    F.array("T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin",
            "TimeOfDay", "DayType", "Season", "Cluster")
).cache()

# ==============================================================================
# STAGE 3 (ENHANCED): GLOBAL & SEASON-ADAPTIVE ASSOCIATION RULE MINING
# ==============================================================================
t_arm = time.time()
fp_global = FPGrowth(itemsCol="items", minSupport=0.05, minConfidence=0.80)
model_global = fp_global.fit(df_tx)

rules_cluster = model_global.associationRules.filter(
    (F.size(F.col("consequent")) == 1) &
    (F.col("consequent")[0].startswith("LoadCluster")) &
    (F.col("lift") > 1.05)
).orderBy(F.desc("lift"), F.desc("confidence"), F.desc("support"))

rules_conf90 = rules_cluster.filter(F.col("confidence") >= 0.90)

print(f"\n--- Global Temporal-Weather Mining Complete ({time.time() - t_arm:.2f}s) ---")
print(f"Actionable Context -> LoadCluster Rules (sup>=0.05, conf>=0.80, lift>1.05): {rules_cluster.count()}")
print(f"High-Confidence Rules (conf>=0.90): {rules_conf90.count()}")
rules_cluster.show(20, truncate=False)

# Adaptive Season-Stratified Mining (discovers regime-specific rules hidden globally)
seasonal_rules_list = []
for season_name in ["Winter", "Spring", "Summer", "Autumn"]:
    df_s = df_tx.filter(F.col("Season") == season_name)
    fp_s = FPGrowth(itemsCol="items", minSupport=0.08, minConfidence=0.80)
    m_s = fp_s.fit(df_s)
    r_s = m_s.associationRules.filter(
        (F.size(F.col("consequent")) == 1) &
        (F.col("consequent")[0].startswith("LoadCluster")) &
        (F.col("lift") > 1.05)
    ).withColumn("Regime", F.lit(season_name))
    seasonal_rules_list.append(r_s.toPandas())

df_seasonal_rules = pd.concat(seasonal_rules_list, ignore_index=True) if seasonal_rules_list else pd.DataFrame()
print(f"Adaptive Season-Stratified Rules Discovered: {len(df_seasonal_rules)}")
if not df_seasonal_rules.empty:
    print(df_seasonal_rules.sort_values(by=["lift", "confidence"], ascending=False).head(12).to_string(index=False))

# Save all enhanced results
os.makedirs("results/enhanced", exist_ok=True)
cluster_profiles.toPandas().to_csv("results/enhanced/enhanced_cluster_profiles.csv", index=False)
rules_cluster.toPandas().to_csv("results/enhanced/temporal_weather_cluster_rules.csv", index=False)
df_seasonal_rules.to_csv("results/enhanced/adaptive_seasonal_rules.csv", index=False)
df_disc.select("hour_ts", "Cluster", "TimeOfDay", "DayType", "Season",
               "T_bin", "H_bin", "W_bin", "aT_bin", "P_bin", "S_bin", "I_bin", "D_bin") \
       .toPandas().to_parquet("data/processed/homeA_enhanced_clustered.parquet", index=False)

print(f"\nTotal Enhanced Pipeline Execution Time: {time.time() - t_start:.2f}s")
spark.stop()