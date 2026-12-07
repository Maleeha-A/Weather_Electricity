import os
os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("HomeA_Preprocessing_2014_2016") \
    .master("local[*]") \
    .config("spark.sql.session.timeZone", "America/New_York") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

years = ["2014", "2015", "2016"]

appliance_cols = [
    "FurnaceHRV [kW]",
    "CellarOutlets [kW]",
    "WashingMachine [kW]",
    "FridgeRange [kW]",
    "DisposalDishwasher [kW]",
    "KitchenLights [kW]",
    "BedroomOutlets [kW]",
    "BedroomLights [kW]",
    "MasterOutlets [kW]",
    "MasterLights [kW]",
    "DuctHeaterHRV [kW]"
]

weather_cols = [
    "temperature",
    "humidity",
    "summary",
    "apparentTemperature",
    "pressure",
    "windSpeed",
    "precipIntensity",
    "dewPoint"
]

# 1. Load & combine 2014-2016 electricity data (Meter 2: 11 appliances)
meter_dfs = []
for y in years:
    path = f"data/raw/{y}/HomeA-meter2_{y}.csv"
    df_m = spark.read.csv(path, header=True, inferSchema=True)
    # Truncate 30-min timestamps to the hour and compute hourly mean kW (= kWh)
    df_m = df_m.withColumn("hour_ts", F.date_trunc("hour", F.to_timestamp(F.col("Date & Time"))))
    agg_exprs = [F.avg(F.col(c)).alias(c.replace(" [kW]", "")) for c in appliance_cols]
    df_m_hourly = df_m.groupBy("hour_ts").agg(*agg_exprs)
    meter_dfs.append(df_m_hourly)

elec_all = meter_dfs[0].unionByName(meter_dfs[1]).unionByName(meter_dfs[2])

# 2. Load & combine 2014-2016 hourly weather data
weather_dfs = []
for y in years:
    path = f"data/raw/homeA{y}.csv"
    df_w = spark.read.csv(path, header=True, inferSchema=True)
    df_w = df_w.withColumn("hour_ts", F.date_trunc("hour", F.from_unixtime(F.col("time")).cast("timestamp")))
    df_w = df_w.select("hour_ts", *weather_cols)
    weather_dfs.append(df_w)

weather_all = weather_dfs[0].unionByName(weather_dfs[1]).unionByName(weather_dfs[2])

# 3. Inner join electricity + weather on exact hourly timestamp & drop nulls
merged_df = elec_all.join(weather_all, on="hour_ts", how="inner") \
    .dropna() \
    .orderBy("hour_ts")

print(f"Total clean hourly merged rows (2014-2016): {merged_df.count()}")
merged_df.show(5, truncate=False)

# 4. Save clean merged dataset (using Pandas/PyArrow to bypass Windows NativeIO)
os.makedirs("data/processed", exist_ok=True)
parquet_path = "data/processed/homeA_hourly_clean.parquet"
csv_path = "data/processed/homeA_hourly_clean.csv"

pdf = merged_df.toPandas()
pdf.to_parquet(parquet_path, index=False)
pdf.to_csv(csv_path, index=False)

print(f"Saved clean merged dataset to: {parquet_path} and {csv_path}")

spark.stop()