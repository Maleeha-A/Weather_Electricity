import os
import pandas as pd
from config import (HADOOP_HOME, meter_csv, weather_csv, PROCESSED_DIR, HOURLY_CLEAN_PARQUET, HOURLY_CLEAN_CSV,
                    HOURLY_RAW_PARQUET, APPLIANCE_KW_MIN, APPLIANCE_KW_MAX,
                    OUTAGE_TOTAL_KW_MAX, OUTAGE_MIN_HOURS, OUTAGE_LOG_CSV)
os.environ["HADOOP_HOME"] = HADOOP_HOME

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
    path = str(meter_csv(y, meter=2))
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
    path = str(weather_csv(y))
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

# 4. Save merged datasets (using Pandas/PyArrow to bypass Windows NativeIO)
os.makedirs(PROCESSED_DIR, exist_ok=True)
parquet_path = str(HOURLY_CLEAN_PARQUET)
csv_path = str(HOURLY_CLEAN_CSV)

pdf = merged_df.toPandas().sort_values("hour_ts").reset_index(drop=True)

# 4a. Unrepaired copy, kept so the base-paper baseline (02) stays faithful
pdf.to_parquet(str(HOURLY_RAW_PARQUET), index=False)

# 5. Repair corrupted sensor readings (kept as rows, not dropped)
# One hour (2015-06-01 20:00) has lights/outlets reading ~50-3,500 kW while normal
# hourly means are below ~1.1 kW. Each out-of-range cell is set to missing and
# filled by time-weighted linear interpolation from the same appliance's
# neighbouring hours, so the hourly series stays continuous (26,269 rows).
appl_out = [c.replace(" [kW]", "") for c in appliance_cols]
bad = (pdf[appl_out] < APPLIANCE_KW_MIN) | (pdf[appl_out] > APPLIANCE_KW_MAX)
n_bad_rows = int(bad.any(axis=1).sum())
if n_bad_rows:
    for ts, row in pdf.loc[bad.any(axis=1), ["hour_ts"] + appl_out].iterrows():
        cols_hit = [c for c in appl_out if bad.at[ts, c]]
        print(f"Corrupted reading at {row['hour_ts']}: " +
              ", ".join(f"{c}={row[c]:.1f} kW" for c in cols_hit))
    repaired = pdf.set_index("hour_ts")[appl_out].mask(bad.values)
    repaired = repaired.interpolate(method="time", limit_direction="both")
    pdf[appl_out] = repaired.values
    for ts in bad.index[bad.any(axis=1)]:
        print(f"  -> repaired to: " +
              ", ".join(f"{c}={pdf.at[ts, c]:.4f} kW" for c in appl_out if bad.at[ts, c]))
assert not ((pdf[appl_out] < APPLIANCE_KW_MIN) | (pdf[appl_out] > APPLIANCE_KW_MAX)).any().any()
print(f"Repaired {int(bad.values.sum())} corrupted cell(s) in {n_bad_rows} row(s); "
      f"{len(pdf)} hourly rows kept.")

# 6. Daylight-saving duplicates: at the November fall-back the local clock repeats
# 01:00, so two weather hours map to one hour_ts. Merge them (numeric mean, first
# summary) so every hour_ts is unique. Spring-forward hours simply do not exist
# in local time and stay missing.
n_before = len(pdf)
num_cols = [c for c in pdf.columns if c not in ("hour_ts", "summary")]
pdf = pdf.groupby("hour_ts", as_index=False).agg(
    {**{c: "mean" for c in num_cols}, "summary": "first"})[list(pdf.columns)]
print(f"Merged {n_before - len(pdf)} duplicate DST timestamp(s); {len(pdf)} unique hours.")

# 7. Metering outage removal: runs of >= OUTAGE_MIN_HOURS consecutive hours where
# the whole house (all 11 circuits, fridge included) draws < OUTAGE_TOTAL_KW_MAX kW.
# A vacant house still draws fridge/HRV load, so these are logger outages. Every
# calendar day touched by such a run is dropped so daily totals are never partial.
pdf = pdf.sort_values("hour_ts").reset_index(drop=True)
ts = pd.to_datetime(pdf["hour_ts"])
dead = pdf[appl_out].sum(axis=1) < OUTAGE_TOTAL_KW_MAX
run_id = (dead != dead.shift()).cumsum()
outage_hours = pd.Series(False, index=pdf.index)
outage_runs = []
for _, idx in pdf.groupby(run_id).groups.items():
    if dead.loc[idx[0]] and len(idx) >= OUTAGE_MIN_HOURS:
        outage_hours.loc[idx] = True
        outage_runs.append((ts.loc[idx[0]], ts.loc[idx[-1]], len(idx)))
outage_days = set(ts[outage_hours].dt.date)
for start, end, n in outage_runs:
    print(f"Metering outage: {start} -> {end} ({n} h)")
drop_mask = ts.dt.date.isin(outage_days)
pd.DataFrame({"date": sorted(outage_days)}).to_csv(str(OUTAGE_LOG_CSV), index=False)
pdf = pdf[~drop_mask].reset_index(drop=True)
print(f"Dropped {int(drop_mask.sum())} hours on {len(outage_days)} outage day(s); "
      f"{len(pdf)} hourly rows kept.")

pdf.to_parquet(parquet_path, index=False)
pdf.to_csv(csv_path, index=False)

print(f"Saved clean merged dataset to: {parquet_path} and {csv_path}")
print(f"Saved unrepaired merged dataset (baseline only) to: {HOURLY_RAW_PARQUET}")

spark.stop()
