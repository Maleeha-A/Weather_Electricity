import os
import glob
os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Weather_Schema_Inspection") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

weather_files = sorted(glob.glob("data/raw/*.csv"))
print("Found CSV files in data/raw/:", weather_files)

for path in weather_files:
    print("=" * 60)
    print(f"FILE: {path}")
    df = spark.read.csv(path, header=True, inferSchema=True)
    print(f"Row count: {df.count()}")
    print("Columns:", df.columns)
    df.show(2, truncate=False)

spark.stop()