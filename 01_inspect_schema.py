import os
from config import HADOOP_HOME, WEATHER_DIR
import glob

os.environ["HADOOP_HOME"] = HADOOP_HOME
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder.appName("Weather_Schema_Inspection")
    .master("local[*]")
    .config("spark.hadoop.hadoop.home.dir", HADOOP_HOME)
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

weather_files = sorted(glob.glob(os.path.join(str(WEATHER_DIR), "*.csv")))
print(f"Found CSV files in {WEATHER_DIR}:", weather_files)

for path in weather_files:
  print("=" * 60)
  print(f"FILE: {path}")
  df = spark.read.csv(path, header=True, inferSchema=True)
  print(f"Row count: {df.count()}")
  print("Columns:", df.columns)
  df.show(2, truncate=False)

spark.stop()
