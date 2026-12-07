import os
os.environ["HADOOP_HOME"] = "C:\\hadoop"
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("SetupTest") \
    .master("local[*]") \
    .getOrCreate()

print("Spark Version:", spark.version)
df = spark.createDataFrame([("Hot", 420.5), ("Cold", 310.2)], ["Weather", "Load_kWh"])
df.show()
spark.stop()