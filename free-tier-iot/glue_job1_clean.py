import sys
from awsglue.utils import getResolvedOptions
from pyspark.sql import SparkSession, functions as F

args = getResolvedOptions(sys.argv, ["INPUT_S3", "OUTPUT_S3"])
spark = SparkSession.builder.getOrCreate()

# Read CSV with header
df = spark.read.option("header", True).csv(args["INPUT_S3"])

# Cast + basic cleaning
df = (
  df.withColumn("timestamp", F.to_timestamp("timestamp"))
    .withColumn("temperature_c", F.col("temperature_c").cast("double"))
    .withColumn("humidity_pct", F.col("humidity_pct").cast("double"))
    .dropna(subset=["timestamp","temperature_c","humidity_pct"])
    .filter((F.col("temperature_c") > -50) & (F.col("temperature_c") < 60))
    .filter((F.col("humidity_pct") >= 0) & (F.col("humidity_pct") <= 100))
)

# Write as Parquet
df.write.mode("overwrite").parquet(args["OUTPUT_S3"])
