import sys
from awsglue.utils import getResolvedOptions
from pyspark.sql import SparkSession, functions as F

args = getResolvedOptions(sys.argv, ["INPUT_S3", "OUTPUT_TRAIN_S3"])
spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet(args["INPUT_S3"])

# 5-minute window averages
win = F.window("timestamp", "5 minutes")
agg = (df.groupBy(win)
         .agg(F.avg("temperature_c").alias("avg_temp"),
              F.avg("humidity_pct").alias("avg_humidity")))

# Flatten window, add simple time features
out = (agg
       .withColumn("window_start", F.col("window").getField("start"))
       .drop("window")
       .withColumn("hour", F.hour("window_start"))
       .withColumn("dow", F.dayofweek("window_start")))  # 1=Sun..7=Sat

# Training CSV for XGBoost: label first column (predict avg_temp)
final = out.select("avg_temp","avg_humidity","hour","dow")

(final.coalesce(1)                # small demo -> single file
 .write.mode("overwrite")
 .option("header","false")
 .csv(args["OUTPUT_TRAIN_S3"]))
