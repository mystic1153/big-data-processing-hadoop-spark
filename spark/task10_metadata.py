from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_extract, col, length, avg

spark = SparkSession.builder.appName("MetadataExtraction").getOrCreate()

df = spark.read.text("books/*.txt")

# Extract metadata
df = df.withColumn(
    "title",
    regexp_extract("value", r"^Title:\s*(.*)", 1)
).withColumn(
    "release_year",
    regexp_extract("value", r"Release Date:.*?(\d{4})", 1)
).withColumn(
    "language",
    regexp_extract("value", r"^Language:\s*(.*)", 1)
)

# FILTER ONLY METADATA ROWS
df_meta = df.filter(
    (col("title") != "") |
    (col("release_year") != "") |
    (col("language") != "")
)

# Aggregations
df_meta.groupBy("release_year").count().show()
df_meta.groupBy("language").count().show()
df_meta.select(avg(length("title")).alias("avg_title_length")).show()

spark.stop()

