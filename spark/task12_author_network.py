from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_extract, col, abs, count

spark = SparkSession.builder.appName("AuthorInfluence").getOrCreate()

# Load books
df = spark.read.text("books/*.txt")

# Extract author and year
df = df.withColumn(
    "author",
    regexp_extract("value", r"Author:\s*(.*)", 1)
).withColumn(
    "year",
    regexp_extract("value", r"Release Date:.*?(\d{4})", 1)
)

# Keep valid metadata rows
df = df.filter(col("author") != "").filter(col("year") != "")

# ----- INFLUENCE SPECIFICATION -----
MAX_YEAR_GAP = 100   # relaxed for demonstration

# Build edges (author → author)
edges = df.alias("a").join(
    df.alias("b"),
    (col("a.author") != col("b.author")) &
    (abs(col("a.year").cast("int") - col("b.year").cast("int")) <= MAX_YEAR_GAP)
).select(
    col("a.author").alias("author1"),
    col("b.author").alias("author2")
)

print("AUTHOR INFLUENCE EDGES")
edges.show()

# ----- OUT-DEGREE -----
out_degree = edges.groupBy("author1") \
    .agg(count("author2").alias("out_degree"))

print("OUT-DEGREE (Influence Given)")
out_degree.show()

# ----- IN-DEGREE -----
in_degree = edges.groupBy("author2") \
    .agg(count("author1").alias("in_degree"))

print("IN-DEGREE (Influence Received)")
in_degree.show()

spark.stop()

