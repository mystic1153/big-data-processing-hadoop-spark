from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_extract, col, abs as spark_abs, input_file_name, max

spark = SparkSession.builder.appName("AuthorInfluence_Real").getOrCreate()

# 1. Load Data
df = spark.read.text("books/*.txt").withColumn("filename", input_file_name())

# 2. Extract Metadata
# Using the robust regex that worked before
df_extracted = df.withColumn("raw_author", regexp_extract("value", r"(?i)^Author\s*:\s*(.*)", 1)) \
                 .withColumn("raw_year", regexp_extract("value", r"(?i)Release Date\s*:\s*.*?(\d{4})", 1))

# 3. Aggregate per Book
authors_df = df_extracted.groupBy("filename").agg(
    max("raw_author").alias("author"),
    max("raw_year").alias("year")
)

# 4. Clean Data (Strict Filter)
clean_authors = authors_df.filter(
    (col("author") != "") & 
    (col("year") != "") & 
    (~col("author").contains("Project Gutenberg")) 
).select("author", "year").distinct()

print(f"\n--- FOUND {clean_authors.count()} REAL AUTHORS ---")
clean_authors.show(truncate=False)

# 5. Create Network (Self-Join)
# Window = 20 years to ensure connections between these specific authors
X = 20
a1 = clean_authors.alias("a1")
a2 = clean_authors.alias("a2")

network_df = a1.join(a2, 
    (col("a1.author") != col("a2.author")) & 
    (spark_abs(col("a1.year") - col("a2.year")) <= X)
).select(
    col("a1.author").alias("Influencer"), 
    col("a2.author").alias("Follower")
)

# 6. Final Outputs for PDF
print(f"\n--- Influence Network (Same Era: {X} years) ---")
network_df.show(10, truncate=False)

print("\n--- Top 5 Authors by In-Degree (Most Influenced) ---")
network_df.groupBy("Follower").count().orderBy(col("count").desc()).show(5, truncate=False)

print("\n--- Top 5 Authors by Out-Degree (Most Influential) ---")
network_df.groupBy("Influencer").count().orderBy(col("count").desc()).show(5, truncate=False)

spark.stop()
