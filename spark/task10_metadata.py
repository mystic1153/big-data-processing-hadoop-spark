from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    regexp_extract, 
    col, 
    input_file_name, 
    max, 
    trim, 
    when,
    length,  # <--- Added import
    avg      # <--- Added import
)

# Initialize Spark
spark = SparkSession.builder.appName("MetadataExtraction").getOrCreate()

# 1. READ DATA & ADD FILENAME
# We need the filename to group lines belonging to the same book
df = spark.read.text("books/*.txt").withColumn("filename", input_file_name())

# 2. EXTRACT RAW METADATA (Line by Line)
# We use regex to pull data where it exists, otherwise it returns empty string
df_extracted = df.withColumn(
    "temp_title",
    regexp_extract("value", r"^Title:\s*(.*)", 1)
).withColumn(
    "temp_date", 
    # Grab the whole date string first (e.g. "January, 1995")
    regexp_extract("value", r"Release Date:\s*(.*)", 1)
).withColumn(
    "temp_language",
    regexp_extract("value", r"^Language:\s*(.*)", 1)
).withColumn(
    "temp_encoding",
    # Regex for standard Gutenberg encoding line
    regexp_extract("value", r"Character set encoding:\s*(.*)", 1)
)

# 3. GROUP BY FILE TO MERGE METADATA
# This collapses the 1000s of lines per book into 1 row per book.
# We use 'max' to pick the non-empty string for each column.
df_books = df_extracted.groupBy("filename").agg(
    max("temp_title").alias("title"),
    max("temp_date").alias("release_date"),
    max("temp_language").alias("language"),
    max("temp_encoding").alias("encoding")
)

# 4. CLEANUP
# Trim whitespace and extract just the Year from the Date for analysis
df_books = df_books.withColumn("title", trim(col("title"))) \
                   .withColumn("release_date", trim(col("release_date"))) \
                   .withColumn("language", trim(col("language"))) \
                   .withColumn("encoding", trim(col("encoding"))) \
                   .withColumn("release_year", regexp_extract("release_date", r"(\d{4})", 1))

# Filter out any files that didn't have a title (e.g., empty files or bad reads)
df_final = df_books.filter(col("title") != "")

# ==========================================
# OUTPUTS
# ==========================================

print("--- 1. List of Books (Title, Date, Language, Encoding) ---")
# This shows the actual Title strings as you requested (not length)
df_final.select("title", "release_date", "language", "encoding").show(truncate=False)

print("--- 2. Count by Release Year ---")
df_final.groupBy("release_year").count().orderBy("release_year").show()

print("--- 3. Count by Language ---")
df_final.groupBy("language").count().orderBy(col("count").desc()).show()

print("--- 4. Count by Encoding ---")
df_final.groupBy("encoding").count().show()

# --- ADDED: Average Title Length Analysis ---
print("--- 5. Average Title Length (in characters) ---")
df_final.select(avg(length("title")).alias("avg_title_length")).show()

spark.stop()
