from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, Normalizer
from pyspark.sql.functions import input_file_name, col, udf
from pyspark.sql.types import FloatType

spark = SparkSession.builder.appName("BookSimilarity").getOrCreate()

# 1. Load Data & Keep Filename
df = spark.read.text("books/*.txt").withColumn("filename", input_file_name())

# 2. Pipeline: Tokenize -> Remove Stop Words -> TF -> IDF
tokenizer = Tokenizer(inputCol="value", outputCol="words")
words = tokenizer.transform(df)

remover = StopWordsRemover(inputCol="words", outputCol="filtered")
filtered = remover.transform(words)

tf = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=10000)
tf_df = tf.transform(filtered)

idf = IDF(inputCol="rawFeatures", outputCol="features")
idf_model = idf.fit(tf_df)
tfidf = idf_model.transform(tf_df)

# 3. Normalize (Required for Cosine Similarity)
normalizer = Normalizer(inputCol="features", outputCol="norm_features")
# NOTE: We keep ALL columns here (don't select yet) so 'features' is preserved
data = normalizer.transform(tfidf)

# --- SIMILARITY CALCULATION ---

# Grab the first book as the "Target"
target_book = data.limit(1).collect()[0]
target_vec = target_book["norm_features"]
target_name = target_book["filename"]

# Define Cosine Similarity UDF
def cosine_similarity(v1):
    return float(v1.dot(target_vec))

cosine_udf = udf(cosine_similarity, FloatType())

# Calculate Similarity
data_with_sim = data.withColumn("similarity_score", cosine_udf("norm_features"))

# --- FINAL OUTPUT ---
# Now we select BOTH 'features' (what you had before) AND 'similarity_score'
print(f"Top 5 Books Similar to: {target_name}")

data_with_sim.filter(col("filename") != target_name) \
             .select("filename", "features", "similarity_score") \
             .orderBy(col("similarity_score").desc()) \
             .show(5, truncate=False)

spark.stop()
