from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF

spark = SparkSession.builder.appName("TFIDF").getOrCreate()

df = spark.read.text("books/*.txt")

tokenizer = Tokenizer(inputCol="value", outputCol="words")
words = tokenizer.transform(df)

remover = StopWordsRemover(inputCol="words", outputCol="filtered")
filtered = remover.transform(words)

tf = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=10000)
tf_df = tf.transform(filtered)

idf = IDF(inputCol="rawFeatures", outputCol="features")
idf_model = idf.fit(tf_df)
tfidf = idf_model.transform(tf_df)

tfidf.select("features").show(5, truncate=False)

spark.stop()
