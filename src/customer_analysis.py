"""
customer_analysis.py
--------------------
Customer analytics using PySpark MLlib:
  - RFM feature engineering
  - K-Means clustering (customer segmentation)
  - Customer LTV calculation
  - Churn risk scoring
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler, StandardScaler, MinMaxScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml import Pipeline


def build_rfm_features(customers: DataFrame,
                       orders: DataFrame,
                       items: DataFrame) -> DataFrame:
    """
    Build RFM features for each customer:
    - Recency   : days since last order
    - Frequency : number of completed orders
    - Monetary  : total revenue
    """
    completed = orders.filter(F.col("is_completed"))

    # Latest date in dataset
    max_date = completed.agg(F.max("order_date")).collect()[0][0]

    # Order-level revenue
    order_revenue = (
        completed
        .join(items, "order_id")
        .groupBy("order_id", "customer_id", "order_date")
        .agg(F.round(F.sum("net_revenue"), 2).alias("order_revenue"))
    )

    # RFM aggregation
    rfm = (
        order_revenue
        .groupBy("customer_id")
        .agg(
            F.datediff(F.lit(max_date), F.max("order_date")).alias("recency_days"),
            F.count("order_id").alias("frequency"),
            F.round(F.sum("order_revenue"), 2).alias("monetary"),
            F.round(F.avg("order_revenue"), 2).alias("avg_order_value"),
            F.min("order_date").alias("first_order_date"),
            F.max("order_date").alias("last_order_date"),
        )
    )

    # Join with customer demographics
    return (
        customers
        .join(rfm, "customer_id", "left")
        .na.fill({"recency_days": 999, "frequency": 0, "monetary": 0.0,
                  "avg_order_value": 0.0})
    )


def run_kmeans_segmentation(rfm_df: DataFrame, k: int = 5) -> DataFrame:
    """
    Apply K-Means clustering on RFM features.
    Returns DataFrame with cluster label and segment name.
    """
    # Only cluster customers with at least 1 order
    active = rfm_df.filter(F.col("frequency") > 0)

    # Feature vector
    assembler = VectorAssembler(
        inputCols=["recency_days", "frequency", "monetary"],
        outputCol="raw_features"
    )

    # Scale features
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True, withMean=True
    )

    # K-Means
    kmeans = KMeans(
        featuresCol="features",
        predictionCol="cluster",
        k=k,
        seed=42,
        maxIter=20
    )

    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model    = pipeline.fit(active)
    clustered = model.transform(active)

    # Silhouette score
    evaluator = ClusteringEvaluator(
        featuresCol="features", predictionCol="cluster",
        metricName="silhouette"
    )
    score = evaluator.evaluate(clustered)
    print(f"    K-Means Silhouette Score: {score:.4f}")

    # Label clusters based on RFM means
    cluster_stats = (
        clustered
        .groupBy("cluster")
        .agg(
            F.round(F.avg("recency_days"), 1).alias("avg_recency"),
            F.round(F.avg("frequency"), 2).alias("avg_frequency"),
            F.round(F.avg("monetary"), 2).alias("avg_monetary"),
        )
    )

    # Assign human-readable segment names
    cluster_stats.show()

    # Map clusters to segments using RFM logic
    segment_udf = F.udf(lambda r, f, m: (
        "Champion"         if r <= 30  and f >= 10 and m >= 500  else
        "Loyal Customer"   if r <= 60  and f >= 5  and m >= 200  else
        "Potential Loyalist" if r <= 90 and f >= 3               else
        "At Risk"          if r >= 180 and f >= 5               else
        "Lost"             if r >= 300                           else
        "New Customer"     if f <= 2   and r <= 60              else
        "Needs Attention"
    ))

    return (
        clustered
        .withColumn("rfm_segment",
                    segment_udf(
                        F.col("recency_days"),
                        F.col("frequency"),
                        F.col("monetary")
                    ))
        .withColumn("ltv_tier",
                    F.when(F.col("monetary") >= 500, "Platinum")
                     .when(F.col("monetary") >= 200, "Gold")
                     .when(F.col("monetary") >= 50,  "Silver")
                     .otherwise("Bronze"))
        .select(
            "customer_id", "first_name", "last_name", "country", "city",
            "age", "signup_channel", "recency_days", "frequency", "monetary",
            "avg_order_value", "cluster", "rfm_segment", "ltv_tier",
            "first_order_date", "last_order_date"
        )
    )


def segment_summary(segmented: DataFrame) -> DataFrame:
    """Summary statistics per RFM segment."""
    return (
        segmented
        .groupBy("rfm_segment")
        .agg(
            F.count("customer_id").alias("customer_count"),
            F.round(F.avg("recency_days"), 1).alias("avg_recency_days"),
            F.round(F.avg("frequency"), 2).alias("avg_frequency"),
            F.round(F.avg("monetary"), 2).alias("avg_monetary"),
            F.round(F.sum("monetary"), 2).alias("total_revenue"),
        )
        .withColumn("revenue_share_pct",
                    F.round(100.0 * F.col("total_revenue")
                            / F.sum("total_revenue").over(Window.orderBy()), 1))
        .orderBy(F.desc("total_revenue"))
    )
