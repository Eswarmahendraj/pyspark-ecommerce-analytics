"""
sales_analysis.py
-----------------
Revenue analytics using PySpark DataFrame API and Spark SQL:
  - Monthly revenue trends with MoM growth
  - Revenue by channel and country
  - Top performing days of week
  - Running totals with window functions
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import os


def monthly_revenue(orders: DataFrame, items: DataFrame) -> DataFrame:
    """Monthly revenue with MoM growth using window functions."""

    # Join and aggregate
    monthly = (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("order_year", "order_month")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("net_revenue"), 2).alias("avg_order_value"),
            F.sum("quantity").alias("total_units"),
        )
    )

    # Window for MoM growth
    w = Window.orderBy("order_year", "order_month")

    return (
        monthly
        .withColumn("prev_revenue", F.lag("total_revenue", 1).over(w))
        .withColumn("mom_growth_pct",
                    F.round(100.0 * (F.col("total_revenue") - F.col("prev_revenue"))
                            / F.col("prev_revenue"), 1))
        .withColumn("running_total",
                    F.round(F.sum("total_revenue").over(
                        w.rowsBetween(Window.unboundedPreceding, 0)), 2))
        .orderBy("order_year", "order_month")
    )


def revenue_by_channel(orders: DataFrame, items: DataFrame) -> DataFrame:
    """Revenue breakdown by acquisition channel."""
    return (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("channel")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("net_revenue"), 2).alias("avg_order_value"),
            F.countDistinct("customer_id").alias("unique_customers"),
        )
        .withColumn("revenue_share_pct",
                    F.round(100.0 * F.col("total_revenue")
                            / F.sum("total_revenue").over(Window.orderBy()), 1))
        .orderBy(F.desc("total_revenue"))
    )


def revenue_by_country(orders: DataFrame, items: DataFrame) -> DataFrame:
    """Revenue by country with rank."""
    w = Window.orderBy(F.desc("total_revenue"))
    return (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("country")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("net_revenue"), 2).alias("avg_order_value"),
            F.countDistinct("customer_id").alias("unique_customers"),
        )
        .withColumn("revenue_rank", F.rank().over(w))
        .orderBy("revenue_rank")
    )


def top_revenue_days(orders: DataFrame, items: DataFrame) -> DataFrame:
    """Revenue by day of week (1=Sunday ... 7=Saturday)."""
    days = {1:"Sunday",2:"Monday",3:"Tuesday",4:"Wednesday",
            5:"Thursday",6:"Friday",7:"Saturday"}
    days_map = F.create_map([F.lit(x) for pair in days.items() for x in pair])

    return (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("order_dow")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
        )
        .withColumn("day_name", days_map[F.col("order_dow")])
        .orderBy("order_dow")
    )


def run_spark_sql_analysis(spark: SparkSession,
                           orders: DataFrame,
                           items: DataFrame,
                           products: DataFrame) -> DataFrame:
    """Category revenue ranking using Spark SQL."""
    orders.createOrReplaceTempView("orders")
    items.createOrReplaceTempView("order_items")
    products.createOrReplaceTempView("products")

    return spark.sql("""
        SELECT
            p.category,
            COUNT(DISTINCT o.order_id)       AS total_orders,
            SUM(oi.quantity)                  AS total_units_sold,
            ROUND(SUM(oi.net_revenue), 2)     AS total_revenue,
            ROUND(AVG(oi.net_revenue), 2)     AS avg_order_value,
            ROUND(AVG(oi.discount) * 100, 1)  AS avg_discount_pct,
            RANK() OVER (ORDER BY SUM(oi.net_revenue) DESC) AS revenue_rank
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p     ON oi.product_id = p.product_id
        WHERE o.status = 'completed'
        GROUP BY p.category
        ORDER BY revenue_rank
    """)


def save_results(df: DataFrame, path: str, name: str):
    out = os.path.join(path, name)
    df.coalesce(1).write.mode("overwrite").parquet(out)
    print(f"    Saved → {out}")
