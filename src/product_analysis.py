"""
product_analysis.py
-------------------
Product-level analytics:
  - Best sellers by revenue and units
  - Return rate analysis
  - Category performance
  - Discount impact on revenue
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def product_performance(orders: DataFrame,
                        items: DataFrame,
                        products: DataFrame,
                        returns: DataFrame) -> DataFrame:
    """Full product performance metrics."""
    # Sales metrics
    sales = (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("product_id")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.sum("quantity").alias("total_units_sold"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("net_revenue"), 2).alias("avg_revenue_per_order"),
            F.round(F.avg("discount") * 100, 1).alias("avg_discount_pct"),
        )
    )

    # Return metrics
    ret = (
        returns.filter(F.col("status") == F.lit("approved"))
        .join(items.select("order_id","product_id"), "order_id")
        .groupBy("product_id")
        .agg(
            F.count("return_id").alias("total_returns"),
            F.round(F.sum("refund_amount"), 2).alias("total_refunded"),
        )
    )

    # Windows for ranking
    w_all = Window.orderBy(F.desc("total_revenue"))
    w_cat = Window.partitionBy("category").orderBy(F.desc("total_units_sold"))

    return (
        products
        .join(sales, "product_id", "left")
        .join(ret,   "product_id", "left")
        .na.fill({"total_orders": 0, "total_units_sold": 0,
                  "total_revenue": 0.0, "total_returns": 0})
        .withColumn("return_rate_pct",
                    F.round(100.0 * F.col("total_returns")
                            / F.greatest(F.col("total_units_sold"), F.lit(1)), 1))
        .withColumn("gross_profit",
                    F.round(F.col("total_revenue") * F.col("gross_margin"), 2))
        .withColumn("revenue_rank",       F.rank().over(w_all))
        .withColumn("rank_in_category",   F.rank().over(w_cat))
        .orderBy("revenue_rank")
    )


def category_summary(product_df: DataFrame) -> DataFrame:
    """Aggregate product metrics by category."""
    return (
        product_df
        .groupBy("category")
        .agg(
            F.count("product_id").alias("num_products"),
            F.sum("total_orders").alias("total_orders"),
            F.sum("total_units_sold").alias("total_units"),
            F.round(F.sum("total_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("return_rate_pct"), 1).alias("avg_return_rate_pct"),
            F.round(F.avg("gross_margin") * 100, 1).alias("avg_gross_margin_pct"),
        )
        .withColumn("revenue_share_pct",
                    F.round(100.0 * F.col("total_revenue")
                            / F.sum("total_revenue").over(Window.orderBy()), 1))
        .orderBy(F.desc("total_revenue"))
    )


def discount_impact(orders: DataFrame, items: DataFrame) -> DataFrame:
    """Compare revenue metrics for discounted vs non-discounted orders."""
    return (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .groupBy("is_discounted")
        .agg(
            F.count("order_id").alias("total_line_items"),
            F.round(F.avg("net_revenue"), 2).alias("avg_revenue"),
            F.round(F.sum("net_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("discount") * 100, 1).alias("avg_discount_pct"),
            F.round(F.avg("quantity"), 2).alias("avg_quantity"),
        )
        .orderBy("is_discounted")
    )
