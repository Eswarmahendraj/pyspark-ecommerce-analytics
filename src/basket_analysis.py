"""
basket_analysis.py
------------------
Market Basket Analysis using PySpark MLlib FP-Growth algorithm.
Finds frequent itemsets and association rules:
  "Customers who buy X also tend to buy Y"
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.ml.fpm import FPGrowth


def prepare_baskets(orders: DataFrame,
                    items: DataFrame,
                    products: DataFrame) -> DataFrame:
    """
    Create transaction baskets — one row per order,
    with a list of product categories purchased.
    """
    return (
        orders.filter(F.col("is_completed"))
        .join(items, "order_id")
        .join(products.select("product_id", "category", "product_name"), "product_id")
        .groupBy("order_id")
        .agg(F.collect_set("category").alias("items"))
        .filter(F.size("items") >= 2)   # Only multi-item baskets
    )


def run_fpgrowth(baskets: DataFrame,
                 min_support: float = 0.02,
                 min_confidence: float = 0.3) -> tuple:
    """
    Run FP-Growth algorithm.
    Returns (frequent_itemsets, association_rules)
    """
    fpgrowth = FPGrowth(
        itemsCol="items",
        minSupport=min_support,
        minConfidence=min_confidence
    )
    model = fpgrowth.fit(baskets)

    freq_itemsets = (
        model.freqItemsets
        .filter(F.size("items") >= 2)
        .orderBy(F.desc("freq"))
    )

    rules = (
        model.associationRules
        .withColumn("antecedent_str", F.array_join("antecedent", " + "))
        .withColumn("consequent_str", F.array_join("consequent", " → "))
        .withColumn("lift_score",
                    F.round(F.col("confidence") / F.col("lift"), 4))
        .select(
            "antecedent_str",
            "consequent_str",
            F.round("confidence", 4).alias("confidence"),
            F.round("lift", 4).alias("lift"),
            "freq",
        )
        .orderBy(F.desc("lift"))
    )

    return freq_itemsets, rules


def product_affinity(orders: DataFrame,
                     items: DataFrame,
                     products: DataFrame) -> DataFrame:
    """
    Co-purchase affinity — which products are bought together most.
    Uses self-join on order items.
    """
    # Items with product names
    enriched = (
        items
        .join(products.select("product_id", "product_name", "category"), "product_id")
        .join(orders.filter(F.col("is_completed")).select("order_id"), "order_id")
        .select("order_id", "product_name", "category")
    )

    # Self-join to find co-purchases
    return (
        enriched.alias("a")
        .join(
            enriched.alias("b"),
            (F.col("a.order_id") == F.col("b.order_id"))
            & (F.col("a.product_name") < F.col("b.product_name")),
        )
        .groupBy(
            F.col("a.product_name").alias("product_a"),
            F.col("b.product_name").alias("product_b"),
            F.col("a.category").alias("category_a"),
            F.col("b.category").alias("category_b"),
        )
        .agg(F.count("*").alias("co_purchase_count"))
        .orderBy(F.desc("co_purchase_count"))
        .limit(50)
    )
