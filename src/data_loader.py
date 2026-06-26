"""
data_loader.py
--------------
Loads all CSV datasets into Spark DataFrames with schema enforcement,
data quality checks, and null handling.
"""
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType,
    IntegerType, DoubleType, BooleanType, DateType
)


# ── Schemas ───────────────────────────────────────────────
CUSTOMER_SCHEMA = StructType([
    StructField("customer_id",    StringType(),  False),
    StructField("first_name",     StringType(),  True),
    StructField("last_name",      StringType(),  True),
    StructField("email",          StringType(),  True),
    StructField("age",            IntegerType(), True),
    StructField("gender",         StringType(),  True),
    StructField("country",        StringType(),  True),
    StructField("city",           StringType(),  True),
    StructField("signup_date",    StringType(),  True),
    StructField("signup_channel", StringType(),  True),
    StructField("is_subscribed",  StringType(),  True),
])

PRODUCT_SCHEMA = StructType([
    StructField("product_id",   StringType(),  False),
    StructField("product_name", StringType(),  True),
    StructField("category",     StringType(),  True),
    StructField("brand",        StringType(),  True),
    StructField("price",        DoubleType(),  True),
    StructField("cost",         DoubleType(),  True),
    StructField("gross_margin", DoubleType(),  True),
    StructField("stock_qty",    IntegerType(), True),
])

ORDER_SCHEMA = StructType([
    StructField("order_id",       StringType(), False),
    StructField("customer_id",    StringType(), True),
    StructField("order_date",     StringType(), True),
    StructField("order_time",     StringType(), True),
    StructField("channel",        StringType(), True),
    StructField("status",         StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("country",        StringType(), True),
    StructField("city",           StringType(), True),
])

ORDER_ITEM_SCHEMA = StructType([
    StructField("item_id",    StringType(),  False),
    StructField("order_id",   StringType(),  True),
    StructField("product_id", StringType(),  True),
    StructField("quantity",   IntegerType(), True),
    StructField("unit_price", DoubleType(),  True),
    StructField("discount",   DoubleType(),  True),
    StructField("line_total", DoubleType(),  True),
])

RETURN_SCHEMA = StructType([
    StructField("return_id",     StringType(), False),
    StructField("order_id",      StringType(), True),
    StructField("customer_id",   StringType(), True),
    StructField("return_date",   StringType(), True),
    StructField("reason",        StringType(), True),
    StructField("refund_amount", DoubleType(), True),
    StructField("status",        StringType(), True),
])


def load_csv(spark: SparkSession, path: str, schema: StructType) -> DataFrame:
    return (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "DROPMALFORMED")
        .schema(schema)
        .csv(path)
    )


def load_all(spark: SparkSession, data_dir: str = "data") -> dict:
    """Load all datasets and return as a dictionary of DataFrames."""
    print("\n  Loading datasets...")

    dfs = {
        "customers":   load_csv(spark, f"{data_dir}/customers.csv",   CUSTOMER_SCHEMA),
        "products":    load_csv(spark, f"{data_dir}/products.csv",     PRODUCT_SCHEMA),
        "orders":      load_csv(spark, f"{data_dir}/orders.csv",       ORDER_SCHEMA),
        "order_items": load_csv(spark, f"{data_dir}/order_items.csv",  ORDER_ITEM_SCHEMA),
        "returns":     load_csv(spark, f"{data_dir}/returns.csv",      RETURN_SCHEMA),
    }

    for name, df in dfs.items():
        count = df.count()
        nulls = sum(df.filter(F.col(c).isNull()).count()
                    for c in df.columns[:3])
        print(f"    {name:<15} {count:>9,} rows  |  nulls in key cols: {nulls}")

    return dfs


def clean_orders(orders: DataFrame) -> DataFrame:
    """Clean and enrich orders with derived columns."""
    return (
        orders
        .withColumn("order_date", F.to_date("order_date", "yyyy-MM-dd"))
        .withColumn("order_year",  F.year("order_date"))
        .withColumn("order_month", F.month("order_date"))
        .withColumn("order_quarter", F.quarter("order_date"))
        .withColumn("order_dow",   F.dayofweek("order_date"))
        .withColumn("is_completed", F.col("status") == F.lit("completed"))
        .withColumn("is_returned",  F.col("status") == F.lit("returned"))
        .withColumn("is_cancelled", F.col("status") == F.lit("cancelled"))
        .dropDuplicates(["order_id"])
        .na.fill({"channel": "Unknown", "payment_method": "Unknown"})
    )


def clean_order_items(items: DataFrame) -> DataFrame:
    """Clean order items and add net revenue."""
    return (
        items
        .withColumn("net_revenue",
                    F.round(F.col("unit_price") * F.col("quantity")
                            * (F.lit(1.0) - F.col("discount")), 2))
        .withColumn("is_discounted", F.col("discount") > F.lit(0.0))
        .dropDuplicates(["item_id"])
        .na.drop(subset=["order_id", "product_id"])
    )
