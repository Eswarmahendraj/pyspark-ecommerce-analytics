"""
main.py
-------
PySpark E-commerce Retail Analytics — Full Pipeline

Usage:
    python main.py

Runs:
  1. Data loading + quality checks
  2. Sales trend analysis (Spark SQL + window functions)
  3. Customer segmentation (K-Means MLlib)
  4. Market basket analysis (FP-Growth MLlib)
  5. Product performance analytics
  6. Saves all results as Parquet files
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))

from src.spark_session    import get_spark
from src.data_loader      import load_all, clean_orders, clean_order_items
from src.sales_analysis   import (monthly_revenue, revenue_by_channel,
                                   revenue_by_country, top_revenue_days,
                                   run_spark_sql_analysis, save_results)
from src.customer_analysis import (build_rfm_features, run_kmeans_segmentation,
                                    segment_summary)
from src.basket_analysis   import prepare_baskets, run_fpgrowth, product_affinity
from src.product_analysis  import product_performance, category_summary, discount_impact

OUTPUT_DIR = "outputs/parquet"


def section(title: str):
    print(f"\n{'='*58}")
    print(f"  {title}")
    print(f"{'='*58}")


def main():
    start = time.time()
    print("\n" + "="*58)
    print("  PYSPARK E-COMMERCE RETAIL ANALYTICS PIPELINE")
    print("="*58)

    # ── Spark Session ─────────────────────────────────────
    print("\n  Starting SparkSession (local mode)...")
    spark = get_spark("EcommerceRetailAnalytics")
    print(f"  Spark version: {spark.version}")

    # ── 1. Load Data ──────────────────────────────────────
    section("1. Loading & Validating Data")
    dfs    = load_all(spark, data_dir="data")
    orders = clean_orders(dfs["orders"])
    items  = clean_order_items(dfs["order_items"])
    customers = dfs["customers"]
    products  = dfs["products"]
    returns   = dfs["returns"].withColumn(
        "status", __import__("pyspark.sql.functions", fromlist=["lower"]).lower("status")
    )

    total_records = sum(df.count() for df in dfs.values())
    print(f"\n  Total records loaded: {total_records:,}")

    # ── 2. Sales Analysis ─────────────────────────────────
    section("2. Sales Trend Analysis")

    print("  Monthly revenue with MoM growth...")
    monthly = monthly_revenue(orders, items)
    monthly.show(12, truncate=False)
    save_results(monthly, OUTPUT_DIR, "monthly_revenue")

    print("  Revenue by channel...")
    by_channel = revenue_by_channel(orders, items)
    by_channel.show(truncate=False)
    save_results(by_channel, OUTPUT_DIR, "revenue_by_channel")

    print("  Revenue by country...")
    by_country = revenue_by_country(orders, items)
    by_country.show(truncate=False)
    save_results(by_country, OUTPUT_DIR, "revenue_by_country")

    print("  Spark SQL — Category revenue ranking...")
    cat_sql = run_spark_sql_analysis(spark, orders, items, products)
    cat_sql.show(truncate=False)
    save_results(cat_sql, OUTPUT_DIR, "category_revenue_sql")

    # ── 3. Customer Segmentation ──────────────────────────
    section("3. Customer Segmentation (K-Means MLlib)")

    print("  Building RFM features...")
    rfm_df = build_rfm_features(customers, orders, items)
    print(f"  Customers with orders: {rfm_df.filter('frequency > 0').count():,}")

    print("  Running K-Means clustering (k=5)...")
    segmented = run_kmeans_segmentation(rfm_df, k=5)

    print("  Segment summary:")
    seg_summary = segment_summary(segmented)
    seg_summary.show(truncate=False)

    save_results(segmented,   OUTPUT_DIR, "customer_segments")
    save_results(seg_summary, OUTPUT_DIR, "segment_summary")

    # ── 4. Market Basket Analysis ─────────────────────────
    section("4. Market Basket Analysis (FP-Growth MLlib)")

    print("  Preparing transaction baskets...")
    baskets = prepare_baskets(orders, items, products)
    basket_count = baskets.count()
    print(f"  Multi-item baskets: {basket_count:,}")

    print("  Running FP-Growth (min_support=0.02, min_confidence=0.3)...")
    freq_itemsets, rules = run_fpgrowth(baskets, min_support=0.02, min_confidence=0.3)

    print("  Top frequent itemsets:")
    freq_itemsets.show(10, truncate=False)

    print("  Top association rules:")
    rules.show(10, truncate=False)

    save_results(freq_itemsets, OUTPUT_DIR, "frequent_itemsets")
    save_results(rules,         OUTPUT_DIR, "association_rules")

    print("  Product co-purchase affinity...")
    affinity = product_affinity(orders, items, products)
    affinity.show(10, truncate=False)
    save_results(affinity, OUTPUT_DIR, "product_affinity")

    # ── 5. Product Performance ────────────────────────────
    section("5. Product Performance Analytics")

    print("  Computing product metrics...")
    prod_perf = product_performance(orders, items, products, returns)
    prod_perf.show(10, truncate=False)

    print("  Category summary...")
    cat_summary = category_summary(prod_perf)
    cat_summary.show(truncate=False)

    print("  Discount impact analysis...")
    disc = discount_impact(orders, items)
    disc.show(truncate=False)

    save_results(prod_perf,   OUTPUT_DIR, "product_performance")
    save_results(cat_summary, OUTPUT_DIR, "category_summary")
    save_results(disc,        OUTPUT_DIR, "discount_impact")

    # ── Summary ───────────────────────────────────────────
    section("Pipeline Complete")
    elapsed = round(time.time() - start, 1)
    print(f"  Records processed : {total_records:,}")
    print(f"  Time elapsed      : {elapsed}s")
    print(f"  Output location   : {OUTPUT_DIR}/")
    print(f"\n  Results saved as Parquet — load with:")
    print(f"    spark.read.parquet('outputs/parquet/monthly_revenue')")
    print()

    spark.stop()


if __name__ == "__main__":
    main()
