# PySpark E-Commerce Retail Analytics

> **Large-scale e-commerce analytics pipeline built with Apache Spark.**
> Processes 160,000+ records using PySpark DataFrames, Spark SQL,
> and MLlib for customer segmentation and market basket analysis.

---

## Project Overview

This project demonstrates production-grade big data analytics on an e-commerce retail dataset using Apache Spark (PySpark). The pipeline covers the full analytical lifecycle — from raw data ingestion and quality checks through to machine learning-powered customer segmentation and product recommendations.

---

## Dataset Scale

| File | Records | Description |
|---|---|---|
| `customers.csv` | 2,000 | Customer demographics + acquisition channel |
| `products.csv` | 67 | Product catalogue with margins |
| `orders.csv` | 50,000 | Orders across 8 countries |
| `order_items.csv` | ~105,000 | Line items with discounts |
| `returns.csv` | ~5,000 | Return requests with reasons |
| **Total** | **~162,000** | |

---

## Analytics Modules

### 1. Sales Trend Analysis (`src/sales_analysis.py`)
- Monthly revenue with **month-over-month growth** using window functions
- **Running totals** with `Window.unboundedPreceding`
- Revenue breakdown by **channel** and **country**
- **Spark SQL** category ranking query

### 2. Customer Segmentation (`src/customer_analysis.py`)
- **RFM feature engineering** (Recency, Frequency, Monetary)
- **K-Means clustering** (MLlib) — groups customers into 5 segments
- **Silhouette score** evaluation
- Customer LTV tiers: Platinum / Gold / Silver / Bronze
- Segments: Champion, Loyal, At Risk, Lost, Needs Attention

### 3. Market Basket Analysis (`src/basket_analysis.py`)
- **FP-Growth algorithm** (MLlib) — finds frequent product combinations
- **Association rules** with confidence and lift scores
- *"Customers who buy Electronics also tend to buy..."*
- Product co-purchase affinity matrix

### 4. Product Performance (`src/product_analysis.py`)
- Revenue and units sold per product
- **Return rate analysis** by product and category
- **Discount impact** — discounted vs non-discounted order comparison
- Gross profit and margin analysis
- Demand ranking within category

---

## Key PySpark Concepts Demonstrated

| Concept | Where Used |
|---|---|
| SparkSession configuration | `src/spark_session.py` |
| Schema enforcement on CSV read | `src/data_loader.py` |
| DataFrame API (filter, join, groupBy, agg) | All modules |
| Window functions (lag, rank, sum over rows) | `sales_analysis.py` |
| Spark SQL with temp views | `sales_analysis.py` |
| MLlib Pipeline (VectorAssembler + StandardScaler + KMeans) | `customer_analysis.py` |
| FP-Growth association rules | `basket_analysis.py` |
| UDFs (User Defined Functions) | `customer_analysis.py` |
| Parquet write with coalesce | All modules |
| Null handling (na.fill, na.drop) | `data_loader.py` |
| Deduplication (dropDuplicates) | `data_loader.py` |

---

## Setup & Usage

### Prerequisites
- Python 3.9+
- Java 8 or 11 (required for Spark) — `java -version` to check
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/Eswarmahendraj/pyspark-ecommerce-analytics.git
cd pyspark-ecommerce-analytics

# Install dependencies
pip install -r requirements.txt

# Generate datasets
python data/generate_data.py
```

### Run the Full Pipeline

```bash
python main.py
```

### Run Individual Modules

```python
from pyspark.sql import SparkSession
from src.spark_session import get_spark
from src.data_loader import load_all, clean_orders, clean_order_items
from src.sales_analysis import monthly_revenue

spark = get_spark()
dfs   = load_all(spark)
orders = clean_orders(dfs["orders"])
items  = clean_order_items(dfs["order_items"])

monthly = monthly_revenue(orders, items)
monthly.show(12)
```

### Read Output Parquet Files

```python
spark.read.parquet("outputs/parquet/monthly_revenue").show()
spark.read.parquet("outputs/parquet/customer_segments").show()
spark.read.parquet("outputs/parquet/association_rules").show()
```

---

## Project Structure

```
pyspark-ecommerce-analytics/
├── main.py                        # Full pipeline entry point
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── generate_data.py           # Generates all CSV datasets
│   ├── customers.csv
│   ├── products.csv
│   ├── orders.csv
│   ├── order_items.csv
│   └── returns.csv
│
├── src/
│   ├── spark_session.py           # SparkSession factory
│   ├── data_loader.py             # CSV loading + schema + cleaning
│   ├── sales_analysis.py          # Revenue trends + Spark SQL
│   ├── customer_analysis.py       # RFM + K-Means segmentation
│   ├── basket_analysis.py         # FP-Growth market basket
│   └── product_analysis.py        # Product metrics + returns
│
└── outputs/
    └── parquet/                   # All results saved here
        ├── monthly_revenue/
        ├── revenue_by_channel/
        ├── customer_segments/
        ├── association_rules/
        └── ...
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| **Apache Spark 3.4+** | Distributed data processing |
| **PySpark** | Python API for Spark |
| **Spark MLlib** | K-Means clustering + FP-Growth |
| **Spark SQL** | SQL queries on DataFrames |
| **Python 3.9+** | Pipeline orchestration |
| **Parquet** | Columnar output format |

---

## Author

**Eswar Mahendra Jakkamsetti** · Data Analyst · Berlin, Germany
[linkedin.com/in/mahendrajak/](https://www.linkedin.com/in/mahendrajak/) · [github.com/Eswarmahendraj](https://github.com/Eswarmahendraj)

---

## License

MIT License
