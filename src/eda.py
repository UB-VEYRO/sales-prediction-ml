from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "superstore_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_FILE)

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Overall business summary
print("\n1. BUSINESS SUMMARY")
print(f"Total Sales: ${df['Sales'].sum():,.2f}")
print(f"Total Profit: ${df['Profit'].sum():,.2f}")
print(f"Total Quantity Sold: {df['Quantity'].sum():,}")
print(f"Average Sales: ${df['Sales'].mean():,.2f}")
print(f"Average Profit: ${df['Profit'].mean():,.2f}")

# 2. Sales by category
category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)

plt.figure(figsize=(9, 5))
category_sales.plot(kind="bar")
plt.title("Total Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sales_by_category.png", dpi=300)
plt.close()

# 3. Sales by region
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)

plt.figure(figsize=(9, 5))
region_sales.plot(kind="bar")
plt.title("Total Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sales_by_region.png", dpi=300)
plt.close()

# 4. Profit by product category
category_profit = df.groupby("Category")["Profit"].sum().sort_values(ascending=False)

plt.figure(figsize=(9, 5))
category_profit.plot(kind="bar")
plt.title("Total Profit by Product Category")
plt.xlabel("Category")
plt.ylabel("Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "profit_by_category.png", dpi=300)
plt.close()

# 5. Sales distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["Sales"], bins=50, kde=True)
plt.title("Distribution of Sales")
plt.xlabel("Sales ($)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sales_distribution.png", dpi=300)
plt.close()

# 6. Sales vs Profit
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="Sales", y="Profit", hue="Category", alpha=0.6)
plt.title("Sales vs Profit")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sales_vs_profit.png", dpi=300)
plt.close()

# 7. Sales and profit by customer segment
segment_summary = df.groupby("Segment").agg(
    Total_Sales=("Sales", "sum"),
    Total_Profit=("Profit", "sum"),
    Orders=("Sales", "count")
).sort_values("Total_Sales", ascending=False)

print("\n2. SALES BY CATEGORY")
print(category_sales.round(2))

print("\n3. SALES BY REGION")
print(region_sales.round(2))

print("\n4. PROFIT BY CATEGORY")
print(category_profit.round(2))

print("\n5. CUSTOMER SEGMENT SUMMARY")
print(segment_summary.round(2))

# 8. Top 10 sub-categories by sales
print("\n6. TOP 10 SUB-CATEGORIES BY SALES")
print(
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .round(2)
)

# 9. Bottom 10 sub-categories by profit
print("\n7. LOWEST 10 SUB-CATEGORIES BY PROFIT")
print(
    df.groupby("Sub-Category")["Profit"]
    .sum()
    .sort_values()
    .head(10)
    .round(2)
)

print("\nCharts saved in:", OUTPUT_DIR)
print("EDA COMPLETED SUCCESSFULLY!")
