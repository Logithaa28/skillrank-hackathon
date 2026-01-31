import pandas as pd
import os
import random

# Get the folder where this Python file lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build path to data folder
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

print("Data folder path:", DATA_DIR)
print("Files in data folder:", os.listdir(DATA_DIR))

# Load CSV (replace filename if needed)
csv_path = os.path.join(DATA_DIR, "1429_1.csv")
df = pd.read_csv(csv_path)

print("Rows:", len(df))
print("Columns:", df.columns)

# Keep only needed columns
products = df[['name', 'brand', 'categories', 'reviews.rating']]

# Group ONLY by product name
product_table = products.groupby(
    'name',
    as_index=False
).agg({
    'brand': 'first',
    'categories': 'first',
    'reviews.rating': 'mean'
})

# Rename rating column
product_table = product_table.rename(columns={
    'reviews.rating': 'avg_rating'
})

print("Number of unique products:", len(product_table))
print(product_table.head(5))


# Add a simulated price column
def assign_price(category):
    if isinstance(category, str) and "Tablet" in category:
        return random.randint(5000, 20000)
    elif isinstance(category, str) and "Kindle" in category:
        return random.randint(4000, 15000)
    elif isinstance(category, str) and "Bluetooth" in category:
        return random.randint(2000, 10000)
    else:
        return random.randint(3000, 25000)

product_table["price"] = product_table["categories"].apply(assign_price)


# Save cleaned product table
output_path = os.path.join(DATA_DIR, "products_cleaned.csv")
product_table.to_csv(output_path, index=False)

print("Saved cleaned products to:", output_path)
