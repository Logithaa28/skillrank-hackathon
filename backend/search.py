import pandas as pd
import os
import joblib
import re
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Helper: extract budget
# ----------------------------
def extract_budget(query):
    match = re.search(r'under\s?(\d+)', query)
    if match:
        return int(match.group(1))
    return None

# ----------------------------
# Helper: generate explanation
# ----------------------------
def generate_explanation(query, product, budget):
    reasons = []

    # Budget reasoning
    if budget is not None and product["price"] <= budget:
        reasons.append(f"within your budget of ₹{budget}")

    # Category / intent match
    if isinstance(product["categories"], str):
        query_words = query.lower().split()
        for word in query_words:
            if word in product["categories"].lower():
                reasons.append(f"suitable for {word}")
                break

    # Rating reasoning
    if product["avg_rating"] >= 4.0:
        reasons.append(f"highly rated ({product['avg_rating']}/5)")

    if not reasons:
        return "Matches your search preferences."

    return "Matches because it is " + ", ".join(reasons) + "."

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(os.path.join(DATA_DIR, "products_cleaned.csv"))
vectorizer = joblib.load(os.path.join(DATA_DIR, "tfidf_vectorizer.joblib"))
embeddings = joblib.load(os.path.join(DATA_DIR, "tfidf_embeddings.joblib"))

# ----------------------------
# Search function
# ----------------------------
def search(query, top_k=5):
    budget = extract_budget(query)

    # Convert query to vector
    query_vec = vectorizer.transform([query])

    # Compute similarity
    similarities = cosine_similarity(query_vec, embeddings)[0]

    # Sort indices by similarity (high → low)
    sorted_indices = similarities.argsort()[::-1]

    results = []

    for idx in sorted_indices:
        price = df.iloc[idx]["price"]

        # Apply budget filter if present
        if budget is not None and price > budget:
            continue

        product = {
            "name": df.iloc[idx]["name"],
            "brand": df.iloc[idx]["brand"],
            "categories": df.iloc[idx]["categories"],
            "price": price,
            "avg_rating": round(df.iloc[idx]["avg_rating"], 2),
            "score": round(similarities[idx], 3)
        }

        product["explanation"] = generate_explanation(
            query=query,
            product=product,
            budget=budget
        )

        results.append(product)

        if len(results) == top_k:
            break

    return results

# ----------------------------
# Test search
# ----------------------------
if __name__ == "__main__":
    query = "tablet for reading under 10000"
    results = search(query)

    print("Query:", query)
    print("-" * 60)

    if not results:
        print("No results found")
    else:
        for i, r in enumerate(results, 1):
            print(f"{i}.")
            for k, v in r.items():
                print(f"   {k}: {v}")
            print()
