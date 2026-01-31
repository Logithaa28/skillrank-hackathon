import pandas as pd
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

# Load cleaned products
df = pd.read_csv(os.path.join(DATA_DIR, "products_cleaned.csv"))

# Create text for search
df["text"] = (
    df["name"].fillna("") + " " +
    df["brand"].fillna("") + " " +
    df["categories"].fillna("")
)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

# Generate embeddings
embeddings = vectorizer.fit_transform(df["text"])

# Save embeddings and vectorizer
import joblib
joblib.dump(vectorizer, os.path.join(DATA_DIR, "tfidf_vectorizer.joblib"))
joblib.dump(embeddings, os.path.join(DATA_DIR, "tfidf_embeddings.joblib"))

print("TF-IDF embeddings created")
print("Shape:", embeddings.shape)
