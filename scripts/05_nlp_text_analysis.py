"""NLP: preprocessing, TF-IDF, K-means themes, link to rainfall analysis
Group B35097_B40339 | DSC8203 Data Science Lifecycle | random seed 42
Run from the repository root:  python scripts/<this file>
(Extracted from the executed notebook, which is the authoritative, explained version.)
"""
import matplotlib
matplotlib.use("Agg")
def display(x):
    print(x)

# ---- shared setup (notebook cell 2) ----
import os
import re
import time
import requests
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

# Reproducibility
SEED = 42
np.random.seed(SEED)

# Project directory
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Group members' access numbers
ACCESS_NO_1 = "B35097"
ACCESS_NO_2 = "B40339"

RAW_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_raw.csv"
TEXT_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_text.csv"
CLEAN_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_clean.csv"

# ---- notebook cell 109 ----
import pandas as pd
import numpy as np
import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

# ---- notebook cell 110 ----
# Load dataset
df_text = pd.read_csv("data/B35097_B40339_text.csv")

print(df_text.head())
print(df_text.info())
print(df_text.isnull().sum())

# ---- notebook cell 111 ----
# Identify the column containing textual information
print(df_text.columns.tolist())

# ---- notebook cell 112 ----
# Set the text column to the actual column name in your dataset
TEXT_COLUMN = "text" 

df_text = df_text.dropna(subset=[TEXT_COLUMN]).copy()

df_text[TEXT_COLUMN] = df_text[TEXT_COLUMN].astype(str)

print("Number of documents:", len(df_text))

# ---- notebook cell 114 ----
stop_words = set(stopwords.words("english"))

# Preserve negation words because they can reverse meaning.
negations = {
    "no", "not", "nor", "never", "neither",
    "n't", "cannot", "without"
}

stop_words = stop_words - negations

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Retain alphabetic words and spaces
    text = re.sub(r"[^a-z\s']", " ", text)

    # Tokenisation
    tokens = word_tokenize(text)

    # Remove stop words and very short tokens,
    # preserving negations
    tokens = [
        word for word in tokens
        if word not in stop_words
        and (len(word) > 1 or word in negations)
    ]

    # Lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


df_text["clean_text"] = df_text[TEXT_COLUMN].apply(preprocess_text)

print(df_text[[TEXT_COLUMN, "clean_text"]].head())

# ---- notebook cell 115 ----
# Text representation using TF-IDF
# TF-IDF transforms the cleaned text into numerical vectors.

tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_tfidf = tfidf.fit_transform(df_text["clean_text"])

print("TF-IDF matrix shape:", X_tfidf.shape)
print("Vocabulary size:", len(tfidf.get_feature_names_out()))

# ---- notebook cell 116 ----
# Inspect the most important terms (bigrams/unigrams)
feature_names = tfidf.get_feature_names_out()

mean_scores = np.asarray(X_tfidf.mean(axis=0)).ravel()

top_terms = pd.DataFrame({
    "Term": feature_names,
    "TF_IDF_Score": mean_scores
}).sort_values(
    by="TF_IDF_Score",
    ascending=False
)

print(top_terms.head(20))

# ---- notebook cell 117 ----
# Visualise the most frequent TF-IDF terms
top_20 = top_terms.head(20).sort_values("TF_IDF_Score")

plt.figure(figsize=(10, 7))

plt.barh(
    top_20["Term"],
    top_20["TF_IDF_Score"]
)

plt.title("Top 20 Terms by Mean TF-IDF Score")
plt.xlabel("Mean TF-IDF Score")
plt.ylabel("Terms")
plt.tight_layout()
plt.show()

# ---- notebook cell 118 ----
# Generate a word cloud
text_corpus = " ".join(df_text["clean_text"])

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=100
).generate(text_corpus)

plt.figure(figsize=(14, 7))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Weather-Related Text")
plt.show()

# ---- notebook cell 120 ----
# Determine the appropriate number of clusters
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

inertias = []
silhouette_scores = []

k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_tfidf)

    inertias.append(kmeans.inertia_)

    score = silhouette_score(
        X_tfidf,
        labels,
        sample_size=min(3000, X_tfidf.shape[0]),
        random_state=42
    )

    silhouette_scores.append(score)

# ---- notebook cell 121 ----
# Visualise the Elbow Method
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares")
plt.title("Elbow Method for Selecting K")
plt.xticks(list(k_values))
plt.grid(True)
plt.show()

# ---- notebook cell 122 ----
# Visualise Silhouette Scores
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis for Selecting K")
plt.xticks(list(k_values))
plt.grid(True)
plt.show()

# ---- notebook cell 123 ----
# Compare the results
k_results = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertias,
    "Silhouette_Score": silhouette_scores
})

print(k_results.sort_values(
    "Silhouette_Score",
    ascending=False
))

# ---- notebook cell 125 ----
# Train the final K-means model
BEST_K = 10  # Replace with the K justified by your results

kmeans_model = KMeans(
    n_clusters=BEST_K,
    random_state=42,
    n_init=20
)

df_text["cluster"] = kmeans_model.fit_predict(X_tfidf)

print(df_text[["clean_text", "cluster"]].head(10))

# ---- notebook cell 126 ----
# Extract the most important terms associated with each cluster
terms = tfidf.get_feature_names_out()

order_centroids = kmeans_model.cluster_centers_.argsort()[:, ::-1]

for i in range(BEST_K):

    print(f"\nCLUSTER {i}")

    top_words = [
        terms[ind]
        for ind in order_centroids[i, :15]
    ]

    print(", ".join(top_words))

# ---- notebook cell 127 ----
# Visualise cluster distribution
cluster_counts = df_text["cluster"].value_counts().sort_index()

plt.figure(figsize=(9, 5))

sns.barplot(
    x=cluster_counts.index,
    y=cluster_counts.values
)

plt.title("Distribution of Documents Across NLP Clusters")
plt.xlabel("Cluster")
plt.ylabel("Number of Documents")
plt.show()

# ---- notebook cell 128 ----
# Visualise clusters using dimensionality reduction
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(
    n_components=2,
    random_state=42
)

X_2d = svd.fit_transform(X_tfidf)

plot_df = pd.DataFrame({
    "Component_1": X_2d[:, 0],
    "Component_2": X_2d[:, 1],
    "Cluster": df_text["cluster"]
})

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=plot_df,
    x="Component_1",
    y="Component_2",
    hue="Cluster",
    palette="tab10",
    alpha=0.7
)

plt.title("K-means Clusters Visualised Using Truncated SVD")
plt.xlabel("SVD Component 1")
plt.ylabel("SVD Component 2")
plt.legend(title="Cluster")
plt.show()

# ---- notebook cell 130 ----
# Evaluate the clustering
final_silhouette = silhouette_score(
    X_tfidf,
    df_text["cluster"],
    sample_size=min(3000, X_tfidf.shape[0]),
    random_state=42
)

print("Selected K:", BEST_K)
print("Final Silhouette Score:", round(final_silhouette, 4))

# ---- notebook cell 132 ----
# Create a summary of the NLP clusters
cluster_summary = (
    df_text.groupby("cluster")
    .agg(
        Document_Count=(TEXT_COLUMN, "count"),
        Representative_Text=("clean_text", "first")
    )
    .reset_index()
)

print(cluster_summary)

# ---- notebook cell 133 ----
# create a mapping between cluster numbers and their actual themes

# from  actual cluster terms and representative documents.

cluster_labels = {
    0: "Heavy rainfall and flooding",
    1: "Dry spells and drought",
    2: "Seasonal rainfall patterns",
    3: "Agricultural weather advisories"
}

df_text["theme"] = df_text["cluster"].map(cluster_labels)

print(df_text[["clean_text", "cluster", "theme"]].head())

# ---- notebook cell 134 ----
# Summarise the prevalence of the themes

theme_summary = (
    df_text["theme"]
    .value_counts()
    .reset_index()
)

theme_summary.columns = ["Theme", "Document_Count"]

theme_summary["Percentage"] = (
    theme_summary["Document_Count"]
    / theme_summary["Document_Count"].sum()
) * 100

print(theme_summary)

# ---- notebook cell 135 ----
# Visualise the themes
plt.figure(figsize=(10, 6))

sns.barplot(
    data=theme_summary,
    x="Document_Count",
    y="Theme"
)

plt.title("Distribution of Identified Weather and Agricultural Themes")
plt.xlabel("Number of Documents")
plt.ylabel("Identified Theme")
plt.tight_layout()
plt.show()
