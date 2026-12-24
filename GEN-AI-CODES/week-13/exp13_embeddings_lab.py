"""Experiment 13: Compare sentence-transformers vs TF-IDF vs BM25 on DSA course material."""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# 1. Course-material corpus (DSA notes)
DOCS = [
    {"id": "d1", "text": "Binary search divides a sorted array in half at each step, achieving O(log n) time complexity and O(1) iterative space."},
    {"id": "d2", "text": "Hash tables store key-value pairs using a hash function for average O(1) lookup, insertion, and deletion. Collisions are handled with chaining or open addressing."},
    {"id": "d3", "text": "Merge sort is a divide-and-conquer sorting algorithm with guaranteed O(n log n) worst-case time complexity, stable ordering, and O(n) auxiliary space."},
    {"id": "d4", "text": "Quick sort partitions elements around a pivot. It runs in O(n log n) average time, is in-place, but degrades to O(n^2) with poor pivot choices."},
    {"id": "d5", "text": "Breadth-First Search (BFS) uses a queue to traverse a graph level by level and finds the shortest path in unweighted graphs in O(V + E) time."},
    {"id": "d6", "text": "Depth-First Search (DFS) uses a stack or recursion to explore as far as possible along each branch before backtracking; useful for cycle detection and topological sort."},
    {"id": "d7", "text": "Dijkstra's algorithm finds shortest paths from a source vertex in a graph with non-negative edge weights using a priority queue (min-heap)."},
    {"id": "d8", "text": "Dynamic programming solves problems with overlapping subproblems and optimal substructure via memoization (top-down) or tabulation (bottom-up)."},
    {"id": "d9", "text": "A stack follows LIFO (Last In, First Out) ordering, supporting push, pop, and peek in O(1). A queue follows FIFO (First In, First Out)."},
    {"id": "d10", "text": "An AVL tree is a self-balancing binary search tree that maintains a height balance factor of -1, 0, or 1 using single and double rotations."},
]

# 2. Evaluation queries (mix of exact-keyword and paraphrased queries)
QUERIES = [
    {"q": "How does binary search achieve logarithmic time?", "gold": "d1"},
    {"q": "finding elements fast with sorted half-splitting", "gold": "d1"},
    {"q": "hash table collision handling chaining open addressing", "gold": "d2"},
    {"q": "constant time key value lookup data structure", "gold": "d2"},
    {"q": "guaranteed n log n stable sort algorithm", "gold": "d3"},
    {"q": "worst case quadratic pivot partitioning sort", "gold": "d4"},
    {"q": "shortest path unweighted graph level order queue", "gold": "d5"},
    {"q": "detecting loops and ordering tasks in a graph", "gold": "d6"},
    {"q": "minimum distance weighted edges without negatives", "gold": "d7"},
    {"q": "memoization vs tabulation overlapping subproblems", "gold": "d8"},
    {"q": "last in first out data structure push pop", "gold": "d9"},
    {"q": "keeping a BST balanced with rotations", "gold": "d10"},
]

doc_texts = [d["text"] for d in DOCS]
doc_ids = [d["id"] for d in DOCS]
query_texts = [q["q"] for q in QUERIES]


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def evaluate(method_name: str, score_matrix: np.ndarray):
    hit1, hit3, rr_sum = 0, 0, 0.0
    for i, q in enumerate(QUERIES):
        ranked_idx = np.argsort(score_matrix[i])[::-1]
        ranked_ids = [doc_ids[idx] for idx in ranked_idx]
        rank = ranked_ids.index(q["gold"]) + 1
        if rank == 1:
            hit1 += 1
        if rank <= 3:
            hit3 += 1
        rr_sum += 1.0 / rank
    n = len(QUERIES)
    return {
        "method": method_name,
        "Hit@1_%": round(hit1 / n * 100, 1),
        "Hit@3_%": round(hit3 / n * 100, 1),
        "MRR": round(rr_sum / n, 3),
    }


# Method 1: TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
d_tfidf = tfidf.fit_transform(doc_texts)
q_tfidf = tfidf.transform(query_texts)
tfidf_scores = cosine_similarity(q_tfidf, d_tfidf)

# Method 2: BM25
bm25 = BM25Okapi([tokenize(t) for t in doc_texts])
bm25_scores = np.array([bm25.get_scores(tokenize(q)) for q in query_texts])

# Method 3: sentence-transformers (dense embeddings)
model = SentenceTransformer("all-MiniLM-L6-v2")
d_emb = model.encode(doc_texts, normalize_embeddings=True)
q_emb = model.encode(query_texts, normalize_embeddings=True)
st_scores = q_emb @ d_emb.T

# Compare results
results = [
    evaluate("TF-IDF", tfidf_scores),
    evaluate("BM25", bm25_scores),
    evaluate("Sentence-Transformers (MiniLM)", st_scores),
]
df = pd.DataFrame(results)
print("\n=== Retrieval Comparison on DSA Course Material ===")
print(df.to_string(index=False))
df.to_csv("retrieval_summary.csv", index=False)

# Show per-query top-1 winners for inspection
print("\n=== Per-Query Top-1 Check ===")
for i, q in enumerate(QUERIES):
    t1 = doc_ids[int(np.argmax(tfidf_scores[i]))]
    b1 = doc_ids[int(np.argmax(bm25_scores[i]))]
    s1 = doc_ids[int(np.argmax(st_scores[i]))]
    print(f"gold={q['gold']} | TF-IDF={t1} | BM25={b1} | ST={s1} | {q['q']}")

# Plot Hit@1, Hit@3, and MRR*100
plot_df = df.set_index("method")[["Hit@1_%", "Hit@3_%"]].copy()
plot_df["MRR_x100"] = df.set_index("method")["MRR"] * 100
ax = plot_df.plot(kind="bar", figsize=(9, 4), rot=10, ylim=(0, 105),
                  title="DSA Course-Material Retrieval: TF-IDF vs BM25 vs Sentence-Transformers")
ax.set_ylabel("Score (%)")
ax.figure.tight_layout()
ax.figure.savefig("retrieval_comparison.png", dpi=200)
print("\nSaved retrieval_summary.csv and retrieval_comparison.png")
