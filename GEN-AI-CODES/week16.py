"""Week 16: Measure Hit Rate@k and MRR to choose chunk size and k."""
import chromadb
import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

MONGO_URI = "mongodb://localhost:27017"
CHUNK_SIZES = [20, 40, 80]
K_VALUES = [1, 3, 5]

QUERIES = [
    ("Who created Python?", "python", "Guido van Rossum"),
    ("When was Python first released?", "python", "1991"),
    ("How does MongoDB scale horizontally?", "mongodb", "sharding"),
    ("What gives MongoDB high availability?", "mongodb", "automatic failover"),
    ("Which index does Chroma use for search?", "chroma", "HNSW index"),
    ("What does the parameter M control in HNSW?", "hnsw", "links per node"),
    ("What is the effect of a larger ef search?", "hnsw", "improves recall"),
    ("How does RAG reduce hallucination?", "rag", "reduces hallucination"),
    ("How does byte pair encoding work?", "token", "frequent symbol pairs"),
    ("When was the transformer introduced?", "attention", "2017"),
    ("What does self attention do?", "attention", "every other token"),
    ("What is mean reciprocal rank?", "metrics", "inverse rank"),
]


def build_collection(client, name, ids, vectors, metadatas):
    if name in client.list_collections():
        client.delete_collection(name)
    collection = client.create_collection(
        name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    collection.add(
        ids=ids,
        embeddings=vectors.tolist(),
        metadatas=metadatas,
    )
    return collection


def evaluate(db, client, model):
    query_vectors = model.encode(
        [question for question, _, _ in QUERIES],
        normalize_embeddings=True,
    )
    results = []
    print(f"\n{'size':>5} {'k':>3} {'HitRate@k':>10} {'MRR@k':>7}")

    for size in CHUNK_SIZES:
        rows = list(db.chunks.find({"chunk_size": size}))
        if not rows:
            raise RuntimeError(
                f"No chunks found for size {size}. Run week14.py first."
            )
        texts = {row["_id"]: row for row in rows}
        vectors = np.asarray(
            model.encode([row["text"] for row in rows], normalize_embeddings=True)
        )
        collection = build_collection(
            client,
            f"chunks_{size}",
            [row["_id"] for row in rows],
            vectors,
            [{"doc_id": row["doc_id"]} for row in rows],
        )

        found = collection.query(
            query_embeddings=np.asarray(query_vectors).tolist(),
            n_results=min(max(K_VALUES), len(rows)),
        )["ids"]
        ranks = []
        for (_, doc_id, phrase), ids in zip(QUERIES, found):
            rank = next(
                (
                    position
                    for position, chunk_id in enumerate(ids, 1)
                    if texts[chunk_id]["doc_id"] == doc_id
                    and phrase.lower() in texts[chunk_id]["text"].lower()
                ),
                None,
            )
            ranks.append(rank)

        for k in K_VALUES:
            hit_rate = sum(
                rank is not None and rank <= k for rank in ranks
            ) / len(ranks)
            mrr = sum(
                1 / rank for rank in ranks if rank is not None and rank <= k
            ) / len(ranks)
            results.append((hit_rate, mrr, size, k))
            print(f"{size:>5} {k:>3} {hit_rate:>10.3f} {mrr:>7.3f}")

    hit_rate, mrr, size, k = max(
        results,
        key=lambda result: (result[0], result[1], -result[2] * result[3]),
    )
    print(
        f"\nBest: chunk size = {size}, k = {k} "
        f"(Hit Rate = {hit_rate:.3f}, MRR = {mrr:.3f})"
    )


def main():
    with MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000) as mongo:
        mongo.admin.command("ping")
        client = chromadb.PersistentClient(path="chroma_store")
        print("=== 16. Retrieval evaluation ===")
        evaluate(
            mongo["rag_lab"],
            client,
            SentenceTransformer("all-MiniLM-L6-v2"),
        )


if __name__ == "__main__":
    main()
