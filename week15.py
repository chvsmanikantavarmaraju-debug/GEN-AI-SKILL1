"""Week 15: Benchmark Chroma HNSW recall against exact search latency."""
import time

import chromadb
import numpy as np


def build_collection(client, name, ids, vectors, hnsw):
    if name in client.list_collections():
        client.delete_collection(name)
    collection = client.create_collection(
        name,
        configuration={"hnsw": {"space": "cosine", **hnsw}},
        embedding_function=None,
    )
    for start in range(0, len(ids), 5000):
        collection.add(
            ids=ids[start:start + 5000],
            embeddings=vectors[start:start + 5000].tolist(),
        )
    return collection


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def hnsw_benchmark(client, n=20000, dim=128, n_queries=100, k=10):
    rng = np.random.default_rng(42)
    data = unit(rng.standard_normal((n, dim)).astype(np.float32))
    queries = unit(rng.standard_normal((n_queries, dim)).astype(np.float32))
    ids = [str(index) for index in range(n)]

    start = time.perf_counter()
    exact = [set(np.argsort(-(data @ query))[:k]) for query in queries]
    exact_ms = (time.perf_counter() - start) * 1000 / n_queries
    print(f"Exact search: {exact_ms:.2f} ms/query")
    print(f"{'ef_search':>9} {'recall@10':>10} {'ms/query':>9}")

    for ef_search in [10, 50, 100, 200, 400]:
        collection = build_collection(
            client,
            f"bench_{ef_search}",
            ids,
            data,
            {
                "ef_search": ef_search,
                "ef_construction": 100,
                "max_neighbors": 16,
            },
        )
        collection.query(
            query_embeddings=queries[:1].tolist(),
            n_results=k,
        )

        hits = 0
        elapsed = 0.0
        for query, truth in zip(queries, exact):
            start = time.perf_counter()
            result = collection.query(
                query_embeddings=[query.tolist()],
                n_results=k,
                include=[],
            )
            elapsed += time.perf_counter() - start
            hits += len(truth & {int(index) for index in result["ids"][0]})

        recall = hits / (k * n_queries)
        latency = elapsed * 1000 / n_queries
        print(f"{ef_search:>9} {recall:>10.3f} {latency:>9.2f}")
        client.delete_collection(collection.name)


def main():
    client = chromadb.PersistentClient(path="chroma_store")
    print("=== 15. HNSW recall vs latency ===")
    hnsw_benchmark(client)


if __name__ == "__main__":
    main()
