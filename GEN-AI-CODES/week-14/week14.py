"""Week 14: Load, clean, enrich, chunk, and store documents in MongoDB."""
import re
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient

MONGO_URI = "mongodb://localhost:27017"
DATA_DIR = Path("docs")
CHUNK_SIZES = [20, 40, 80]
OVERLAP_RATIO = 0.25

SAMPLES = {
    "python": "Python is a high level programming language created by Guido van Rossum. "
              "It was first released in 1991. Python uses indentation to define code blocks. "
              "It supports object oriented, procedural and functional programming styles.",
    "mongodb": "MongoDB is a document oriented NoSQL database. It stores records as BSON documents "
               "inside collections. MongoDB scales horizontally using sharding. "
               "Replica sets provide high availability through automatic failover.",
    "chroma": "Chroma is an open source vector database for AI applications. It stores embeddings "
              "together with documents and metadata. Chroma uses an HNSW index for approximate "
              "nearest neighbour search.",
    "hnsw": "HNSW stands for Hierarchical Navigable Small World. It is a graph based index with "
            "several layers. The parameter M controls the number of links per node. A larger "
            "ef search value improves recall but increases query latency.",
    "rag": "Retrieval augmented generation combines a retriever with a large language model. "
           "Relevant chunks are fetched and added to the prompt. This reduces hallucination and "
           "lets the model answer from private data.",
    "token": "Tokenization splits text into smaller units called tokens. Byte pair encoding merges "
             "the most frequent symbol pairs. Subword tokens help models handle rare words.",
    "attention": "The transformer architecture was introduced in 2017. Self attention lets every "
                 "token look at every other token. Multi head attention learns different kinds of "
                 "relationships in parallel.",
    "metrics": "Hit rate is the fraction of queries with at least one relevant result in the top k. "
               "Mean reciprocal rank averages the inverse rank of the first relevant result.",
}


def load_documents():
    """Load .txt files from docs/, creating sample files if none exist."""
    DATA_DIR.mkdir(exist_ok=True)
    if not list(DATA_DIR.glob("*.txt")):
        for name, text in SAMPLES.items():
            (DATA_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return [
        {
            "doc_id": path.stem,
            "source": str(path),
            "text": path.read_text(encoding="utf-8"),
        }
        for path in sorted(DATA_DIR.glob("*.txt"))
    ]


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk(text, size, overlap):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def ingest(db):
    db.documents.drop()
    db.chunks.drop()

    for document in load_documents():
        document["text"] = clean(document["text"])
        document["metadata"] = {
            "source": document["source"],
            "word_count": len(document["text"].split()),
            "ingested_at": datetime.now(timezone.utc),
        }
        db.documents.insert_one(document)

    for size in CHUNK_SIZES:
        overlap = int(size * OVERLAP_RATIO)
        for document in db.documents.find():
            pieces = chunk(document["text"], size, overlap)
            for index, piece in enumerate(pieces):
                db.chunks.insert_one({
                    "_id": f"{document['doc_id']}_{size}_{index}",
                    "doc_id": document["doc_id"],
                    "chunk_size": size,
                    "overlap": overlap,
                    "chunk_no": index,
                    "source": document["source"],
                    "text": piece,
                })
        count = db.chunks.count_documents({"chunk_size": size})
        print(f"chunk size {size:3d}: {count} chunks")


def main():
    with MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000) as mongo:
        mongo.admin.command("ping")
        print("=== 14. Ingestion ===")
        ingest(mongo["rag_lab"])


if __name__ == "__main__":
    main()
