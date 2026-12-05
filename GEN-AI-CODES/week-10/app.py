"""Compare BERT, DistilGPT-2, and Flan-T5 through a FastAPI web app.

Install dependencies with ``python -m pip install -r requirements.txt`` and
start the server with ``uvicorn app:app --reload`` from this folder. The first
start downloads the pretrained models.
"""

import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Experiment 10 - Transformer Model Comparison")

# Load models once when the server starts.
print("Loading models. The first run may download several GB of model files...")
bert = pipeline("fill-mask", model="bert-base-uncased")
gpt2 = pipeline("text-generation", model="distilgpt2")
flan_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
print("Models ready.")


GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a",
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a",
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called",
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called",
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a",
    },
]


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    elapsed_ms = round((time.perf_counter() - start) * 1000)
    return result, elapsed_ms


def run_bert(cloze):
    predictions = bert(cloze, top_k=3)
    return [
        {"token": prediction["token_str"].strip(), "p": round(prediction["score"], 3)}
        for prediction in predictions
    ]


def run_gpt2(stem, max_new_tokens=25):
    generated = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id,
    )[0]["generated_text"]
    return generated[len(stem):].strip()


def run_flan(prompt, max_new_tokens=40):
    encoded = flan_tokenizer(prompt, return_tensors="pt")
    output = flan_model.generate(**encoded, max_new_tokens=max_new_tokens)
    return flan_tokenizer.decode(output[0], skip_special_tokens=True)


class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: Optional[str] = None


@app.get("/")
def home():
    return FileResponse(INDEX_FILE)


@app.post("/compare")
def compare(body: CompareIn):
    """Compare BERT masked-token predictions with GPT-2 and Flan-T5 outputs."""
    context = (body.context or "").strip()
    text = body.text.strip()
    bert_input = f"{context} {body.bert_text}".strip()

    if text.endswith("?"):
        gpt2_input = f"{context} Question: {text}\nAnswer:".strip()
        flan_input = f"Context: {context}\nQuestion: {text}" if context else text
    else:
        gpt2_input = f"{context} {text}".strip()
        flan_input = f"Context: {context}\n{text}" if context else text

    result = {
        "inputs": {
            "bert": bert_input,
            "gpt2": gpt2_input,
            "flan": flan_input,
        }
    }
    if "[MASK]" in bert_input:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_input)
    else:
        result["bert"] = [{"token": "Add [MASK] to the BERT sentence", "p": 0}]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_input)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_input)
    return result


@app.get("/golden")
def golden():
    """Score five sample data-structures questions by first-word match."""
    rows = []
    scores = {"bert": 0, "gpt2": 0, "flan": 0}

    for item in GOLDEN:
        bert_answer = run_bert(item["cloze"])[0]["token"]
        gpt2_continuation = run_gpt2(item["stem"], 12)
        gpt2_answer = (
            gpt2_continuation.split()[0].strip(".,") if gpt2_continuation else ""
        )
        flan_words = run_flan(
            f"Answer the question in one word: {item['question']}", 10
        ).split()
        flan_answer = flan_words[0].strip(".,") if flan_words else ""

        hits = {
            name: answer.lower().startswith(item["expected"])
            for name, answer in (
                ("bert", bert_answer),
                ("gpt2", gpt2_answer),
                ("flan", flan_answer),
            )
        }
        for name, matched in hits.items():
            scores[name] += matched
        rows.append(
            {
                "question": item["question"],
                "expected": item["expected"],
                "bert": bert_answer,
                "gpt2": gpt2_answer,
                "flan": flan_answer,
                "hits": hits,
            }
        )

    return {"rows": rows, "score": scores, "total": len(GOLDEN)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
