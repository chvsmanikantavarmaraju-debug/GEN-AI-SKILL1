"""Week 12: Apply and verify release v0.2 default generation settings."""
import json
from pathlib import Path

from evalkit import generate, label, load_golden, load_model

BASE_DIR = Path(__file__).resolve().parent

# Load v0.2 default config (fallback to greedy if file not found)
try:
    with (BASE_DIR / "v02_config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)
    V02_DEFAULT = config["default_generation"]
except FileNotFoundError:
    V02_DEFAULT = {"greedy": True}

print(f"Running Release v0.2 verification with settings: {V02_DEFAULT}")

tok, model = load_model()
questions = load_golden()

results = []
for q in questions:
    ans = generate(tok, model, q["question"], V02_DEFAULT, seed=0)
    lbl = label(q, ans)
    words = len(ans.split())
    results.append({"id": q["id"], "label": lbl, "words": words})
    print(f"{q['id']:<8} | {lbl:<18} | words={words:>3} | {ans[:80]}")

passed = sum(1 for r in results if r["label"] == "correct")
pass_rate = passed / len(results) * 100 if results else 0
print(f"\nRelease v0.2 check: {passed}/{len(results)} passed ({pass_rate:.0f}%)")