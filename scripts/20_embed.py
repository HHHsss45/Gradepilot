"""Analysis 2b: embedding similarity (answer vs reference) via OpenRouter embeddings API (team approved, est. < $0.01).
Model: sentence-transformers/all-mpnet-base-v2. Texts: evaluation answers + one reference per question.
Usage: python3 scripts/20_embed.py --test   (embeds 5 texts, prints cost) | python3 scripts/20_embed.py (all; resumable)
Outputs: data/analysis/emb_v1/vectors.jsonl (id, vector), usage.jsonl (cost per batch); data/analysis/signals_v2.csv"""
import argparse, json, os, sys, time, urllib.request, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "data/analysis/emb_v1"; D.mkdir(parents=True, exist_ok=True)
MODEL, URL = "sentence-transformers/all-mpnet-base-v2", "https://openrouter.ai/api/v1/embeddings"
key = [l.split("=", 1)[1].strip().strip('"\'') for l in open(ROOT / ".env") if l.startswith("OPENROUTER_API_KEY=")][0]
ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); a = ap.parse_args()
S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig")
texts = [("ans:" + r.answer_id, str(r.answer) if pd.notna(r.answer) else "") for r in S.itertuples()]
texts += [("ref:" + q, str(g.reference.iloc[0])) for q, g in S.groupby("question_id")]
done = set()
if (D / "vectors.jsonl").exists(): done = {json.loads(l)["id"] for l in open(D / "vectors.jsonl")}
todo = [t for t in texts if t[0] not in done][: 5 if a.test else None]
print(f"{len(texts)} texts, {len(done)} done, {len(todo)} to embed")
def call(batch):
    body = json.dumps({"model": MODEL, "input": [t or " " for _, t in batch]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for i in range(4):
        try: return json.loads(urllib.request.urlopen(req, timeout=120).read())
        except Exception as e:
            if i == 3: raise
            time.sleep(3 * 2 ** i)
with open(D / "vectors.jsonl", "a") as fv, open(D / "usage.jsonl", "a") as fu:
    for i in range(0, len(todo), 64):
        b = todo[i:i + 64]; r = call(b)
        for (tid, _), d in zip(b, sorted(r["data"], key=lambda x: x["index"])): fv.write(json.dumps({"id": tid, "v": d["embedding"]}) + "\n")
        fu.write(json.dumps({"n": len(b), "usage": r.get("usage"), "model": r.get("model")}) + "\n"); fv.flush(); fu.flush()
U = [json.loads(l) for l in open(D / "usage.jsonl")]
print("batches", len(U), "| tokens", sum((u["usage"] or {}).get("prompt_tokens", 0) or 0 for u in U), "| cost $", sum((u["usage"] or {}).get("cost", 0) or 0 for u in U))
if a.test: sys.exit()
V = {json.loads(l)["id"]: np.array(json.loads(l)["v"]) for l in open(D / "vectors.jsonl")}
assert all(t[0] in V for t in texts), "missing vectors"
sig = pd.read_csv(ROOT / "data/analysis/signals_v1.csv", encoding="utf-8-sig")
cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
sig["emb_sim"] = [cos(V["ans:" + r.answer_id], V["ref:" + r.question_id]) for r in sig.itertuples()]
sig["emb_pct"] = sig.groupby("question_id").emb_sim.rank(pct=True)
out = ROOT / "data/analysis/signals_v2.csv"
if out.exists(): sys.exit(f"STOP: {out} exists")
sig.to_csv(out, index=False, encoding="utf-8-sig"); print("->", out)
