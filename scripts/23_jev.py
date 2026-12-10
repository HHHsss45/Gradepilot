"""Jev (TypeSafe, via OpenRouter Decisions API) as a gate signal. Model pinned: typesafe/jev-1.14.
One request per answer with three questions (billed on input tokens only; output free):
  score_dist : score question over the item's score levels -> probability per level, weighted score, confidence
  haiku_ok   : noul "is the haiku grader's score correct under the rubric?" -> probability
  gpt_ok     : noul "is the gpt grader's score correct under the rubric?"   -> probability
State: question, rubric/reference, the same few-shot examples as the graders (examples_main_B_v1), the student response,
and the two grader scores. Rows from data/main/sample_v1.csv.
Usage: python3 scripts/23_jev.py --ids a,b,c   (test)   |   python3 scripts/23_jev.py   (all, resumable)
Outputs: data/llm_runs/main_jev14_v1/raw.jsonl, parsed.csv"""
import argparse, csv, json, os, sys, time, urllib.request, urllib.error, concurrent.futures as cf
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/llm_runs/main_jev14_v1"; OUT.mkdir(parents=True, exist_ok=True)
MODEL, URL = "typesafe/jev-1.14", "https://openrouter.ai/api/alpha/decisions"
key = [l.split("=", 1)[1].strip().strip('"\'') for l in open(ROOT / ".env") if l.startswith("OPENROUTER_API_KEY=")][0]
ap = argparse.ArgumentParser(); ap.add_argument("--ids", default=None); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig")
for k, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna"}.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv"); S = S.merge(g[["answer_id", "ai_score"]].rename(columns={"ai_score": f"ai_{k}"}), on="answer_id", how="left")
EX = pd.read_csv(ROOT / "data/fewshot/examples_main_B_v1.csv", encoding="utf-8-sig")
fmt = lambda x: str(int(float(x))) if pd.notna(x) and float(x).is_integer() else str(x)
def request(r):
    ex = EX[EX.question_id == r.question_id]
    state = {"question": str(r.question), "scoring_rubric_or_reference_answer": str(r.reference),
             "score_range": f"integer from 0 to {fmt(r.score_max)}",
             "scored_examples": [{"score": fmt(e.score), "response": str(e.answer)} for e in ex.itertuples()],
             "student_response": str(r.answer) if pd.notna(r.answer) else "", "grader_A_score": fmt(r.ai_haiku), "grader_B_score": fmt(r.ai_gpt)}
    levels = [f"The student response deserves {k} point(s) under the scoring rubric (scale 0 to {fmt(r.score_max)})." for k in range(int(r.score_max) + 1)]
    q = {"score_dist": {"type": "score", "instructions": "Apply the scoring rubric, as trained human raters did in the scored examples, to the student response.", "criteria": levels},
         "haiku_ok": {"type": "noul", "instructions": "Judge grader A's score of the student response.", "criteria": {"true": "Grader A's score is exactly the score a trained human rater would give under the rubric.", "false": "A trained human rater would give a different score."}},
         "gpt_ok": {"type": "noul", "instructions": "Judge grader B's score of the student response.", "criteria": {"true": "Grader B's score is exactly the score a trained human rater would give under the rubric.", "false": "A trained human rater would give a different score."}}}
    return {"model": MODEL, "state": state, "questions": q}
def call(body):
    data = json.dumps(body).encode(); req = urllib.request.Request(URL, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for i in range(4):
        try: return json.loads(urllib.request.urlopen(req, timeout=120).read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:400]
            if e.code in (429, 500, 502, 503, 504) and i < 3: time.sleep(3 * 2 ** i); continue
            return {"error": {"code": e.code, "message": msg}}
        except Exception as e:
            if i < 3: time.sleep(3 * 2 ** i); continue
            return {"error": {"code": "network", "message": repr(e)}}
raw = OUT / "raw.jsonl"; done = set()
if raw.exists(): done = {json.loads(l)["answer_id"] for l in open(raw) if "error" not in json.loads(l)["response"]}
rows = S[S.answer_id.isin(a.ids.split(","))] if a.ids else S
todo = [r for r in rows.itertuples() if r.answer_id not in done]
print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to call")
with open(raw, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
    futs = {ex.submit(call, request(r)): r for r in todo}
    for fu in cf.as_completed(futs):
        r = futs[fu]; f.write(json.dumps({"answer_id": r.answer_id, "model": MODEL, "response": fu.result()}) + "\n"); f.flush()
L = {}
for l in open(raw): j = json.loads(l); L[j["answer_id"]] = j
out = []
for aid, j in L.items():
    r = j["response"]
    if "error" in r: out.append(dict(answer_id=aid, ok=False, note=str(r["error"])[:200])); continue
    A = r.get("answers", {}); sd = A.get("score_dist", {}); u = r.get("usage", {})
    probs = sd.get("probabilities", {}) or {}
    out.append(dict(answer_id=aid, ok=True, jev_choice=max(probs, key=probs.get) if probs else None, jev_score=sd.get("score"), jev_conf=sd.get("confidence"),
                    jev_probs=json.dumps(probs), jev_haiku_ok=(A.get("haiku_ok") or {}).get("noul"), jev_gpt_ok=(A.get("gpt_ok") or {}).get("noul"),
                    in_tokens=u.get("input_tokens"), cost=u.get("cost")))
P = pd.DataFrame(out); P.to_csv(OUT / "parsed.csv", index=False)
print("parsed ok", int(P.ok.sum()), "/", len(P), "| tokens", P.in_tokens.sum() if "in_tokens" in P else 0, "| cost $", P.cost.sum() if "cost" in P else 0)
