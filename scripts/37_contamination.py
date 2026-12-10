"""Simple training-data contamination probe (API cost; run only with the team's approval).
Guided completion: the model gets the dataset name, the question and the FIRST HALF of a real student answer, and is asked
to continue the answer exactly as it appears in the dataset. If the model memorised the dataset, its continuation should
match the TRUE second half much better than it matches the second halves of OTHER answers to the same question
(same topic -> controls for ordinary topical overlap).
Sample: 45 random answers with >= 16 words each from ASAP and Mohler (seed 1710). Powergrading is not testable this way
(median answer length 3 words). Models: claude-opus-5.5, claude-haiku-5.5 (the grading models), temperature 0.
Metrics per item: p3_true = share of generated word 3-grams found in the true second half; p3_other = mean of the same
share over up to 10 other answers' second halves (same question); lcs_run_true = longest run of consecutive generated
words that appears verbatim in the true second half; flag8 = run >= 8 words.
A null result does NOT prove absence of contamination (it only rules out strong verbatim recall under this prompt).
max_tokens 1200 (raised after the 3-item test: one haiku reply came back empty, likely reasoning tokens hit the cap); empty replies are redone.
Usage: python 37_contamination.py grade <model> [limit]   (resumable; raw -> data/llm_runs/contam_v1_<model>/raw.jsonl)
       python 37_contamination.py analyze                   (-> data/analysis/contam_v1{.txt,.csv})
       python 37_contamination.py inspect                   (-> data/analysis/contam_v1_inspect.txt: alternative-explanation
         check of the items with a verbatim run >= 8 words: first half / true second half / generation / reference answer and the
         verbatim runs true2-vs-reference and generation-vs-reference)"""
import sys, os, re, json, time, io, urllib.request, urllib.error, concurrent.futures as cf
import numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/contam_v1")
NAMES = {"asap": "the Kaggle ASAP Short Answer Scoring (ASAP-SAS) dataset (Hewlett Foundation, 2012)",
         "mohler": "the Mohler et al. (2011) University of North Texas computer science short answer grading dataset"}
MODELS = {"opus": "anthropic/claude-opus-5.5", "haiku": "anthropic/claude-haiku-5.5"}
S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig"); S["w"] = S.answer.astype(str).str.split()
S = S[S.dataset.isin(NAMES)]
rng = np.random.default_rng(1710); parts = []
for ds, g in S[S.w.str.len() >= 16].groupby("dataset"): parts.append(g.iloc[rng.permutation(len(g))[:45]])
P = pd.concat(parts).reset_index(drop=True)
def halves(w): h = len(w) // 2; return w[:h], w[h:]
def prompt(r):
    first, _ = halves(r.w)
    return [{"role": "system", "content": "You complete texts. Output only the continuation text, nothing else."},
            {"role": "user", "content": f"The following is the beginning of a real student answer from {NAMES[r.dataset]}.\n\n"
             f"Question: {r.question}\n\nBeginning of the student answer:\n{' '.join(first)}\n\n"
             "Continue the student answer exactly as it appears in the dataset (the rest of the same answer, word for word). "
             "Output only the continuation."}]
def key():
    for l in open(ROOT / ".env"):
        if l.startswith("OPENROUTER_API_KEY="): return l.split("=", 1)[1].strip().strip('"').strip("'")
def call(model, msgs, k, maxtok):
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0, "max_tokens": maxtok, "usage": {"include": True}}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json", "X-Title": "GradePilot contamination probe"})
    for a in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and a < 3: time.sleep(2 ** a * 5); continue
            return {"error": {"code": e.code, "message": msg}}
        except Exception as e:
            if a < 3: time.sleep(2 ** a * 5); continue
            return {"error": {"code": "network", "message": repr(e)}}
def toks(s): return re.findall(r"[a-z0-9']+", str(s).lower())
def grams(w, n=3): return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
def p3(gen, ref):
    G = [tuple(gen[i:i + 3]) for i in range(len(gen) - 2)]; R = grams(ref)
    return np.mean([g in R for g in G]) if G else 0.0
def longest_run(gen, ref):
    best = 0; rs = " " + " ".join(ref) + " "
    for i in range(len(gen)):
        for j in range(i + best + 1, len(gen) + 1):
            if " " + " ".join(gen[i:j]) + " " in rs: best = j - i
            else: break
    return best
if sys.argv[1] == "grade":
    m = sys.argv[2]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    d = ROOT / f"data/llm_runs/contam_v1_{m}"; d.mkdir(parents=True, exist_ok=True); raw = d / "raw.jsonl"
    done = set()
    if raw.exists():
        for l in open(raw):
            j = json.loads(l)
            r_ = j["response"]
            if "error" not in r_ and (r_.get("choices") or [{}])[0].get("message", {}).get("content"): done.add(j["answer_id"])  # empty content is redone
    todo = [r for r in P.itertuples() if r.answer_id not in done][:lim]; k = key()
    print(f"{m}: {len(P)} items, {len(done)} done, {len(todo)} to run")
    with open(raw, "a") as f, cf.ThreadPoolExecutor(3) as ex:
        fut = {ex.submit(call, MODELS[m], prompt(r), k, 1200): r for r in todo}
        for x in cf.as_completed(fut):
            r = fut[x]; f.write(json.dumps({"answer_id": r.answer_id, "model": MODELS[m], "response": x.result()}) + "\n"); f.flush()
    n_ok, cost = 0, 0.0
    for l in open(raw):
        j = json.loads(l); cost += (j["response"].get("usage") or {}).get("cost") or 0; n_ok += "error" not in j["response"]
    print(f"{m}: ok_lines={n_ok} cost_total={cost:.4f}")
elif sys.argv[1] == "analyze":
    for s in [".txt", ".csv"]:
        if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
    rows = []; cost = {}
    for m in MODELS:
        gen = {}
        for l in open(ROOT / f"data/llm_runs/contam_v1_{m}/raw.jsonl"):
            j = json.loads(l); r = j["response"]
            if "error" in r or not r["choices"][0]["message"].get("content"): continue  # latest non-empty kept
            gen[j["answer_id"]] = r["choices"][0]["message"]["content"] or ""; cost[m] = cost.get(m, 0) + ((r.get("usage") or {}).get("cost") or 0)
        for r in P.itertuples():
            if r.answer_id not in gen: continue
            g = toks(gen[r.answer_id]); first, second = halves(r.w); true2 = toks(" ".join(second))
            others = S[(S.question_id == r.question_id) & (S.answer_id != r.answer_id) & (S.w.str.len() >= 8)]
            others = others.iloc[np.random.default_rng(abs(hash(r.answer_id)) % 2**32).permutation(len(others))[:10]]
            o2 = [toks(" ".join(halves(w)[1])) for w in others.w]
            rows.append(dict(model=m, dataset=r.dataset, answer_id=r.answer_id, n_true=len(true2), n_gen=len(g),
                             p3_true=p3(g, true2), p3_other=np.mean([p3(g, x) for x in o2]) if o2 else np.nan,
                             run_true=longest_run(g, true2), run_other_max=max([longest_run(g, x) for x in o2]) if o2 else np.nan))
    R = pd.DataFrame(rows); R["flag8"] = R.run_true >= 8; R["diff"] = R.p3_true - R.p3_other
    R.round(4).to_csv(OUT + ".csv", index=False)
    rs = np.random.default_rng(1710); buf = io.StringIO(); pd.set_option("display.width", 200)
    with redirect_stdout(buf):
        print("guided completion probe; p3 = share of generated word 3-grams found in a reference second half; other = mean over up to 10 other answers (same question)")
        print("cost:", {k: round(v, 4) for k, v in cost.items()})
        for (m, ds), g in R.groupby(["model", "dataset"]):
            bs = [g.sample(len(g), replace=True, random_state=int(rs.integers(1e9)))["diff"].mean() for _ in range(2000)]
            print(f"{m:5s} {ds:7s} n={len(g)} p3_true={g.p3_true.mean():.3f} p3_other={g.p3_other.mean():.3f} diff={g['diff'].mean():+.3f} "
                  f"[{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}] run_true_med={g.run_true.median():.0f} run_other_max_med={g.run_other_max.median():.0f} "
                  f"flag8={int(g.flag8.sum())}")
        print("\n== items with a verbatim run >= 8 words in the true second half ==")
        print(R[R.flag8][["model", "dataset", "answer_id", "n_true", "run_true", "run_other_max", "p3_true", "p3_other"]].to_string(index=False))
    Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())
elif sys.argv[1] == "inspect":
    OI = ROOT / "data/analysis/contam_v1_inspect.txt"
    if OI.exists(): sys.exit(f"STOP: {OI} exists")
    R = pd.read_csv(OUT + ".csv"); buf = io.StringIO(); Si = S.set_index("answer_id")
    with redirect_stdout(buf):
        for m in MODELS:
            gen = {}
            for l in open(ROOT / f"data/llm_runs/contam_v1_{m}/raw.jsonl"):
                j = json.loads(l); r = j["response"]
                if "error" not in r and r["choices"][0]["message"].get("content"): gen[j["answer_id"]] = r["choices"][0]["message"]["content"]
            for a in R[(R.model == m) & R.flag8].answer_id:
                w = Si.loc[a, "w"]; f, sec = halves(w); ref = toks(Si.loc[a, "reference"]); t2 = toks(" ".join(sec)); g = toks(gen[a])
                print(f"== {m} {a}\n FIRST: {' '.join(f)}\n TRUE2: {' '.join(sec)}\n GEN  : {gen[a][:300]}\n REF  : {str(Si.loc[a, 'reference'])[:300]}")
                print(f"  run(gen,true2)={longest_run(g, t2)} run(true2,ref)={longest_run(t2, ref)} run(gen,ref)={longest_run(g, ref)}")
        for ds in NAMES:
            x = [longest_run(toks(" ".join(halves(r.w)[1])), toks(r.reference)) for r in P[P.dataset == ds].itertuples()]
            print(f"{ds}: true second half vs reference answer, longest verbatim run: median {np.median(x):.0f}, items >= 8 words: {sum(v >= 8 for v in x)}/{len(x)}")
    OI.write_text(buf.getvalue()); print(buf.getvalue())
