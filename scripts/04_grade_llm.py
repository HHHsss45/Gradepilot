"""Grade answers with an LLM through OpenRouter (standard library only).

Usage (from the project folder):
  python3 scripts/04_grade_llm.py --dry-run                       # build prompts only, no API call
  python3 scripts/04_grade_llm.py --model <openrouter model id> --tag <run name>
Options: --input CSV  --tag NAME  --limit N  --workers N  --examples CSV (few-shot)
Needs OPENROUTER_API_KEY in the file .env (project folder). Results go to data/llm_runs/<tag>/:
  raw.jsonl   - one line per API call (request id, full response, latency); re-running skips answers already done
  graded.csv  - parsed: ai_score, confidence, rationale, parse_ok, cost, tokens
  run_config.json - model, temperature, prompt hashes, input file hash. Re-running the same --tag with
                    different settings stops (no API call, nothing overwritten); same settings resume.
"""
import argparse, concurrent.futures as cf, csv, hashlib, json, os, re, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://openrouter.ai/api/v1/chat/completions"
TEMPERATURE = 0

SYSTEM = ("You are an experienced teacher grading short-answer exam responses. "
          "Apply the scoring rubric strictly and consistently, as a trained human rater would.")
USER_TEMPLATE = """## Question
{question}

## Scoring rubric / reference answer
{reference}

## Score range
Integer from {score_min} to {score_max}.

## Student response
<<<
{answer}
>>>

Grade the student response using the rubric. Reply with a JSON object only, no other text:
{{"score": <integer {score_min}-{score_max}>, "rationale": "<1-2 sentences citing the rubric>", "confidence": <integer 0-100: the probability, in percent, that an expert human rater would give exactly the same score>}}"""

def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

EXAMPLES = {}   # question_id -> [(score, answer)], filled from --examples

def load_examples(path):
    ex = {}
    for e in csv.DictReader(open(path, encoding="utf-8-sig")):
        ex.setdefault(e["question_id"], []).append((e["score"], e["answer"], (e.get("note") or "").strip()))
    return ex

def examples_block(qid):
    items = EXAMPLES.get(qid)
    if not items: return ""
    fmt = lambda x: str(int(float(x))) if float(x).is_integer() else str(x)
    parts = [f"Example {i} (score {fmt(sc)}):\n<<<\n{ans}\n>>>" + (f"\nRater's note: {note}" if note else "")
             for i, (sc, ans, note) in enumerate(items, 1)]
    return "## Scored example responses (graded by trained human raters for this question)\n" + "\n\n".join(parts) + "\n\n"

def build_messages(r):
    fmt = lambda x: str(int(float(x))) if float(x).is_integer() else str(x)
    user = USER_TEMPLATE.format(question=r["question"], reference=r["reference"], answer=r["answer"],
                                score_min=fmt(r["score_min"]), score_max=fmt(r["score_max"]))
    block = examples_block(r["question_id"])
    if block: user = user.replace("## Student response\n", block + "## Student response\n", 1)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

def call(model, messages, key, retries=4):
    body = json.dumps({"model": model, "messages": messages, "temperature": TEMPERATURE,
                       "response_format": {"type": "json_object"}, "usage": {"include": True}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                          "X-Title": "GradePilot pilot"})
    for attempt in range(retries):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read()), time.time() - t0
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt * 3); continue
            return {"error": {"code": e.code, "message": msg}}, time.time() - t0
        except Exception as e:  # network error
            if attempt < retries - 1: time.sleep(2 ** attempt * 3); continue
            return {"error": {"code": "network", "message": repr(e)}}, time.time() - t0

def parse(resp, lo, hi):
    """Return (score, confidence, rationale, ok, note)."""
    if "error" in resp: return None, None, None, False, f"api_error {resp['error'].get('code')}"
    try: text = resp["choices"][0]["message"]["content"] or ""
    except Exception: return None, None, None, False, "no_content"
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None, None, None, False, "no_json"
    try: d = json.loads(m.group(0))
    except Exception: return None, None, None, False, "bad_json"
    try:
        s, c = float(d.get("score")), float(d.get("confidence"))
    except Exception: return None, None, d.get("rationale"), False, "missing_field"
    ok = s.is_integer() and lo <= s <= hi and 0 <= c <= 100
    return s, c, d.get("rationale"), ok, "" if ok else "out_of_range"

def run_config(model, input_path, examples_path=None):
    """Settings that define a run. A run folder may only be resumed with identical settings."""
    sha = lambda b: hashlib.sha256(b).hexdigest()[:16]
    return {"model": model, "temperature": TEMPERATURE,
            "system_prompt_sha": sha(SYSTEM.encode()), "user_template_sha": sha(USER_TEMPLATE.encode()),
            "input_file": os.path.relpath(input_path, ROOT), "input_sha": sha(open(input_path, "rb").read()),
            "examples_file": os.path.relpath(examples_path, ROOT) if examples_path else None,
            "examples_sha": sha(open(examples_path, "rb").read()) if examples_path else None}

def check_or_write_config(out, cfg):
    f = out / "run_config.json"
    if f.exists():
        old = {k: v for k, v in json.loads(f.read_text()).items() if k in cfg}
        diff = {k: (old.get(k), cfg[k]) for k in cfg if old.get(k) != cfg[k]}
        if diff:
            sys.exit(f"STOP: {out.name} was made with different settings {diff}.\n"
                     f"Use a new run name: --tag <new name>. Existing results were not touched.")
        print("same settings as existing run -> resuming")
    else:
        f.write_text(json.dumps({**cfg, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, ensure_ascii=False))

def main():
    global TEMPERATURE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False, default=None)
    ap.add_argument("--input", default=str(ROOT / "data" / "pilot" / "pilot_sample.csv"))
    ap.add_argument("--tag", default=None, help="run folder name (default: pilot_<model>)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--examples", default=None, help="few-shot examples CSV (question_id, score, answer[, note = rater's explanation])")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0; >0 only for the self-consistency runs)")
    a = ap.parse_args()
    if a.temperature: TEMPERATURE = a.temperature
    if not a.dry_run and not a.model: sys.exit("--model is required (no default model; choose explicitly).")
    a.model = a.model or "dry-run"
    if a.examples: EXAMPLES.update(load_examples(a.examples))

    rows = list(csv.DictReader(open(a.input, encoding="utf-8-sig")))[: a.limit]
    tag = a.tag or "pilot_" + re.sub(r"[^A-Za-z0-9.-]+", "-", a.model)
    out = ROOT / "data" / "llm_runs" / tag; out.mkdir(parents=True, exist_ok=True)

    if a.dry_run:
        chars = [sum(len(m["content"]) for m in build_messages(r)) for r in rows]
        (out / "prompt_example.txt").write_text("\n\n".join(f"[{m['role']}]\n{m['content']}" for m in build_messages(rows[0])))
        by_q = {}
        for r, c in zip(rows, chars): by_q.setdefault(r["question_id"], []).append(c)
        print(f"{len(rows)} prompts. approx input tokens (chars/4): total {sum(chars)//4:,}")
        for q, cs in by_q.items(): print(f"  {q}: {len(cs)} prompts, ~{sum(cs)//len(cs)//4:,} tokens each")
        print("example prompt written to", out / "prompt_example.txt"); return

    load_env(); key = os.environ.get("OPENROUTER_API_KEY")
    if not key: sys.exit("OPENROUTER_API_KEY not found. Put it in .env in the project folder.")
    check_or_write_config(out, run_config(a.model, a.input, a.examples))
    raw_path = out / "raw.jsonl"
    done = set()
    if raw_path.exists():
        for line in open(raw_path):
            j = json.loads(line)
            if "error" not in j["response"]: done.add(j["answer_id"])
    todo = [r for r in rows if r["answer_id"] not in done]
    print(f"model {a.model} | {len(rows)} rows, {len(done)} already done, {len(todo)} to grade -> {out}")

    with open(raw_path, "a") as fout, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, a.model, build_messages(r), key): r for r in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            r = futs[f]; resp, sec = f.result()
            fout.write(json.dumps({"answer_id": r["answer_id"], "model": a.model, "latency_s": round(sec, 2), "response": resp}) + "\n"); fout.flush()
            if i % 10 == 0 or i == len(todo): print(f"  {i}/{len(todo)}")

    # parse the latest successful response per answer
    latest = {}
    for line in open(raw_path):
        j = json.loads(line); latest[j["answer_id"]] = j
    fields = ["answer_id", "question_id", "gold", "rater_2", "score_max", "ai_score", "confidence", "rationale",
              "parse_ok", "note", "cost_usd", "prompt_tokens", "completion_tokens", "latency_s", "model"]
    with open(out / "graded.csv", "w", newline="", encoding="utf-8-sig") as fo:
        w = csv.DictWriter(fo, fieldnames=fields); w.writeheader()
        for r in rows:
            j = latest.get(r["answer_id"])
            if not j: continue
            s, c, why, ok, note = parse(j["response"], float(r["score_min"]), float(r["score_max"]))
            u = j["response"].get("usage", {}) if isinstance(j["response"], dict) else {}
            w.writerow(dict(answer_id=r["answer_id"], question_id=r["question_id"], gold=r["gold"], rater_2=r["rater_2"],
                            score_max=r["score_max"], ai_score=s, confidence=c, rationale=why, parse_ok=ok, note=note,
                            cost_usd=u.get("cost"), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                            latency_s=j["latency_s"], model=j["model"]))
    print("parsed ->", out / "graded.csv")

if __name__ == "__main__":
    main()
