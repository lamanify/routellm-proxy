"""Replay real Hermes conversations through several RouteLLM decision models and compare their routing.

    ./fetch_replay_data.sh                                   # real messages + production decisions, from VPS-4
    OPENROUTER_API_KEY=... python replay_classifiers.py      # default models: jev-1.14, d1.3-ultra, gemini-decision-2
    python replay_classifiers.py --limit 100 --models typesafe/jev-1.14 liquid/d1.3-ultra
    python replay_classifiers.py --labels replay_data/review.csv   # score the models on the cases you labelled

It drives main.route_request itself (prefilter, continuation inheritance, routine floor, notices), once per
model, with every user message of a session replayed in order as one conversation. Only the decision model
changes between passes; the Llama fallback is switched off so a failing model shows up as a failure instead
of being hidden. Messages the rules or inheritance decide never reach a model and are counted separately.

There is no ground truth in the logs, so the report gives: tier mix, failures and latency per model, how often
the models disagree, which way they move relative to the first (baseline) model, and agreement with what
production decided (a fidelity check on the replay). The messages where models disagree are written to
replay_data/review.csv with a blank `label` column; fill it with routine/chat/think (or a/b list "chat/think"
for several acceptable tiers) and re-run with --labels to get accuracy per model.
replay_data/ contains real conversations: it is git-ignored, keep it local.
"""
import argparse, asyncio, csv, json, os, sys, time, collections, bisect

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="replay_data/sessions.jsonl")
ap.add_argument("--prod", default="replay_data/prod_decisions.jsonl")
ap.add_argument("--models", nargs="+", default=["typesafe/jev-1.14", "liquid/d1.3-ultra", "google/gemini-decision-2"],
                help="the first one is the baseline the others are compared against")
ap.add_argument("--concurrency", type=int, default=6, help="sessions replayed in parallel")
ap.add_argument("--limit", type=int, default=0, help="replay only the first N sessions that have messages worth routing")
ap.add_argument("--profiles", nargs="*", help="only these Hermes profiles")
ap.add_argument("--out", default="replay_data/results.jsonl")
ap.add_argument("--review", default="replay_data/review.csv")
ap.add_argument("--labels", help="a review.csv with the `label` column filled in: score each model on it and exit")
args = ap.parse_args()

# ---------------------------------------------------------------------------
def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))] if values else float("nan")

def parse_label(raw: str) -> set[str]:
    return {t.strip().lower() for t in raw.replace(",", "/").split("/") if t.strip()}

def report_labels(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("label") or "").strip()]
    if not rows:
        sys.exit(f"{path}: no row has a label yet")
    models = [c[len("tier:"):] for c in rows[0] if c.startswith("tier:")]
    print(f"{len(rows)} labelled disagreements from {path}")
    for m in models:
        ok = sum(r[f"tier:{m}"].strip().lower() in parse_label(r["label"]) for r in rows)
        print(f"  {m:34} {ok:4}/{len(rows)} correct ({ok / len(rows):.0%}) on the cases where the models disagreed")
    print("(cases every model routes the same are not in the review file, so this ranks the models, "
          "it is not their overall accuracy)")

if args.labels:
    report_labels(args.labels)
    sys.exit(0)

key = os.environ.get("OPENROUTER_API_KEY", "")
if not key:
    sys.exit("set OPENROUTER_API_KEY (the proxy only uses a decision model when it has a key)")
os.environ.setdefault("CLASSIFIER_BACKEND", "jev")
os.environ["NEXUS_API_KEY"] = ""  # replay never calls Nexus
import httpx
import main  # noqa: E402  (reads the environment at import)

main.USE_JEV = True
main.CLASSIFIER_BUDGET = 30.0     # never fall back because of the wait budget: measure the model itself
main.CLASSIFIER_TIMEOUT = 10.0
main.CLASSIFIER_HEDGE = 0.0       # no duplicate hedge calls
async def no_llm(instruction, context):
    return None, "llm_disabled"
main.llm_call = no_llm            # a failing decision model must show up as a failure

# ---------------------------------------------------------------------------
sessions = []
with open(args.data, encoding="utf-8") as f:
    for line in f:
        s = json.loads(line)
        if args.profiles and s["profile"] not in args.profiles:
            continue
        s["users"] = [u for u in s["users"] if u["text"].strip()]
        if s["users"]:
            sessions.append(s)
sessions.sort(key=lambda s: s["users"][0]["ts"])
if args.limit:
    sessions = sessions[:args.limit]
n_msgs = sum(len(s["users"]) for s in sessions)
print(f"{len(sessions)} sessions, {n_msgs} user messages, models: {', '.join(args.models)}")

def conversation(s: dict, upto: int) -> list:
    """The request body Hermes would send when it is on user message `upto` (assistant turns are placeholders)."""
    msgs = [{"role": "system", "content": f"replay session {s['session_id']}"}]
    for i in range(upto + 1):
        msgs.append({"role": "user", "content": s["users"][i]["text"]})
        if i < upto:
            msgs.append({"role": "assistant", "content": "ok"})
    return msgs

async def replay_session(s: dict, model: str, sem: asyncio.Semaphore, out: dict):
    async with sem:
        for i, u in enumerate(s["users"]):
            t0 = time.time()
            try:
                d = await main.route_request(conversation(s, i))
            except Exception as e:  # keep going: one bad message must not end the replay
                d = {"tier": None, "src": f"error_{type(e).__name__}", "reason": str(e)[:80], "classify_ms": 0.0}
            out[(s["session_id"], i)] = {"tier": d["tier"], "src": d["src"], "reason": d["reason"],
                                        "ms": d["classify_ms"], "wall_ms": round((time.time() - t0) * 1000, 1)}

async def run_model(model: str) -> dict:
    main.JEV_MODEL = model
    for state in (main.route_cache, main.conv_state, main.inflight):
        state.clear()
    sem, out = asyncio.Semaphore(args.concurrency), {}
    t0 = time.time()
    await asyncio.gather(*(replay_session(s, model, sem, out) for s in sessions))
    print(f"  {model}: {len(out)} decisions in {time.time() - t0:.0f}s", flush=True)
    return out

async def run_all() -> dict:
    main.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=50), timeout=15.0)
    try:
        return {m: await run_model(m) for m in args.models}
    finally:
        await main.http.aclose()

results = asyncio.run(run_all())

# ---------------------------------------------------------------------------
# Production decisions, matched by time and the first 60 chars of the instruction.
prod_by_prompt: dict[str, list] = collections.defaultdict(list)
if os.path.exists(args.prod):
    import datetime
    with open(args.prod, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ts = datetime.datetime.fromisoformat(r["ts"].replace("Z", "+00:00")).timestamp()
            prod_by_prompt[r["prompt"]].append((ts, r))
    for v in prod_by_prompt.values():
        v.sort(key=lambda x: x[0])

def prod_tier(u: dict):
    instruction, _ = main.split_message(u["text"])
    prompt = (instruction or u["text"].strip())[:60]
    events = prod_by_prompt.get(prompt) or []
    i = bisect.bisect_left(events, u["ts"] - 30, key=lambda e: e[0])
    if i < len(events) and events[i][0] <= u["ts"] + 300:
        return events[i][1]
    return None

rows = []
for s in sessions:
    for i, u in enumerate(s["users"]):
        instruction, context = main.split_message(u["text"])
        p = prod_tier(u)
        rows.append({"session": s["session_id"], "idx": i, "profile": s["profile"], "ts": u["ts"],
                     "chars": len(u["text"]), "instruction": instruction, "context": context,
                     "prod": (p["tier"] if p else None), "prod_src": (p["route_src"] if p else None),
                     **{f"r:{m}": results[m][(s["session_id"], i)] for m in args.models}})
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

# ---------------------------------------------------------------------------
base = args.models[0]
rank = collections.defaultdict(lambda: 1, {t: i for i, t in enumerate(main.TIERS)})  # unknown names (cron combo) count as chat
def tier(r, m): return r[f"r:{m}"]["tier"]
def src(r, m): return r[f"r:{m}"]["src"]

print(f"\n===== REPLAY REPORT: {len(rows)} real messages from {len(sessions)} sessions =====")
by_src = collections.Counter(src(r, base) for r in rows)
print("decided without a model (rules/inheritance/notices):",
      sum(v for k, v in by_src.items() if k not in ("llm", "fallback")) or 0, "| by the decision model:", by_src.get("llm", 0),
      "| failed:", sum(1 for r in rows if src(r, base) == "fallback"))
print("by profile:", dict(collections.Counter(r["profile"] for r in rows).most_common(8)))

print("\n--- per model ---")
print(f"{'model':34} {'model calls':>11} {'failed':>7} {'p50 ms':>7} {'p90 ms':>7} {'p99 ms':>7}   tier mix over model-decided messages (routine/chat/think)")
for m in args.models:
    decided = [r for r in rows if src(r, m) == "llm"]
    failed = [r for r in rows if src(r, m) == "fallback" or str(src(r, m)).startswith("error")]
    ms = [r[f"r:{m}"]["ms"] for r in decided]
    mix = collections.Counter(tier(r, m) for r in decided)
    tot = sum(mix.values()) or 1
    print(f"{m:34} {len(decided):11} {len(failed):7} {pct(ms, .5):7.0f} {pct(ms, .9):7.0f} {pct(ms, .99):7.0f}   "
          + " / ".join(f"{mix[t] / tot:.0%}" for t in main.TIERS))
fails = collections.Counter(r[f"r:{m}"]["reason"] for m in args.models for r in rows if src(r, m) == "fallback")
if fails:
    print("failure reasons:", dict(fails.most_common(6)))

touched = [r for r in rows if any(src(r, m) == "llm" for m in args.models)]
print(f"\n--- agreement on the {len(touched)} messages some model had to decide ---")
for a in args.models:
    line = f"{a:34}"
    for b in args.models:
        if a == b:
            line += f" {'-':>10}"
        else:
            same = sum(tier(r, a) == tier(r, b) for r in touched)
            line += f" {same / max(len(touched), 1):10.1%}"
    print(line)
print(" " * 34 + "".join(f" {m.split('/')[-1][:10]:>10}" for m in args.models))

print(f"\n--- direction vs baseline {base} (messages where they differ) ---")
for m in args.models[1:]:
    up = sum(rank[tier(r, m)] > rank[tier(r, base)] for r in touched if tier(r, m) and tier(r, base))
    down = sum(rank[tier(r, m)] < rank[tier(r, base)] for r in touched if tier(r, m) and tier(r, base))
    big = sum(abs(rank[tier(r, m)] - rank[tier(r, base)]) == 2 for r in touched if tier(r, m) and tier(r, base))
    print(f"{m:34} higher tier on {up}, lower tier on {down}  ({big} jump routine<->think)")

matched = [r for r in rows if r["prod"] and r["prod_src"] in ("llm", "cache")]
if matched:
    print(f"\n--- agreement with what production decided (n={len(matched)} classified messages matched in the RouteLLM log) ---")
    for m in args.models:
        same = sum(tier(r, m) == r["prod"] for r in matched)
        print(f"{m:34} {same / len(matched):.1%}" + ("   <- the production model, a low value here means the replay is not faithful" if m == "typesafe/jev-1.14" else ""))
else:
    print("\n(no production decisions matched: run fetch_replay_data.sh, or the log does not cover these messages)")

# ---------------------------------------------------------------------------
disagree = [r for r in touched if len({tier(r, m) for m in args.models}) > 1]
with open(args.review, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["session", "idx", "profile", "message", "parent_context", *[f"tier:{m}" for m in args.models], "prod", "label"])
    for r in disagree:
        w.writerow([r["session"], r["idx"], r["profile"], r["instruction"][:600].replace("\n", " "),
                    r["context"][:300].replace("\n", " "), *[tier(r, m) for m in args.models], r["prod"] or "", ""])
print(f"\n{len(disagree)} messages where the models disagree -> {args.review}")
print("label them (routine/chat/think, or e.g. chat/think when both are fine), then: python replay_classifiers.py --labels", args.review)
print(f"all per-message results -> {args.out}")
