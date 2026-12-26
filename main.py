import os, re, json, time, asyncio, hashlib, zlib, httpx
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, Response, JSONResponse

UPSTREAM = os.environ.get("UPSTREAM_BASE_URL", "https://nexus.assistant.lamanify.com/v1").rstrip("/")
NEXUS_KEY = os.environ.get("NEXUS_API_KEY", "")
ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "CLD/cf/@cf/meta/llama-3.1-8b-instruct-fp8-fast")
# Primary classifier: Jev 1.16 (TypeSafe System One LTSafe model) via OpenRouter's GA Decisions API.
# Uses a single ordered Score question across routine < chat < think (TypeSafe's recommended primitive for
# ordered effort rubrics, avoiding duplicated Choice criteria) plus a parallel Noul question for bare
# continuations. Jev retries once after a short backoff on 429/529, then falls back to ROUTER_MODEL LLM on
# errors or answers below JEV_MIN_CONFIDENCE (0 = never). Without OPENROUTER_API_KEY the LLM runs alone.
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
JEV_MODEL = os.environ.get("JEV_MODEL", "typesafe/jev-1.16")
JEV_URL = os.environ.get("JEV_URL", "https://openrouter.ai/api/v1/decisions")
JEV_MIN_CONFIDENCE = float(os.environ.get("JEV_MIN_CONFIDENCE", "0"))
# Probability gate for routing down to routine (TypeSafe probability-routing pattern: require higher certainty
# for the risky downward route; a borderline routine/chat split stays on chat). Set to 0 to disable.
JEV_ROUTINE_MIN_PROB = float(os.environ.get("JEV_ROUTINE_MIN_PROB", "0.6"))
# Brief backoff before one retry on 429 Too Many Requests / 529 Overloaded (TypeSafe API error guidance).
JEV_RETRY_DELAY = float(os.environ.get("JEV_RETRY_DELAY", "0.25"))
# A message Jev rates at least this likely to be a bare continuation ("ya", "option 2", a value the agent asked
# for) keeps the conversation's last tier, like the prefilter's continuation words.
JEV_CONTINUATION = float(os.environ.get("JEV_CONTINUATION", "0.7"))
# Inside a conversation already on chat or think, a classified message goes no lower than chat. Live traffic
# showed Jev reading follow-ups on unfinished work ("have you done the rest?", "X is still the same", "check
# again") as status lookups; each such miss ran a whole agent turn (45-90 calls) on the routine model, while
# the floor's cost is one chat call for a real lookup. Social messages still go to routine via the prefilter.
ROUTINE_FLOOR = os.environ.get("ROUTINE_FLOOR", "1") != "0"
USE_JEV = bool(OPENROUTER_KEY) and os.environ.get("CLASSIFIER_BACKEND", "jev") == "jev"

# Upstream sometimes accepts a streaming request and then sends nothing for minutes.
# Give each attempt FIRST_TOKEN_TIMEOUT seconds to produce its first chunk, then retry.
FIRST_TOKEN_TIMEOUT = float(os.environ.get("FIRST_TOKEN_TIMEOUT", "60"))
STALL_RETRIES = int(os.environ.get("STALL_RETRIES", "2"))
STREAM_READ_TIMEOUT = float(os.environ.get("STREAM_READ_TIMEOUT", "180"))
# If an attempt has no first chunk after HEDGE_AFTER seconds, start the next one alongside it
# and keep whichever answers first (0 disables hedging).
HEDGE_AFTER = float(os.environ.get("HEDGE_AFTER", "15"))
# Very large requests (long agent sessions) can legitimately think for over a minute before the
# first chunk; give them FIRST_TOKEN_TIMEOUT_LARGE instead of killing healthy-but-slow attempts.
FIRST_TOKEN_TIMEOUT_LARGE = float(os.environ.get("FIRST_TOKEN_TIMEOUT_LARGE", "120"))
LARGE_REQUEST_CHARS = int(os.environ.get("LARGE_REQUEST_CHARS", "150000"))
# Hermes's continuation nudge after an output-cap truncation. Route it to the tier with the
# largest output budget: inheriting a low-thinking tier (8k cap) cannot finish a long answer.
TRUNCATION_MARKER = "[System: Your previous response was truncated"
TRUNCATION_TIER = os.environ.get("TRUNCATION_TIER", "think")
# Hermes scheduled cron jobs start with this banner. Nobody waits on them, so they go straight to the
# Nexus combo named here (e.g. an eco-tier model at the same effort) without classifying. Empty = off.
CRON_MARKER = "[IMPORTANT: You are running as a scheduled cron job"
CRON_COMBO = os.environ.get("CRON_COMBO", "cron").strip()
# Hermes wraps a skill invocation (a user's /skill command or a cron job that loads skills) as
#   [IMPORTANT: The user has invoked the "<name>" skill, ...]\n\n<whole skill file, 10-25k chars>
#   [\n\nThe user has provided the following instruction alongside the skill invocation: <the real request>]
# The request is the text after that last separator; classifying the message as it arrives judged the skill
# file instead (live replay: 56 of 2,528 messages, mostly cron jobs, routed at random and, because the cron
# banner is no longer at the start, never reaching the cron combo). A bare invocation with nothing after the
# skill file carries no words to judge: it runs the skill's procedure on SKILL_INVOCATION_TIER.
SKILL_INVOKE_RE = re.compile(r'^\s*\[IMPORTANT: The user has invoked the "[^"\n]{1,120}" skill, indicating they want you to follow')
SKILL_INSTRUCTION_MARK = "The user has provided the following instruction alongside the skill invocation:"
SKILL_INVOCATION_TIER = os.environ.get("SKILL_INVOCATION_TIER", "chat")
# Hermes compaction handoff markers (agent/context_compressor.py) that start a compacted session.
COMPACTION_PREFIXES = ("[CONTEXT COMPACTION", "[PRIOR CONTEXT")
# Meta's Model API (Muse Ember) only reuses a cached prompt prefix when the request carries a
# prompt_cache_key: identical 17k-token prompts sent 1s apart got 0 cached tokens without one and
# ~88% with one (tested 2026-11-12), and live agent steps without a key missed the cache ~18% of the
# time. Nexus forwards the field; Hermes never sets it on the chat-completions route through here.
# One stable key per shared prefix (a bot's system prompt), never per user or session.
# PROMPT_CACHE_KEY=0 turns this off.
PROMPT_CACHE_KEY = os.environ.get("PROMPT_CACHE_KEY", "1").strip().lower() not in ("0", "false", "off", "")
PROMPT_CACHE_KEY_CHARS = int(os.environ.get("PROMPT_CACHE_KEY_CHARS", "1000"))
# Hermes sub-agents all request one combo (delegation.model, "worker") and Hermes has no per-task model choice.
# The lead picks a stronger tier for one task by starting its goal (the child's first user message) with a tag,
# e.g. "[tier: code] Fix the PHP fatal in single-solution.php". WORKER_TIERS maps tag -> Nexus combo
# ("code=worker-code,..."); an unknown or missing tag keeps the requested combo. WORKER_TIERS="" turns this off.
WORKER_TIER_MODEL = os.environ.get("WORKER_TIER_MODEL", "worker").strip()
WORKER_TIERS = {k.strip().lower(): v.strip() for k, _, v in
                (pair.partition("=") for pair in os.environ.get("WORKER_TIERS", "code=worker-code").split(","))
                if k.strip() and v.strip()}
WORKER_TAG_RE = re.compile(r"(?:^|\n)[ \t]*\[tier:[ \t]*([a-z][a-z-]{0,20})[ \t]*\]", re.I)


def worker_tier(messages: list) -> str | None:
    """Combo named by a [tier: x] tag at the start of a line in the first 500 chars of the goal.

    The goal is the first user message, or, from Hermes v1.0.4 on, the part after "TASK:" when the
    parent sent a context (the child's message is then "CONTEXT:\n<context>\n\nTASK:\n<goal>")."""
    first = next((message_text(m) for m in messages if isinstance(m, dict) and m.get("role") == "user"), "")
    if first.startswith("CONTEXT:\n"):
        cut = first.rfind("\n\nTASK:\n")
        if cut >= 0:
            first = first[cut + len("\n\nTASK:\n"):]
    match = WORKER_TAG_RE.search(first[:500])
    return WORKER_TIERS.get(match.group(1).lower()) if match else None



def request_chars(body: dict) -> int:
    """Approximate request size: total characters of message content (text parts only)."""
    total = 0
    for m in body.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            total += sum(len(p.get("text") or "") for p in c if isinstance(p, dict))
    return total


# lamanify:runaway-guard. A model sometimes gets stuck inside a tool call and writes blanks or one fragment over and
# over until Nexus cuts the stream at 900s. Replayed over ~14,600 saved Hermes tool calls (2026-12-24): real output,
# up to 100k characters, never compressed below ~20%; every stuck call fell below 3%, and the longest run of blanks in
# a real one was 400 characters. Size and time are no signal: healthy calls also run for minutes.
RUNAWAY_GUARD = os.environ.get("RUNAWAY_GUARD", "1") != "0"
RUNAWAY_WINDOW = 6000  # characters of one text or tool call that are judged together
RUNAWAY_RATIO = 0.03
RUNAWAY_BLANKS = 2000
RUNAWAY_STEP = 500  # judge again after this many new characters

class RunawayOutput(httpx.TransportError):
    pass

class RunawayGuard:
    """Reads a chat.completion.chunk stream as it passes and says when the output is stuck."""

    def __init__(self):
        self.rest = b""  # the unfinished last line
        self.seen = {}  # channel -> [tail, characters since the last check]
        self.broken = False

    def feed(self, chunk: bytes) -> str | None:
        """The stuck channel ("content", "reasoning_content" or "tool_call"), or None. Never raises."""
        if self.broken or not RUNAWAY_GUARD:
            return None
        try:
            *lines, self.rest = (self.rest + chunk).split(b"\n")
            for line in lines:
                if not line.startswith(b"data:") or b'"delta"' not in line:
                    continue
                for choice in json.loads(line[5:]).get("choices") or []:
                    delta, n = choice.get("delta") or {}, choice.get("index")
                    texts = [((n, k), delta.get(k)) for k in ("content", "reasoning_content")]
                    texts += [((n, "tool_call", t.get("index")), (t.get("function") or {}).get("arguments")) for t in delta.get("tool_calls") or []]
                    for key, text in texts:
                        if isinstance(text, str) and text and self.stuck(key, text):
                            return key[1]
        except Exception as e:  # an unknown shape must never break a healthy stream
            self.broken = True
            print(f"[RouteLLM] runaway guard off for this stream ({type(e).__name__})")
        return None

    def stuck(self, key: tuple, text: str) -> bool:
        tail, new = self.seen.get(key, ("", 0))
        tail, new = (tail + text)[-RUNAWAY_WINDOW:], new + len(text)
        check = new >= RUNAWAY_STEP
        self.seen[key] = (tail, 0 if check else new)
        if not check:
            return False
        if len(tail) >= RUNAWAY_BLANKS and not tail[-RUNAWAY_BLANKS:].strip():
            return True
        raw = tail.encode("utf-8", errors="replace")
        return len(tail) >= RUNAWAY_WINDOW and len(zlib.compress(raw, 1)) < RUNAWAY_RATIO * len(raw)

def runaway_event(rec: dict, channel: str) -> bytes:
    """Ends the stream the way Nexus does at 900s: Hermes retries "upstream connection lost" by itself."""
    rec["runaway"] = channel
    stats["runaway_stopped"] += 1
    print(f"[RouteLLM] WARN stopped stuck output in {channel} (tier {rec.get('tier')}, model {rec.get('resp_model')})")
    error = {"message": "upstream connection lost (RouteLLM stopped stuck, repeating output)", "type": "upstream_error"}
    return b"\ndata: " + json.dumps({"error": error}).encode() + b"\n\n"

def first_token_timeout(body: dict) -> float:
    if request_chars(body) >= LARGE_REQUEST_CHARS:
        return max(FIRST_TOKEN_TIMEOUT, FIRST_TOKEN_TIMEOUT_LARGE)
    return FIRST_TOKEN_TIMEOUT

# Classifier: a request waits at most CLASSIFIER_BUDGET seconds for the route, then uses the
# conversation's last tier (DEFAULT_TIER if none) while the classification finishes in the
# background. One classification gets CLASSIFIER_TIMEOUT seconds in total, with a second
# attempt started alongside the first after CLASSIFIER_HEDGE seconds (0 disables the hedge).
CLASSIFIER_BUDGET = float(os.environ.get("CLASSIFIER_BUDGET", "1.5"))
CLASSIFIER_TIMEOUT = float(os.environ.get("CLASSIFIER_TIMEOUT", "2.5"))
CLASSIFIER_HEDGE = float(os.environ.get("CLASSIFIER_HEDGE", "1.0"))
# Classifier latency grows with input size (measured: ~+1.3s at 120k chars, +3-5s at 250k), so it only
# sees the start and end of a long instruction and the first CONTEXT_CHARS of the quoted parent.
INSTRUCTION_CHARS = int(os.environ.get("CLASSIFIER_INSTRUCTION_CHARS", "1500"))
CONTEXT_CHARS = int(os.environ.get("CLASSIFIER_CONTEXT_CHARS", "500"))
DEFAULT_TIER = os.environ.get("DEFAULT_TIER", "chat")
# Rule-based shortcuts (greetings, continuations, stack traces) that skip the LLM classifier.
PREFILTER = os.environ.get("PREFILTER", "1") != "0"
# Classify the Slack instruction instead of the whole wrapped message, and inherit the
# conversation's last tier for continuations and system notices.
CONTEXT_ROUTING = os.environ.get("CONTEXT_ROUTING", "1") != "0"
# Warn when the model that actually answered does not contain this text ("" disables).
EXPECTED_MODEL = os.environ.get("EXPECTED_MODEL_SUBSTR", "gemini").lower()
# GET /v1/models answers from a copy that a background task refreshes every MODELS_CACHE_TTL seconds, so no client
# ever waits for Nexus (its full list is ~320 KB and takes 1-5 s to build). With MODELS_SLIM the copy holds only
# the combos plus the `auto` alias (what RouteLLM clients actually use) instead of every provider model.
# AUTO_CONTEXT_LENGTH is what clients are told about `auto`; 200000 is what Hermes assumed before the alias was listed.
MODELS_CACHE_TTL = float(os.environ.get("MODELS_CACHE_TTL", "300"))
MODELS_SLIM = os.environ.get("MODELS_SLIM", "1") != "0"
MODELS_EXTRA = [m.strip() for m in os.environ.get("MODELS_EXTRA", "").split(",") if m.strip()]
AUTO_CONTEXT_LENGTH = int(os.environ.get("AUTO_CONTEXT_LENGTH", "200000"))

TIERS = ("routine", "chat", "think")
# Explicit reasoning_effort from callers (e.g. Hermes subagents sending reasoning_effort="low")
# maps straight to the matching combo so 9router's combo suffix never overrides a requested low tier to high.
EFFORT_TIERS = {"none": "routine", "minimal": "routine", "low": "chat", "high": "think", "xhigh": "think"}
if DEFAULT_TIER not in TIERS:
    DEFAULT_TIER = "chat"

# An agent turn makes many calls that all end with the same user message; classify it once.
ROUTE_CACHE_TTL = float(os.environ.get("ROUTE_CACHE_TTL", "1800"))
ROUTE_CACHE_MAX = 5000
route_cache: dict[str, tuple[str, float]] = {}
CONV_TTL = float(os.environ.get("CONV_TTL", "21600"))
CONV_MAX = 5000
conv_state: "OrderedDict[str, tuple[str, float]]" = OrderedDict()  # conversation key -> (last tier, time)
inflight: dict[str, asyncio.Task] = {}
background: set[asyncio.Task] = set()
stats: Counter = Counter()
# Hermes background prompts (skill review, compression) go to "chat" without classifying.
UNCLASSIFIED_CHAT_MARKERS = ("Review the conversation above", "summarization agent")
# Hermes' image-description calls (tools/vision_tools.py, gateway/run_inbound.py) also go to "chat" unclassified.
UNCLASSIFIED_CHAT_PREFIXES = ("Fully describe and explain everything about this image",
                              "Concisely describe this image in 2-4 sentences")

TURSO_URL = os.environ.get("TURSO_URL", "")
TURSO_TOKEN = os.environ.get("TURSO_AUTH_TOKEN", "")

CLASSIFIER_PROMPT = """Classify the user's request into one of: routine, chat, think.
routine: greetings, thanks, simple acknowledgments, pings, simple lookups of a link, status or fact
chat: standard chat, explanations, copywriting, typical tasks
think: audits, architecture, code debugging, disaster recovery plans, troubleshooting complex errors, and requests to check, crawl, test or review many pages or systems or to carry out multi-step work
Judge by how much work the request implies, not by how short it is. A context line, if present, is only the message being replied to: use it to understand what the request refers to.

Return JSON: {"route": "routine"|"chat"|"think"}"""

# The same tiers as Jev questions. Jev reads literally, so each option says what it covers, what it does not
# (naming the neighbouring tier) and gives examples, and the instructions name the state fields (TypeSafe's
# guidance for Choice questions; "the user's own" yes/no because Jev read "a quick yes/no" as any yes/no
# question). On 127 hand-labelled real Slack requests this design picked an acceptable tier for 96-98% across
# runs (one-line criteria: 90%) and sent 2-4 tasks to a lower tier than they need (was 9).
JEV_INSTRUCTIONS = {
    "question": "How much work does the `request` ask the assistant to do?",
    "focus": "Judge the work the request implies, not its length: a short request to change, fix, build or "
             "investigate something is still work.",
    "fields": "`request` is the user's new message. `replying_to`, if present, is the earlier conversation it "
              "follows: use it only to understand what the request refers to.",
}
JEV_CRITERIA = {
    "routine": {
        "what": "No real work: greetings, thanks, acknowledgments, pings, the user's own short yes/no or scheduling "
                "reply, or one simple lookup that returns a single link, status, date or fact (for example whether "
                "a reply or email has arrived).",
        "not_for": "Requests to change, add, remove, fix, write, draft, explain, analyse, plan or test anything, "
                   "however short, and questions that ask for the assistant's judgment or ask it to try something. "
                   "Follow-ups on earlier work are not lookups either: asking whether the requested changes are "
                   "done, saying something is still wrong or unchanged, or asking to check or re-check a page, a "
                   "site or the assistant's work.",
        "examples": ["thanks, noted", "give me the staging link", "any reply from the client yet?",
                     "is the site up now?", "ok terima kasih"],
    },
    "chat": {
        "what": "One bounded task or executing already-decided work: answer a factual question, explain something, "
                "write or draft copy, a post or an email, summarise, make specific edits (changing links, text, "
                "colours, spacing, images, templates or settings), carry out or apply fixes from an agreed plan, "
                "audit or checklist, or follow up on earlier work: finish what is left, look again at something "
                "still wrong, or check a page or the work done.",
        "not_for": "Pure acknowledgments and one-fact lookups (routine). Finding out why something is broken or "
                   "slow, audits, architecture or project planning, trade-off or risk questions asking why one "
                   "approach was chosen or what could go wrong, building brand-new pages or workflows from scratch "
                   "without a plan yet, or running full test suites (think).",
        "examples": ["redirect the hero button to WhatsApp", "draft a follow-up email to the client",
                     "explain how this pricing works", "add more padding under the hero section",
                     "tolong tukar warna butang jadi hijau", "fix all 5 issues from the audit now",
                     "execute the remaining checklist items on staging", "check again"],
    },
    "think": {
        "what": "Deep reasoning, planning, or investigation: finding out why something is broken, wrong or slow, "
                "audits and reviews of many pages, sites or systems, strategy, architecture or project plans, "
                "questions asking why a technical decision was made, comparing options, or assessing risks and "
                "trade-offs, or designing and building new pages, sections, decks or workflows from scratch.",
        "not_for": "Executing or applying edits from an already-decided plan, audit or checklist (chat), or a "
                   "single specific edit, draft, simple explanation or lookup (chat or routine).",
        "examples": ["why is the contact form not sending emails?", "audit all landing pages for SEO issues",
                     "plan the migration of our client sites to the new server",
                     "why did you choose option A over option B and what are the risks?",
                     "build a new pricing page from this brief", "kenapa page checkout error? check dan betulkan"],
    },
}
# Ordered Score levels (0=routine, 1=chat, 2=think) with uniform structured fields per TypeSafe's Score docs.
JEV_SCORE_CRITERIA = [{"level": t, **JEV_CRITERIA[t]} for t in TIERS]
JEV_QUESTIONS = {
    "route": {"type": "score", "instructions": JEV_INSTRUCTIONS, "criteria": JEV_SCORE_CRITERIA},
    "continuation": {
        "type": "noul",
        "instructions": "Is the `request` only a short reply that lets the assistant carry on with its previous task, "
                        "without asking for anything new?",
        "criteria": {
            "true": {"what": "A bare answer or piece of data the assistant asked for: yes, ok, done, try again, "
                             "a choice between offered options, or a value, name, ID or link given with no "
                             "instruction of its own.",
                     "examples": ["ya", "option 2", "done", "the account is under Lamanify", "the second one"]},
            "false": {"what": "A message that asks for something itself: a new task, a question, a correction, a "
                              "change, or an instruction to execute, apply, fix or carry out a plan, even a very "
                              "short one.",
                      "examples": ["give me the link", "remove the banner", "why is it slow?", "draft the email first",
                                   "go ahead and apply the changes"]},
        },
    },
}

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-encoding", "content-length"
}

http: httpx.AsyncClient  # shared pool (set in lifespan) so Nexus connections stay warm
stream_http: httpx.AsyncClient  # shared pool for streaming upstream completions (lamanify:routellm-pool)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global http, stream_http
    http = httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        transport=httpx.AsyncHTTPTransport(retries=1),  # retries connect errors only
    )
    stream_http = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=STREAM_READ_TIMEOUT, write=30.0, pool=10.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=30, keepalive_expiry=120.0),
    )
    refresher = asyncio.create_task(models_refresher())
    try:
        yield
    finally:
        refresher.cancel()
        for task in list(background):
            task.cancel()
        await http.aclose()
        await stream_http.aclose()

app = FastAPI(title="RouteLLM Proxy", version="1.12.1", lifespan=lifespan)

def clean_headers(headers: httpx.Headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}

def spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    background.add(task)
    task.add_done_callback(background.discard)
    return task

def log_event(**fields):
    """One JSON line per request: route, fallback reason, timings, answering model."""
    print(json.dumps({"evt": "req", "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", **fields},
                     separators=(",", ":"), default=str), flush=True)

def ms_since(t0: float) -> float:
    return round((time.time() - t0) * 1000, 1)

async def log_to_turso(prompt_preview: str, route: str, latency_ms: float, client_ip: str = "",
                       status: str = "success", extra: dict | None = None):
    if not TURSO_URL or not TURSO_TOKEN:
        return
    payload = {
        "prompt": prompt_preview,
        "route": route,
        "latency_ms": latency_ms,
        "client_ip": client_ip,
        "model": ROUTER_MODEL,
        **(extra or {}),
    }
    stmt = {
        "sql": """
        INSERT INTO universal_agent_logbook 
        (agent_signature, task_signature, execution_status, raw_payload_summary, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        "args": [
            {"type": "text", "value": "routellm-proxy"},
            {"type": "text", "value": f"route:{route}"},
            {"type": "text", "value": status},
            {"type": "text", "value": json.dumps(payload)},
            {"type": "text", "value": str(int(datetime.now(timezone.utc).timestamp()))}
        ]
    }
    try:
        await http.post(
            TURSO_URL,
            headers={"Authorization": f"Bearer {TURSO_TOKEN}", "Content-Type": "application/json"},
            json={"requests": [{"type": "execute", "stmt": stmt}]},
            timeout=3.0,
        )
    except Exception as e:
        print(f"[RouteLLM] Turso telemetry background error: {type(e).__name__}: {e}")

# ---------------------------------------------------------------------------
# Reading the conversation: what is the user actually asking?
# ---------------------------------------------------------------------------

def message_text(m: dict) -> str:
    content = m.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text").strip()
    return ""

# Hermes-injected blocks that are not the user's words.
MEMORY_RE = re.compile(r"<memory-context>.*?(?:</memory-context>|\Z)", re.S)
SYSTEM_NOTE_RE = re.compile(r"\[System(?: note|:).*?(?:\n\s*\n|\Z)", re.S | re.I)
# Messages that carry no new request: system notes, delegation/iteration notices, compaction handoffs.
NOTICE_RE = re.compile(
    r"^\s*\[(?:System\b|ASYNC DELEGATION|CONTEXT COMPACTION|STILL IN PROGRESS|Context from the interrupted"
    r"|[^\]\n]{0,60}\b(?:tool[- ]iteration|iteration (?:limit|budget)|max(?:imum)? iterations))", re.I)
# Agent notices that Hermes can prefix with a sender tag ("[Azri] [ASYNC DELEGATION ..."). Narrower than
# NOTICE_RE because it is also tried on the user's own words.
# Includes the background-process and subagent-batch notices (tools/process_registry_notifications.py,
# gateway/run_notifications.py).
AGENT_NOTICE_RE = re.compile(
    r"^\s*\[(?:ASYNC DELEGATION|CONTEXT COMPACTION|STILL IN PROGRESS|Context from the interrupted"
    r"|IMPORTANT: (?:\d+ background subagent delegations completed|Background process )"
    r"|Background process \S+ heartbeat #)", re.I)
# Agent messages without a leading bracket (agent/context_compressor.py).
AGENT_TEXT_NOTICES = ("You've reached the maximum number of tool-calling iterations",
                      "Continue from the compressed conversation context above")
# Not the user's words either: the gateway's origin header (one JSON line for the agent) and the vision
# preprocessor's image descriptions (up to thousands of characters, placed before the user's text).
GATEWAY_RE = re.compile(r"Gateway message origin \(JSON data[^\n]*\n\s*\{[^{}\n]*\}[ \t]*\n?(?:[ \t]*Do not guess a reply destination[^.\n]*\.)?")
IMAGE_RE = re.compile(r"\[The user sent an image~ Here's what I can see:.*?~\]", re.S)
# Data blocks that bot scripts append to messages ("=== TURSO PREFLIGHT (...) === ... === END TURSO PREFLIGHT ===").
DATA_BLOCK_RE = re.compile(r"^=== ([A-Z][A-Z ]{2,40}?)(?: \([^)\n]*\))? ===\n.*?^=== END \1 ===[ \t]*$", re.S | re.M)
REPLY_RE = re.compile(r'^\s*\[Replying to:\s*"(?P<ctx>.*?)"\]\s*(?P<rest>.*)$', re.S)
REPLY_WITH_SENDER_RE = re.compile(r'^\s*\[Replying to:\s*"(?P<ctx>.*?)"\]\s*(?P<rest>\[[^\]\n]{1,80}\].*)$', re.S)
SENDER_RE = re.compile(r"^\s*\[[^\]\n|]{1,60}(?:\s*\|\s*Slack user\s*<@\w+>)?\]\s*")
OOB_RE = re.compile(r"^\s*\[OUT-OF-BAND USER MESSAGE")
THREAD_RE = re.compile(r"^\s*\[Thread context\b[^\]\n]*\]\s*", re.I)
THREAD_END = "[End of thread context]"
NEW_MESSAGE_RE = re.compile(r"^\s*\[New message\]\s*")

def split_message(text: str) -> tuple[str, str]:
    """Return (instruction, context). instruction == "" means the message carries no new request."""
    text = DATA_BLOCK_RE.sub("", IMAGE_RE.sub("", GATEWAY_RE.sub("", MEMORY_RE.sub("", text)))).strip()
    if NOTICE_RE.match(text) or AGENT_NOTICE_RE.match(SENDER_RE.sub("", text, count=1)) or text.startswith(AGENT_TEXT_NOTICES):
        return "", ""
    text = SYSTEM_NOTE_RE.sub("", text).strip()
    context = ""
    if OOB_RE.match(text):
        lines = text.split("\n")[1:]
        while lines and (not lines[0].strip() or lines[0].lstrip().startswith(("Gateway message origin", "{", "["))):
            lines.pop(0)
        text = "\n".join(lines).strip()
    elif THREAD_RE.match(text):
        body = THREAD_RE.sub("", text, count=1)
        if THREAD_END in body:  # "...[End of thread context]\n\n[New message]\n[Azri | Slack user <@U…>] text"
            context, text = body.split(THREAD_END, 1)
        else:
            parts = body.split("\n\n")
            text, context = (parts[-1], "\n\n".join(parts[:-1])) if len(parts) > 1 else ("", "")
    m = REPLY_WITH_SENDER_RE.match(text) or REPLY_RE.match(text)
    if m:
        context, text = m.group("ctx"), m.group("rest")
    instruction = SENDER_RE.sub("", NEW_MESSAGE_RE.sub("", text), count=1).strip()
    if AGENT_NOTICE_RE.match(instruction):
        return "", ""
    return instruction, context.strip()

# --- rule-based prefilter (obvious cases, no LLM call) ---
SOCIAL_RE = re.compile(
    r"^(?:hi+|hello|hey+|yo|hiya|good (?:morning|afternoon|evening)|ping|pong|test|testing"
    r"|thanks?(?: you)?(?: (?:a lot|so much|very much|again|received|noted|man|mate|bro))?|thank you(?: so much| very much)?|thx|ty|cheers|many thanks"
    r"|got it|noted|received|understood|cool|nice|great|awesome|perfect|will do|(?:ok|okay),? thanks?)"
    r"(?:\s+(?:there|all|team|everyone|guys))?(?:\s+[a-z]{2,12})?$")
EXEC_SIGNALS = frozenset("""go proceed carry execute do fix apply ship deploy run implement start begin continue keep""".split())
EXEC_WORDS = frozenset("""go on ahead proceed carry out execute do it all of them that this ship deploy fix apply run implement start begin
    continue keep going yes yep yeah yup ok okay sure approved approve confirmed confirm please pls now then and the plan changes edits fixes items tasks checklist""".split())
CONTINUE_EXEC_WORDS = frozenset("""continue keep going please pls now ok okay yes yep yeah yup sure""".split())
CONTINUE_SIGNALS = frozenset("""yes yep yeah yup ok okay sure approved approve confirmed confirm retry try lgtm looks sounds""".split())
CONTINUE_WORDS = frozenset("""yes yep yeah yup ok okay sure approved approve confirmed confirm retry try again please pls now lgtm looks good sounds to me it that this""".split())
STACK_RE = re.compile(
    r"Traceback \(most recent call last\)|\bStack trace:|PHP (?:Fatal|Parse) error|Fatal error: Uncaught|Exception in thread"
    r"|\bpanic: |Segmentation fault|OOMKilled|File \"[^\"\n]+\", line \d+|(?:^|\n)\s*at [\w.$<>]+ \([^)\n]+:\d+:\d+\)"
    r"|(?:^|\n)#\d+ [^\n]*\.php")

def prefilter(instruction: str, context: str) -> tuple[str, str] | None:
    """Cheap rules for obvious cases. Returns ("tier", <tier>), ("exec", <hint>), or ("inherit", <tier if no history>)."""
    flat = re.sub(r"[^\w\s]|_", " ", instruction.lower())
    flat = re.sub(r"\s+", " ", flat).strip()
    words = flat.split()
    if not words:
        return None
    if len(words) <= 6 and STACK_RE.search(context) and len(instruction) <= 60 and not SOCIAL_RE.match(flat):
        return "tier", "think"
    if STACK_RE.search(instruction):
        return "tier", "think"
    if len(words) <= 5 and SOCIAL_RE.match(flat):
        return "tier", "routine"
    if len(words) <= 7 and all(w in EXEC_WORDS for w in words) and any(w in EXEC_SIGNALS for w in words):
        return "exec", "routine_ok" if all(w in CONTINUE_EXEC_WORDS for w in words) else "chat"
    if len(words) <= 6 and all(w in CONTINUE_WORDS for w in words) and any(w in CONTINUE_SIGNALS for w in words):
        return "inherit", "routine" if words[0] in ("lgtm", "looks", "sounds") else DEFAULT_TIER
    return None

# ---------------------------------------------------------------------------
# Route state: per-conversation last tier, per-conversation-and-message cache
# ---------------------------------------------------------------------------

def conversation_key(messages: list) -> str:
    """All requests arrive from one proxy IP, so identify a conversation from its body.

    Only the start of the system prompt and of the first user message is hashed, so a timestamp or other
    per-call text further down does not make every call look like a new conversation."""
    system = next((message_text(m) for m in messages if m.get("role") in ("system", "developer")), "")
    first_user = next((message_text(m) for m in messages if m.get("role") == "user"), "")
    # After a Hermes compaction the first user message is a fixed preamble (>1000 chars) plus the
    # session's own summary, so its first 1000 chars are identical for every compacted session of a
    # bot. Hash the whole message there: the summary is unique per session and stable until the
    # next compaction.
    head = first_user if first_user.startswith(COMPACTION_PREFIXES) else first_user[:1000]
    return hashlib.sha1(f"{system[:1000]}\x00{head}".encode()).hexdigest()[:12]

def prompt_cache_key(messages: list) -> str | None:
    """Stable key for one shared prompt prefix: a hash of the start of the system prompt.

    The start (a bot's identity block) is the same for every session of that bot, while a date or
    memory block further down changes per call, so the key survives both. None when there is no
    system prompt to key on."""
    system = next((message_text(m) for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")), "")
    if not system.strip():
        return None
    return "rl-" + hashlib.sha1(system[:PROMPT_CACHE_KEY_CHARS].encode()).hexdigest()[:16]

def apply_prompt_cache_key(body: dict) -> str | None:
    """Add prompt_cache_key to the request unless the client already sent one. Returns the key sent."""
    if not PROMPT_CACHE_KEY:
        return None
    if body.get("prompt_cache_key"):
        return str(body["prompt_cache_key"])[:64]
    key = prompt_cache_key(body.get("messages") or [])
    if key:
        body["prompt_cache_key"] = key
    return key

# lamanify:open-objects. A tool argument meant to hold anything ({"type": "object"}, e.g. kanban_complete's metadata)
# leaves Hermes as an object with "properties": {} (tools/schema_sanitizer.py). Without "strict": false OpenAI applies
# its strict rules, and then the model can only write {} there (or blanks until it is cut): every bot's metadata was
# empty from 2026-12-09 to 2026-12-26. Only tools with such an argument are marked; the rest go through unchanged.
def has_open_object(schema, top: bool = True) -> bool:
    if isinstance(schema, list):
        return any(has_open_object(s, False) for s in schema)
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if (not top and (kind == "object" or isinstance(kind, list) and "object" in kind) and not schema.get("properties")
            and schema.get("additionalProperties") is not False
            and not any(schema.get(k) for k in ("anyOf", "oneOf", "allOf", "$ref"))):
        return True
    named = [s for k in ("properties", "$defs", "definitions") if isinstance(schema.get(k), dict) for s in schema[k].values()]
    return has_open_object(named + [schema.get(k) for k in ("items", "additionalProperties", "anyOf", "oneOf", "allOf")], False)


def relax_open_tools(body: dict) -> int:
    """Set strict: false on function tools with an open object argument, unless the client chose. Returns how many."""
    count = 0
    for tool in body.get("tools") or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("strict") is None and has_open_object(fn.get("parameters")):
            fn["strict"] = False
            count += 1
    return count


# After a compaction Hermes appends a notice to the next user message (agent/context_compressor.py):
#   [Your active task list was preserved across context compression]\n- [>] 1. <task> (in_progress)\n- [ ] 2. ...
#   [Skills pruned during compression — reload before acting on these tasks]\n<one line: reload skill_view(...) ...>
# It is Hermes talking, not a request, but it was classified like one: 242 of 2,563 real messages (9%) were
# routed on the task-list wording and skill_view() boilerplate, chat or think at random. Strip it; what the
# user wrote next to it (if anything) is the request.
TASK_LIST_RE = re.compile(r"\[Your active task list was preserved across context compression\](?:[ \t]*\n[ \t]*- \[.\][^\n]*)*")
SKILLS_PRUNED_RE = re.compile(r"[ \t]*\[Skills pruned during compression[^\n]*\][ \t]*\n[^\n]*")
TASK_LINE_RE = re.compile(r"^[ \t]*- \[.\]\s*(?:[\w.#-]{1,12}\.\s+)?(.*?)\s*\((?:in_progress|pending|completed)\)\s*$", re.M)

def strip_task_list_notice(text: str) -> tuple[str, str | None]:
    """(text without the compression notice, the preserved task list as plain lines), or (text, None) if absent."""
    m = TASK_LIST_RE.search(text)
    if not m:
        return text, None
    tasks = "; ".join(t for t in TASK_LINE_RE.findall(m.group(0)) if t) or m.group(0)
    return SKILLS_PRUNED_RE.sub("", TASK_LIST_RE.sub("", text, count=1), count=1).strip(), tasks

def unwrap_skill_invocation(text: str) -> tuple[bool, str]:
    """(is_skill_invocation, the request that came with it). The request is "" for a bare invocation."""
    if not SKILL_INVOKE_RE.match(text):
        return False, text
    i = text.rfind(SKILL_INSTRUCTION_MARK)  # the last one: Hermes appends it after the skill file
    return True, text[i + len(SKILL_INSTRUCTION_MARK):].strip() if i >= 0 else ""

def conv_last_tier(conv: str) -> str | None:
    entry = conv_state.get(conv)
    if entry and time.time() - entry[1] < CONV_TTL:
        return entry[0]
    return None

def conv_set(conv: str, tier: str):
    conv_state[conv] = (tier, time.time())
    conv_state.move_to_end(conv)
    while len(conv_state) > CONV_MAX:
        conv_state.popitem(last=False)

def cache_put(key: str, tier: str):
    if len(route_cache) >= ROUTE_CACHE_MAX:
        cutoff = time.time() - ROUTE_CACHE_TTL
        for k in [k for k, (_, t) in route_cache.items() if t < cutoff] or list(route_cache)[:ROUTE_CACHE_MAX // 2]:
            del route_cache[k]
    route_cache[key] = (tier, time.time())

# ---------------------------------------------------------------------------
# LLM classifier
# ---------------------------------------------------------------------------

def cap_instruction(instruction: str) -> str:
    if len(instruction) > INSTRUCTION_CHARS:
        head = INSTRUCTION_CHARS * 2 // 3
        instruction = instruction[:head] + " ... " + instruction[-(INSTRUCTION_CHARS - head):]
    return instruction

def classifier_input(instruction: str, context: str) -> str:
    text = f"Query: {cap_instruction(instruction)}"
    if context:
        text += f"\nContext (the message being replied to): {context[:CONTEXT_CHARS]}"
    return text

def jev_state(instruction: str, context: str) -> dict:
    """Jev's state as named fields; a long context keeps its start (the thread's topic) and its end (the last turn)."""
    state = {"request": cap_instruction(instruction)}
    if context:
        head = CONTEXT_CHARS * 3 // 5
        state["replying_to"] = context if len(context) <= CONTEXT_CHARS else (
            context[:head] + " ... " + context[-(CONTEXT_CHARS - head - 5):])
    return state

JEV_RETRY_STATUSES = (429, 529)

async def jev_call(instruction: str, context: str) -> tuple[str | None, float, str]:
    """One Jev request. Returns (route, confidence, "ok" or "continuation") or (None, 0.0, reason)."""
    payload = {"model": JEV_MODEL, "state": jev_state(instruction, context), "questions": JEV_QUESTIONS}
    headers = {"Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"}
    resp = None
    for attempt in range(2):
        try:
            resp = await http.post(JEV_URL, headers=headers, json=payload, timeout=CLASSIFIER_TIMEOUT)
        except httpx.TimeoutException:
            return None, 0.0, "jev_timeout"
        except httpx.HTTPError as e:
            return None, 0.0, f"jev_transport_{type(e).__name__}"
        if resp.status_code in JEV_RETRY_STATUSES and attempt == 0:
            stats[f"jev_retry_{resp.status_code}"] += 1
            if JEV_RETRY_DELAY > 0:
                await asyncio.sleep(JEV_RETRY_DELAY)
            continue
        break
    if resp is None or resp.status_code != 200:
        return None, 0.0, f"jev_http_{resp.status_code if resp is not None else 0}"
    try:
        answers = resp.json()["answers"]
        route_ans = answers["route"]
        raw_probs = route_ans["probabilities"]
        if isinstance(raw_probs, dict):
            probs = {t: float(raw_probs.get(str(i)) if str(i) in raw_probs else (raw_probs.get(t) or 0.0))
                     for i, t in enumerate(TIERS)}
        elif isinstance(raw_probs, list) and len(raw_probs) == len(TIERS):
            probs = {t: float(raw_probs[i] or 0.0) for i, t in enumerate(TIERS)}
        else:
            return None, 0.0, "jev_invalid"
        follows = float((answers.get("continuation") or {}).get("noul") or 0.0)
        raw_conf = route_ans.get("confidence")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, 0.0, "jev_invalid"
    route = max(TIERS, key=lambda t: (probs[t], TIERS.index(t)))  # a tie goes to the higher tier
    if probs[route] <= 0:
        return None, 0.0, "jev_invalid_route"
    if route == "routine" and probs["routine"] < JEV_ROUTINE_MIN_PROB:
        stats["jev_routine_gated"] += 1
        route = "chat"
    try:
        confidence = float(raw_conf) if raw_conf is not None else (probs[route] - 1 / len(TIERS)) / (1 - 1 / len(TIERS))
    except (ValueError, TypeError):
        confidence = (probs[route] - 1 / len(TIERS)) / (1 - 1 / len(TIERS))
    return route, confidence, "continuation" if follows >= JEV_CONTINUATION else "ok"

async def classifier_call(instruction: str, context: str) -> tuple[str | None, str]:
    """One classification: Jev first when configured; the LLM classifier answers when Jev fails or is unsure
    (confidence below JEV_MIN_CONFIDENCE). An unsure Jev answer still beats no answer. The reason is "ok", or
    "continuation" when Jev says the message only continues the previous task."""
    if not USE_JEV:
        return await llm_call(instruction, context)
    route, confidence, reason = await jev_call(instruction, context)
    if route and confidence >= JEV_MIN_CONFIDENCE:
        stats["classifier_jev"] += 1
        return route, reason
    llm_route, llm_reason = await llm_call(instruction, context)
    if llm_route:
        stats["classifier_llm_after_" + ("jev_unsure" if route else reason)] += 1
        return llm_route, "ok"
    if route:
        stats["classifier_jev_unsure_kept"] += 1
        return route, "ok"
    return None, f"{reason}+{llm_reason}"

async def llm_call(instruction: str, context: str) -> tuple[str | None, str]:
    """One LLM classifier request. Returns (route, "ok") or (None, reason)."""
    try:
        resp = await http.post(
            f"{UPSTREAM}/chat/completions",
            headers={"Authorization": f"Bearer {NEXUS_KEY}", "Content-Type": "application/json"},
            json={
                "model": ROUTER_MODEL,
                "messages": [
                    {"role": "system", "content": CLASSIFIER_PROMPT},
                    {"role": "user", "content": classifier_input(instruction, context)}
                ],
                "response_format": {"type": "json_object"},
                "max_tokens": 15,
                "temperature": 0.0,
                "stream": False
            },
            timeout=CLASSIFIER_TIMEOUT,
        )
    except httpx.TimeoutException:
        return None, "timeout"
    except httpx.HTTPError as e:
        return None, f"transport_{type(e).__name__}"
    if resp.status_code != 200:
        return None, f"http_{resp.status_code}"
    try:
        raw = resp.text.replace("data: [DONE]", "").strip()
        route = json.loads(json.loads(raw)["choices"][0]["message"]["content"]).get("route", "")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None, "invalid_json"
    route = str(route).lower().strip()
    return (route, "ok") if route in TIERS else (None, "invalid_route")

async def classify_hedged(instruction: str, context: str) -> tuple[str | None, str, float, int]:
    """Classify within CLASSIFIER_TIMEOUT, hedging after CLASSIFIER_HEDGE. Returns (route, reason, ms, attempts)."""
    t0 = time.time()
    deadline = t0 + CLASSIFIER_TIMEOUT
    tasks = {asyncio.create_task(classifier_call(instruction, context))}
    attempts, last_reason = 1, "timeout"
    can_hedge = CLASSIFIER_HEDGE > 0
    try:
        while tasks:
            now = time.time()
            if now >= deadline:
                break
            wait = deadline - now
            if can_hedge:
                wait = min(wait, max(0.0, t0 + CLASSIFIER_HEDGE - now))
            done, _ = await asyncio.wait(tasks, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                tasks.discard(task)
                route, reason = task.result()
                if route:
                    return route, reason, ms_since(t0), attempts
                last_reason = reason
            if can_hedge and (not done and time.time() >= t0 + CLASSIFIER_HEDGE - 0.01 or not tasks):
                can_hedge = False  # one extra attempt: on the hedge timer, or at once if the first one failed
                attempts += 1
                tasks.add(asyncio.create_task(classifier_call(instruction, context)))
    finally:
        for task in tasks:
            task.cancel()
    return None, last_reason, ms_since(t0), attempts

async def run_classification(key: str, conv: str, instruction: str, context: str, preview: str, client_ip: str):
    """Classify and record the outcome. Runs as a task so it finishes even if the request stopped waiting."""
    try:
        route, reason, ms, attempts = await classify_hedged(instruction, context)
        if route and reason == "continuation":
            stats["classifier_continuation"] += 1
            route = conv_last_tier(conv) or route  # a bare continuation keeps the conversation's tier
        elif route == "routine" and ROUTINE_FLOOR and conv_last_tier(conv) in ("chat", "think"):
            stats["classifier_floor"] += 1
            route, reason = "chat", "floor"
        if route:
            stats["classifier_ok"] += 1
            cache_put(key, route)  # only real answers are cached, never fallbacks
            conv_set(conv, route)
        else:
            stats[f"classifier_fail_{reason}"] += 1
            print(f"[RouteLLM] Classifier failed ({reason}) after {ms}ms, {attempts} attempt(s)")
        spawn(log_to_turso(preview, route or conv_last_tier(conv) or DEFAULT_TIER, ms, client_ip,
                           status="success" if route else "fallback",
                           extra={"src": "llm" if route else "fallback", "reason": reason, "attempts": attempts,
                                  "input_chars": len(instruction) + len(context)}))
        return route, reason, ms, attempts
    finally:
        inflight.pop(key, None)

def request_reasoning_effort(body: dict) -> str:
    raw = body.get("reasoning_effort")
    if not raw and isinstance(body.get("reasoning"), dict):
        raw = body["reasoning"].get("effort")
    return str(raw or "").strip().lower()


async def route_request(messages: list, client_ip: str = "", reasoning_effort: str = "") -> dict:
    """Pick a tier for a chat request. Never waits more than CLASSIFIER_BUDGET for the LLM."""
    conv = conversation_key(messages)
    last_user = next((message_text(m) for m in reversed(messages) if m.get("role") == "user"), "")
    d = {"tier": DEFAULT_TIER, "src": "default", "reason": None, "classify_ms": 0.0, "conv": conv, "prompt": last_user[:60],
         "input_chars": len(last_user)}
    if not last_user.strip():
        return d
    is_skill, last_user = unwrap_skill_invocation(last_user)
    if is_skill:
        stats["skill_invocation"] += 1
        if not last_user.strip():  # bare invocation: nothing to judge but the skill file itself
            previous = conv_last_tier(conv)
            tier = max((t for t in (previous, SKILL_INVOCATION_TIER) if t in TIERS), key=TIERS.index, default=DEFAULT_TIER)
            if tier != "routine":
                conv_set(conv, tier)
            return {**d, "tier": tier, "src": "rule", "reason": "skill_invocation", "prompt": "[skill invocation]"}
        d["prompt"] = last_user[:60]
    last_user, task_list = strip_task_list_notice(last_user)
    if task_list is not None:
        stats["compression_notice"] += 1
        if not last_user.strip():  # the notice alone: the work goes on at the conversation's tier
            previous = conv_last_tier(conv)
            if previous:
                return {**d, "tier": previous, "src": "inherit", "reason": "compression_notice", "prompt": "[compression notice]"}
            last_user = task_list  # no tier yet (first message of a compacted conversation): judge the preserved tasks
        d["prompt"] = last_user[:60]
    if any(marker in last_user for marker in UNCLASSIFIED_CHAT_MARKERS) or last_user.lstrip().startswith(UNCLASSIFIED_CHAT_PREFIXES):
        return {**d, "tier": "chat", "src": "background"}
    if CRON_COMBO and last_user.lstrip().startswith(CRON_MARKER):
        return {**d, "tier": CRON_COMBO, "src": "rule", "reason": "cron"}
    if last_user.lstrip().startswith(TRUNCATION_MARKER) and TRUNCATION_TIER in TIERS:
        return {**d, "tier": TRUNCATION_TIER, "src": "rule", "reason": "truncation_continuation"}
    effort = str(reasoning_effort or "").strip().lower()
    if effort in EFFORT_TIERS:
        return {**d, "tier": EFFORT_TIERS[effort], "src": "rule", "reason": f"effort_{effort}"}

    previous = conv_last_tier(conv)
    if CONTEXT_ROUTING:
        instruction, context = split_message(last_user)
        d["prompt"] = (instruction or last_user)[:60]
        if not instruction:
            return {**d, "tier": previous or DEFAULT_TIER, "src": "inherit", "reason": "notice"}
    else:
        instruction, context = last_user.strip(), ""
    if PREFILTER:
        hit = prefilter(instruction, context)
        if hit and hit[0] == "tier":
            if hit[1] != "routine":
                conv_set(conv, hit[1])
            return {**d, "tier": hit[1], "src": "rule"}
        if hit and hit[0] == "exec":
            tier = "routine" if previous == "routine" and hit[1] == "routine_ok" else "chat"
            if tier != "routine":
                conv_set(conv, tier)
            return {**d, "tier": tier, "src": "rule", "reason": "execution"}
        if hit and hit[0] == "inherit" and (previous or not context):
            return {**d, "tier": previous or hit[1], "src": "inherit", "reason": "continuation"}

    key = hashlib.sha256(f"{conv}\x00{instruction}\x00{context[:300]}".encode()).hexdigest()
    cached = route_cache.get(key)
    if cached and time.time() - cached[1] < ROUTE_CACHE_TTL:
        conv_set(conv, cached[0])
        return {**d, "tier": cached[0], "src": "cache"}

    task = inflight.get(key)
    if task is None:
        task = inflight[key] = spawn(run_classification(key, conv, instruction, context, instruction[:200], client_ip))
    done, _ = await asyncio.wait({task}, timeout=CLASSIFIER_BUDGET)
    fallback = previous or DEFAULT_TIER
    if not done:
        stats["fallback_budget"] += 1
        return {**d, "tier": fallback, "src": "fallback", "reason": "budget", "classify_ms": round(CLASSIFIER_BUDGET * 1000, 1)}
    try:
        route, reason, ms, _ = task.result()
    except Exception as e:  # classification task crashed: treat as a failed classification
        route, reason, ms = None, f"error_{type(e).__name__}", 0.0
    if route:
        if reason == "continuation":
            return {**d, "tier": route, "src": "inherit", "reason": "continuation", "classify_ms": ms}
        return {**d, "tier": route, "src": "llm", "reason": "floor" if reason == "floor" else None, "classify_ms": ms}
    stats[f"fallback_{reason}"] += 1
    return {**d, "tier": fallback, "src": "fallback", "reason": reason, "classify_ms": ms}

def start_attempt(body: dict, headers: dict, attempt: int) -> dict:
    """Start one upstream streaming attempt as a task that resolves to (chunks, first_chunk)."""
    state = {"attempt": attempt, "client": stream_http, "resp": None, "t0": time.time()}

    async def first_chunk():
        req = state["client"].build_request("POST", f"{UPSTREAM}/chat/completions", json=body, headers=headers)
        state["resp"] = await state["client"].send(req, stream=True)
        chunks = state["resp"].aiter_raw()
        return chunks, await anext(chunks, b"")

    state["task"] = asyncio.create_task(asyncio.wait_for(first_chunk(), first_token_timeout(body)))
    return state

async def close_attempt(state: dict):
    state["task"].cancel()
    try:
        await state["task"]
    except BaseException:
        pass
    if state["resp"] is not None:
        await state["resp"].aclose()

async def open_upstream_stream(body: dict, headers: dict):
    """Send a streaming request, retrying and hedging attempts that produce no first chunk in time.

    Returns (client, resp, chunks, first_chunk, attempt); the caller closes resp and client.
    """
    attempts = 1 + STALL_RETRIES
    hedge_after = HEDGE_AFTER if 0 < HEDGE_AFTER < FIRST_TOKEN_TIMEOUT else None
    running = [start_attempt(body, headers, 1)]
    started = 1
    last_error = None
    try:
        while running:
            done, _ = await asyncio.wait(
                [s["task"] for s in running],
                timeout=hedge_after if started < attempts else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                started += 1
                print(f"[RouteLLM] No first chunk after {hedge_after:.0f}s; hedging with attempt {started}/{attempts}")
                running.append(start_attempt(body, headers, started))
                continue
            for state in [s for s in running if s["task"] in done]:
                running.remove(state)
                try:
                    chunks, first = state["task"].result()
                except (asyncio.TimeoutError, httpx.TransportError) as e:
                    last_error = e
                    print(f"[RouteLLM] No first chunk after {time.time() - state['t0']:.1f}s "
                          f"(attempt {state['attempt']}/{attempts}, {type(e).__name__})")
                    await close_attempt(state)
                    if started < attempts:
                        started += 1
                        running.append(start_attempt(body, headers, started))
                    continue
                if state["attempt"] > 1:
                    print(f"[RouteLLM] First chunk after {time.time() - state['t0']:.1f}s on attempt {state['attempt']}/{attempts}")
                return state["client"], state["resp"], chunks, first, state["attempt"]
        raise last_error
    finally:
        for state in running:  # losers: free their upstream connections
            await close_attempt(state)

def stall_error(e: Exception, chosen: str) -> JSONResponse:
    timed_out = isinstance(e, (asyncio.TimeoutError, httpx.TimeoutException))
    return JSONResponse(
        status_code=504 if timed_out else 502,
        content={"error": {
            "message": f"Upstream gave no first chunk within the first-token timeout "
                       f"on {1 + STALL_RETRIES} attempts ({type(e).__name__})",
            "type": "upstream_timeout" if timed_out else "upstream_error",
        }},
        headers={"X-RouteLLM-Choice": chosen},
    )

def sse_to_completion(raw: bytes) -> dict | None:
    """Merge a stream of chat.completion.chunk events into one chat.completion (None if none parsed)."""
    completion = {"object": "chat.completion"}
    choices = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        try:
            chunk = json.loads(line[5:])
        except ValueError:
            continue
        for key in ("id", "created", "model", "system_fingerprint"):
            if chunk.get(key) is not None:
                completion.setdefault(key, chunk[key])
        if chunk.get("usage"):
            completion["usage"] = chunk["usage"]
        for c in chunk.get("choices") or []:
            choice = choices.setdefault(c.get("index", 0), {"message": {"role": "assistant"}, "calls": {}, "finish_reason": None})
            for key, value in (c.get("delta") or {}).items():
                if key == "tool_calls":
                    calls = choice["calls"]
                    for tc in value or []:
                        idx = tc.get("index")
                        if idx is None:  # no index: a new id starts a new call, otherwise continue the last one
                            idx = len(calls) if tc.get("id") or not calls else max(calls)
                        call = calls.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                        call["id"] = tc.get("id") or call["id"]
                        call["type"] = tc.get("type") or call["type"]
                        fn = tc.get("function") or {}
                        call["function"]["name"] = call["function"]["name"] or fn.get("name") or ""
                        call["function"]["arguments"] += fn.get("arguments") or ""
                elif key == "role":
                    choice["message"]["role"] = value or "assistant"
                elif isinstance(value, str):
                    choice["message"][key] = choice["message"].get(key, "") + value
            if c.get("finish_reason"):
                choice["finish_reason"] = c["finish_reason"]
    if not choices:
        return None
    completion["choices"] = []
    for idx, choice in sorted(choices.items()):
        message = choice["message"]
        if choice["calls"]:
            message["tool_calls"] = [call for _, call in sorted(choice["calls"].items())]
            message["content"] = message.get("content") or None
        else:
            message.setdefault("content", "")
        completion["choices"].append({"index": idx, "message": message, "finish_reason": choice["finish_reason"] or "stop"})
    return completion


MODEL_FIELD_RE = re.compile(rb'"model"\s*:\s*"([^"]+)"')

def model_from_bytes(raw: bytes) -> str | None:
    m = MODEL_FIELD_RE.search(raw)
    return m.group(1).decode("utf-8", "replace") if m else None

def check_model(rec: dict, model: str | None):
    """Record which model answered and flag answers from outside the expected family (e.g. fallbacks)."""
    rec["resp_model"] = model
    if EXPECTED_MODEL and model and EXPECTED_MODEL not in model.lower():
        rec["model_warn"] = True
        stats["unexpected_model"] += 1
        print(f"[RouteLLM] WARN answered by {model!r}, not a {EXPECTED_MODEL} model (tier {rec.get('tier')}): likely an upstream fallback")

models_cache: dict = {"entry": None, "at": 0.0}
models_lock = asyncio.Lock()

def slim_models(payload: dict) -> dict:
    """Keep the combos, any MODELS_EXTRA ids and an `auto` entry. Anything unexpected returns the list untouched,
    so a change in Nexus's format can never leave clients with an empty list."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return payload
    keep = [m for m in data if isinstance(m, dict) and (m.get("owned_by") == "combo" or m.get("id") in MODELS_EXTRA)]
    if not keep or any(m.get("id") == "auto" for m in keep):
        return payload if not keep else {**payload, "data": keep}
    base = next((m for m in keep if m.get("id") == "chat"), keep[0])
    auto = {**base, "id": "auto", "owned_by": "routellm", "context_length": AUTO_CONTEXT_LENGTH}
    if isinstance(base.get("capabilities"), dict):
        auto["capabilities"] = {**base["capabilities"], "contextWindow": AUTO_CONTEXT_LENGTH}
    return {**payload, "data": [auto] + keep}

def static_models() -> tuple:
    """Last resort when nothing was ever fetched: the three tiers plus `auto`."""
    data = [{"id": i, "object": "model", "owned_by": "routellm", "context_length": AUTO_CONTEXT_LENGTH}
            for i in ("auto",) + TIERS]
    return (json.dumps({"object": "list", "data": data}).encode(), 200, {}, "application/json")

async def refresh_models() -> bool:
    """Fetch the list from Nexus into the cache. One fetch at a time. Keeps the last good copy on any failure."""
    async with models_lock:
        try:
            resp = await http.get(f"{UPSTREAM}/models", headers={"Authorization": f"Bearer {NEXUS_KEY}", "Accept-Encoding": "identity"})
        except httpx.HTTPError:
            stats["models_stale"] += 1  # upstream down: keep serving the last good list
            return False
        if resp.status_code != 200:
            stats["models_stale"] += 1
            return False
        content = resp.content
        if MODELS_SLIM:
            try:
                content = json.dumps(slim_models(json.loads(content)), separators=(",", ":")).encode()
            except ValueError:
                pass  # not JSON: pass it through as before
        models_cache["entry"] = (content, resp.status_code, clean_headers(resp.headers), resp.headers.get("content-type", "application/json"))
        models_cache["at"] = time.time()
        return True

async def models_refresher():
    """Warm the list at start-up, then refresh it every MODELS_CACHE_TTL seconds."""
    while True:
        try:
            await refresh_models()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never let the loop die
            stats["models_stale"] += 1
            print(f"[RouteLLM] models refresh failed: {e!r}")
        await asyncio.sleep(max(MODELS_CACHE_TTL, 5.0))

@app.get("/health")
def health():
    return {"status": "ok", "service": "routellm-proxy"}

@app.get("/stats")
def get_stats():
    return {"counters": dict(stats), "route_cache": len(route_cache), "conversations": len(conv_state), "inflight": len(inflight)}

@app.get("/v1/models")
async def list_models():
    entry = models_cache["entry"]
    if entry is None:  # only before the first refresh finished (start-up) or if Nexus has never answered
        await refresh_models()
        entry = models_cache["entry"] or (static_models() if MODELS_SLIM else None)
        if entry is None:
            return JSONResponse({"error": {"message": "upstream model list unavailable"}}, status_code=502)
    content, status, headers, media_type = entry
    return Response(content=content, status_code=status, headers=headers, media_type=media_type)

@app.post("/v1/route")
async def route_only(request: Request):
    """Routing decision for a chat request body, without calling the model (used by run_evals.py)."""
    body = await request.json()
    d = await route_request(body.get("messages") or [], request.client.host if request.client else "", request_reasoning_effort(body))
    return {"route": d["tier"], "src": d["src"], "reason": d["reason"], "classify_ms": d["classify_ms"], "conversation": d["conv"]}

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t_start = time.time()
    body = await request.json()
    model_req = body.get("model", "auto")
    chosen = "chat"
    rec = {"stream": bool(body.get("stream", False)), "model_req": model_req}

    if model_req in ["auto", "default", "chat", "routellm"]:
        d = await route_request(body.get("messages") or [], request.client.host if request.client else "", request_reasoning_effort(body))
        chosen = d["tier"]
        rec.update(conv=d["conv"], tier=chosen, route_src=d["src"], fallback_reason=d["reason"] if d["src"] == "fallback" else None,
                   route_reason=d["reason"] if d["src"] != "fallback" else None, classify_ms=d["classify_ms"], input_chars=d["input_chars"], prompt=d["prompt"])
        body["model"] = chosen
    else:
        tier = model_req
        if WORKER_TIERS and model_req == WORKER_TIER_MODEL:
            picked = worker_tier(body.get("messages") or [])
            if picked:
                body["model"] = tier = picked
        rec.update(tier=tier, route_src="explicit")
    latency_ms = rec.get("classify_ms", 0.0)
    rec["cache_key"] = apply_prompt_cache_key(body)
    rec["open_tools"] = relax_open_tools(body)

    is_stream = rec["stream"]
    headers = {
        "Authorization": f"Bearer {NEXUS_KEY}",
        "Content-Type": "application/json",
        "Accept-Encoding": "identity"
    }

    def finish(status: int, **extra):
        log_event(**rec, status=status, total_ms=ms_since(t_start), **extra)

    t_upstream = time.time()
    if is_stream:
        try:
            client, resp, chunks, first, attempt = await open_upstream_stream(body, headers)
        except (asyncio.TimeoutError, httpx.TransportError) as e:
            finish(504 if isinstance(e, asyncio.TimeoutError) else 502, upstream_error=type(e).__name__)
            return stall_error(e, chosen)
        rec.update(attempts=attempt, ttft_ms=ms_since(t_start), upstream_ttft_ms=ms_since(t_upstream))
        check_model(rec, model_from_bytes(first))

        async def stream_generator():
            seen = first
            completed = False
            guard = RunawayGuard()
            guard.feed(first)
            try:
                if first:
                    yield first
                async for chunk in chunks:
                    open_line = bool(guard.rest)
                    stuck = guard.feed(chunk)
                    if stuck:
                        if open_line:  # finish the line the client already has half of
                            yield chunk[:chunk.find(b"\n") + 1]
                        yield runaway_event(rec, stuck)
                        return
                    if rec["resp_model"] is None and len(seen) < 8192:
                        seen += chunk
                        check_model(rec, model_from_bytes(seen))
                    yield chunk
                completed = True
            finally:
                await resp.aclose()
                finish(resp.status_code, completed=completed)

        resp_headers = clean_headers(resp.headers)
        resp_headers["X-RouteLLM-Choice"] = chosen
        resp_headers["X-RouteLLM-Latency"] = f"{latency_ms}ms"
        resp_headers["X-RouteLLM-Attempts"] = str(attempt)
        resp_headers["X-RouteLLM-Source"] = rec.get("route_src", "")
        if rec.get("resp_model"):
            resp_headers["X-RouteLLM-Model"] = rec["resp_model"]

        return StreamingResponse(
            stream_generator(),
            status_code=resp.status_code,
            headers=resp_headers,
            media_type=resp.headers.get("content-type", "text/event-stream")
        )
    else:
        # Upstream answers a request without "stream" as SSE, and its non-streaming mode is
        # far slower than streaming. Always stream upstream and merge it into one completion.
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        try:
            client, resp, chunks, first, attempt = await open_upstream_stream(body, headers)
        except (asyncio.TimeoutError, httpx.TransportError) as e:
            finish(504 if isinstance(e, asyncio.TimeoutError) else 502, upstream_error=type(e).__name__)
            return stall_error(e, chosen)
        rec.update(attempts=attempt, ttft_ms=ms_since(t_start), upstream_ttft_ms=ms_since(t_upstream))
        try:
            guard, parts = RunawayGuard(), [first]
            guard.feed(first)
            async for chunk in chunks:
                parts.append(chunk)
                stuck = guard.feed(chunk)
                if stuck:
                    runaway_event(rec, stuck)
                    raise RunawayOutput(stuck)
            raw = b"".join(parts)
        except httpx.TransportError as e:
            finish(502, upstream_error=f"mid_stream_{type(e).__name__}")
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream stream broke mid-response ({type(e).__name__})",
                                   "type": "upstream_error"}},
                headers={"X-RouteLLM-Choice": chosen},
            )
        finally:
            await resp.aclose()

        is_sse = "text/event-stream" in resp.headers.get("content-type", "")
        completion = sse_to_completion(raw) if resp.status_code == 200 and is_sse else None
        check_model(rec, (completion or {}).get("model") or model_from_bytes(raw[:8192]))
        resp_headers = {
            "X-RouteLLM-Choice": chosen,
            "X-RouteLLM-Latency": f"{latency_ms}ms",
            "X-RouteLLM-Attempts": str(attempt),
            "X-RouteLLM-Source": rec.get("route_src", ""),
        }
        if rec.get("resp_model"):
            resp_headers["X-RouteLLM-Model"] = rec["resp_model"]
        finish(resp.status_code)
        if completion is not None:
            return JSONResponse(completion, headers=resp_headers)
        return Response(
            content=raw,
            status_code=resp.status_code,
            headers={**clean_headers(resp.headers), **resp_headers},
            media_type=resp.headers.get("content-type", "application/json")
        )
