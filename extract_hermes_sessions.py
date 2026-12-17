"""Dump real user messages from a Hermes container's session stores as JSONL (read-only, stdlib only).

Runs INSIDE a Hermes container (fetch_replay_data.sh pipes it through `docker exec -i ... python3 - --since ...`):

    python3 - --since 2026-12-11T09:50:00Z [--max-chars 20000] < extract_hermes_sessions.py

It scans /opt/data/state.db and /opt/data/profiles/*/state.db, opens every database read-only and prints one
line per session that has user messages since --since:

    {"profile", "session_id", "source", "started_at", "users": [{"ts", "text", "kind"}, ...]}

`text` is the stored user message (`messages.content`): the Slack sender tag, "[Replying to: ...]" and thread
wrappers are what the classifier sees; the memory block Hermes adds only to the API copy is stripped by the proxy
anyway. Obvious secrets are masked. Output contains real conversations: keep it local, never commit it.
"""
import argparse, datetime, glob, json, os, re, sqlite3, sys

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True, help="UTC time, e.g. 2026-12-11T09:50:00Z")
ap.add_argument("--max-chars", type=int, default=80000, help="keep the first N and last N/4 chars of longer messages "
                "(skill-loaded cron prompts are ~25k chars with the real task in the middle: do not cut them)")
args = ap.parse_args()
SINCE = datetime.datetime.fromisoformat(args.since.replace("Z", "+00:00")).timestamp()

SECRETS = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|xox[abprs]-[A-Za-z0-9\-]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_\-]{30,}|eyJ[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{10,}|"
    r"(?i:bearer)\s+[A-Za-z0-9._\-]{20,}|(?i:password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*\S{6,})")

def clean(text: str) -> str:
    text = SECRETS.sub("[REDACTED]", text)
    if len(text) > args.max_chars + args.max_chars // 4:
        text = text[:args.max_chars] + "\n...[cut]...\n" + text[-(args.max_chars // 4):]
    return text

paths = [p for p in ["/opt/data/state.db"] + sorted(glob.glob("/opt/data/profiles/*/state.db")) if os.path.exists(p)]
for path in paths:
    profile = "main" if path == "/opt/data/state.db" else path.split("/")[-2]
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        db.execute("PRAGMA query_only=1")
        rows = db.execute(
            "SELECT m.session_id, m.timestamp, m.content, m.display_kind, s.source, s.started_at "
            "FROM messages m JOIN sessions s ON s.id = m.session_id "
            "WHERE m.role = 'user' AND m.timestamp >= ? AND m.content IS NOT NULL AND trim(m.content) != '' "
            "ORDER BY m.session_id, m.timestamp, m.id", (SINCE,)).fetchall()
    except sqlite3.Error as e:
        print(f"[extract] {path}: {type(e).__name__}: {e}", file=sys.stderr)
        continue
    sessions: dict[str, dict] = {}
    for sid, ts, content, kind, source, started in rows:
        s = sessions.setdefault(sid, {"profile": profile, "session_id": sid, "source": source,
                                      "started_at": started, "users": []})
        s["users"].append({"ts": ts, "text": clean(content), "kind": kind})
    for s in sessions.values():
        print(json.dumps(s, ensure_ascii=False, separators=(",", ":")))
    print(f"[extract] {path}: {len(rows)} user messages in {len(sessions)} sessions", file=sys.stderr)
