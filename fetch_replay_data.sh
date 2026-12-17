#!/usr/bin/env bash
# Pull the data replay_classifiers.py needs from VPS-4 (read-only: `docker logs` and `docker exec` of a
# read-only extractor). Writes replay_data/sessions.jsonl (real Hermes user messages) and
# replay_data/prod_decisions.jsonl (what production RouteLLM decided, from its request log).
#
#   ./fetch_replay_data.sh [--since 2026-12-11T09:50:00Z]
#
# SSH_HOST=coolify-vps4  ROUTELLM_CONTAINER=<name prefix>  HERMES_CONTAINERS="hermes-a hermes-b ..." override the defaults.
# replay_data/ holds real conversations: it is git-ignored, keep it local.
set -euo pipefail
cd "$(dirname "$0")"

SINCE="2026-12-11T09:50:00Z"   # RouteLLM's current container log starts here (11 Dec 2026 09:54 UTC)
while [ $# -gt 0 ]; do
  case "$1" in --since) SINCE="$2"; shift 2 ;; *) echo "unknown arg $1" >&2; exit 2 ;; esac
done
SSH_HOST="${SSH_HOST:-coolify-vps4}"
ROUTELLM_CONTAINER="${ROUTELLM_CONTAINER:-peidxd5s1yctn0ff7tj7zuir}"
mkdir -p replay_data
SSH=(ssh -o BatchMode=yes "$SSH_HOST")

# Hermes containers: named hermes-<id>, minus the helper containers.
if [ -z "${HERMES_CONTAINERS:-}" ]; then
  HERMES_CONTAINERS="$("${SSH[@]}" "docker ps --format '{{.Names}}' | grep '^hermes-' | grep -vE '^hermes-(hq|search)$'")"
fi

: > replay_data/sessions.jsonl
for c in $HERMES_CONTAINERS; do
  echo "== $c" >&2
  "${SSH[@]}" "docker exec -i $c python3 - --since '$SINCE'" < extract_hermes_sessions.py >> replay_data/sessions.jsonl
done
echo "sessions: $(wc -l < replay_data/sessions.jsonl) lines, $(python3 -c "import json;print(sum(len(json.loads(l)['users']) for l in open('replay_data/sessions.jsonl')))") user messages" >&2

# Production decisions: one JSON line per request in the RouteLLM container log (prompt = first 60 chars of the instruction).
RL="$("${SSH[@]}" "docker ps --format '{{.Names}}' | grep '^$ROUTELLM_CONTAINER' | head -1")"
echo "== RouteLLM log from $RL" >&2
"${SSH[@]}" "docker logs $RL 2>&1 | grep '\"evt\":\"req\"'" \
  | python3 -c '
import sys, json
for line in sys.stdin:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("tier") and r.get("route_src") and r.get("prompt") is not None:
        print(json.dumps({k: r.get(k) for k in ("ts", "conv", "tier", "route_src", "route_reason", "fallback_reason", "classify_ms", "input_chars", "prompt")}, ensure_ascii=False, separators=(",", ":")))
' > replay_data/prod_decisions.jsonl
echo "prod decisions: $(wc -l < replay_data/prod_decisions.jsonl) request records" >&2
