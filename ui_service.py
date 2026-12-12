"""The non-UI half of the Streamlit app: everything that can be tested without a browser.

It runs one agent turn (starting the MCP tool server for the duration), makes sure the
search index exists, enforces demo usage limits, and shapes results for display.
"""
import asyncio
import json
import threading
from datetime import date

import chromadb
from mcp import ClientSession
from mcp.client.stdio import stdio_client

import orchestrator
from config import CHROMA_DIR, COLLECTION_NAME, MIN_RELEVANCE, gemini_client, use_api_key

MAX_QUESTION_CHARS = 500

_index_lock = threading.Lock()


def has_shared_key():
    """True when the server has its own Gemini key (an environment variable or Streamlit secret)."""
    return gemini_client is not None


def index_exists():
    try:
        names = [c.name for c in chromadb.PersistentClient(path=CHROMA_DIR).list_collections()]
    except Exception:
        return False
    return COLLECTION_NAME in names


def ensure_index():
    """Build the search index on first use. Returns True if it had to build it.

    The index is made of the same embeddings whichever key builds it, so the first
    visitor's key is as good as any other. The lock stops two visitors building it at once.
    """
    with _index_lock:
        if index_exists():
            return False
        from phase1_ingest import build_index
        build_index()
        return True


async def _run(query, employee, history):
    async with stdio_client(orchestrator.SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await orchestrator.run_turn(session, query, employee, history)


def handle_message(query, employee, history, api_key=None):
    """Run one agent turn and return the structured result.

    api_key, when given, is used for every Gemini call in this turn and nowhere else.
    """
    query = query.strip()[:MAX_QUESTION_CHARS]
    if api_key:
        with use_api_key(api_key):
            ensure_index()
            return asyncio.run(_run(query, employee, history))
    ensure_index()
    return asyncio.run(_run(query, employee, history))


class UsageLimiter:
    """A per-session message cap plus a daily cap across all sessions, for the shared key.

    Counts live in this process only, so a restart resets them. That is enough to stop
    a public demo from draining a key by accident; it is not a security boundary.
    """

    def __init__(self, per_session, per_day, today=date.today):
        self.per_session = per_session
        self.per_day = per_day
        self._today = today
        self._day = today()
        self._used_today = 0
        self._lock = threading.Lock()

    def try_acquire(self, session_used):
        """Returns (allowed, reason). Counts the message against today's budget if allowed."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._used_today = self._today(), 0
            if session_used >= self.per_session:
                return False, f"This session reached its {self.per_session}-message limit on the shared key."
            if self._used_today >= self.per_day:
                return False, "The shared demo key has hit today's limit."
            self._used_today += 1
            return True, ""

    @property
    def used_today(self):
        return self._used_today


def ticket_ids(result):
    """IDs of tickets created during a turn, read from the create_ticket tool results."""
    found = []
    for action in result.get("actions", []):
        if action["tool"] != "create_ticket":
            continue
        try:
            payload = json.loads(action["result"])
        except (TypeError, ValueError):
            continue
        if payload.get("success") and payload.get("ticket_id"):
            found.append(payload["ticket_id"])
    return found


def load_tickets(ids):
    """The stored tickets with these IDs, newest first. Other sessions' tickets are never shown."""
    from mcp_server import _load_tickets
    stored = _load_tickets()
    return sorted((stored[i] for i in ids if i in stored), key=lambda t: t["created_at"], reverse=True)


def guardrail_summary(result):
    """One sentence on why the agent answered or escalated."""
    scores = [s["score"] for s in result["sources"] if s["score"] is not None]
    threshold = result.get("relevance_threshold", MIN_RELEVANCE)
    best = max(scores, default=None)
    if best is None:
        return "No embedding match was available for these results."
    if result["answered_from_kb"]:
        return f"Best match {best:.2f} is at or above the {threshold} threshold, so the agent answered from the knowledge base."
    return f"Best match {best:.2f} is below the {threshold} threshold, so the agent did not trust the knowledge base and opened a ticket."


def source_rows(result):
    return [
        {
            "Document": s["source"],
            "Section": s["title"],
            "Similarity": "keyword only" if s["score"] is None else f"{s['score']:.2f}",
            "Keyword match": s["bm25"] is not None,
        }
        for s in result["sources"]
    ]


def action_summary(action):
    """A plain-English line for one tool call, for the chat view."""
    try:
        payload = json.loads(action["result"])
    except (TypeError, ValueError):
        payload = {}
    args = action.get("args", {})
    tool = action["tool"]
    if tool == "create_ticket":
        if payload.get("success"):
            return f"Opened ticket {payload['ticket_id']} ({args.get('priority', 'medium')} priority)"
        return "Tried to open a ticket and failed"
    if tool == "check_ticket_status":
        if payload.get("success"):
            return f"Checked ticket {payload['ticket_id']}: {payload['status']}"
        return f"Looked up ticket {args.get('ticket_id')}: not found"
    if tool == "notify_slack":
        return f"Posted to #{args.get('channel', 'it-help')} ({args.get('urgency', 'normal')})"
    return f"Called {tool}"
