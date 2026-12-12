import asyncio
import json
import os
import sys
import time

from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import GENERATION_MODEL, MIN_RELEVANCE, generate
from observability import annotate, describe_text, span, trace
from phase1_rag import format_history, generate_answer, is_relevant, retrieve

SERVER_PARAMS = StdioServerParameters(command=sys.executable, args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")])

# Constrained decoding: the model can only return JSON matching this schema, so
# there is no regex-scraping of free text and no malformed-JSON crash.
DECISION_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "needs_ticket": types.Schema(type=types.Type.BOOLEAN),
        "ticket_priority": types.Schema(type=types.Type.STRING, enum=["low", "medium", "high"]),
        "needs_slack": types.Schema(type=types.Type.BOOLEAN),
        "slack_urgency": types.Schema(type=types.Type.STRING, enum=["normal", "urgent"]),
        "ticket_id_to_check": types.Schema(
            type=types.Type.STRING,
            nullable=True,
            description="Ticket ID (e.g. TKT-A3X9F1) if the employee asks about an existing ticket, else null",
        ),
        "reasoning": types.Schema(type=types.Type.STRING),
    },
    required=["needs_ticket", "needs_slack", "reasoning"],
)

SAFE_DEFAULT = {
    "needs_ticket": False,
    "needs_slack": False,
    "ticket_id_to_check": None,
    "reasoning": "Could not parse decision; taking no action.",
}


def decide_actions(query, rag_answer, history):
    """Ask the LLM which tools (if any) to call. Returns a dict."""
    prompt = f"""You are an IT Support Orchestrator Agent.

CONVERSATION HISTORY:
{format_history(history)}

You have already retrieved this answer from the knowledge base:
RAG ANSWER: {rag_answer}

Based on the conversation history and the employee's latest question, decide which actions to take.
Tools:
1. create_ticket - the issue needs tracking or the answer didn't fully resolve it
2. notify_slack - the issue is urgent or needs immediate IT attention
3. check_ticket_status - the employee asks about an existing ticket (set ticket_id_to_check)

Do not create a ticket for a simple question the answer fully resolves.

EMPLOYEE LATEST QUESTION: {query}"""

    try:
        response = generate(
            GENERATION_MODEL,
            prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DECISION_SCHEMA,
                temperature=0,  # routing should be deterministic
            ),
        )
        return {**SAFE_DEFAULT, **json.loads(response.text)}
    except Exception as e:  # network error, blocked response, bad JSON...
        print(f"  ! decision step failed: {e}", file=sys.stderr)
        return dict(SAFE_DEFAULT)


async def call_tool(session, name, args):
    with span(f"tool.{name}"):
        result = await session.call_tool(name, args)
    return result.content[0].text


def _describe_chunk(chunk):
    """The parts of a retrieved chunk a UI or a log needs, without ChromaDB internals."""
    return {
        "source": chunk.get("source"),
        "title": chunk.get("title", ""),
        "score": chunk.get("score"),  # dense cosine similarity; None if only BM25 found it
        "bm25": chunk.get("bm25"),
        "text": chunk.get("text", ""),
    }


async def run_turn(session, query, employee_name, history):
    """Handle one employee message and return everything that happened, as a dict.

    Keys: answer (the knowledge-base answer), final_response (answer plus any
    actions), sources, answered_from_kb, relevance_threshold, decision, actions
    (tool, args, result for each call) and timings_ms. Each call is one trace
    (see observability.py).
    """
    with trace("support_request", query=describe_text(query), turn=len(history) // 2 + 1):
        return await _run_turn(session, query, employee_name, history)


async def orchestrate(session, query, employee_name, history):
    """Like run_turn, but returns only the text reply. The terminal loop uses this."""
    return (await run_turn(session, query, employee_name, history))["final_response"]


async def _run_turn(session, query, employee_name, history):
    print(f"\n{'='*55}\n  Query: {query}\n{'='*55}")
    timings = {}

    # Step 1: RAG (retrieval sees history via query rewriting)
    print("\n[1/3] Running RAG pipeline...")
    t0 = time.perf_counter()
    chunks = await asyncio.to_thread(retrieve, query, history)
    timings["retrieve"] = round((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    rag_answer = await asyncio.to_thread(generate_answer, query, chunks, history)
    timings["answer"] = round((time.perf_counter() - t0) * 1000)
    print(f"  ✓ RAG answer generated from {len(chunks)} chunks")
    answered_from_kb = is_relevant(chunks)
    annotate(answered_from_kb=answered_from_kb)

    # Step 2: Reasoning
    print("\n[2/3] Reasoning about actions...")
    t0 = time.perf_counter()
    with span("decide"):
        decision = await asyncio.to_thread(decide_actions, query, rag_answer, history)
    timings["decide"] = round((time.perf_counter() - t0) * 1000)

    # Deterministic rule on top of the LLM: if the knowledge base had nothing
    # relevant, a human has to pick this up, so always open a ticket.
    if not answered_from_kb and not decision.get("ticket_id_to_check"):
        decision["needs_ticket"] = True
        decision.setdefault("ticket_priority", "medium")
        decision["reasoning"] += " (Escalated: no relevant knowledge-base content.)"
    print(f"  ✓ Decision: {decision['reasoning']}")
    annotate(escalated=bool(decision.get("needs_ticket")), notified_slack=bool(decision.get("needs_slack")))

    # Step 3: Act
    print("\n[3/3] Taking actions...")
    actions = []
    actions_taken = []

    async def act(label, tool, args, summary):
        print(f"  → {label}...")
        t = time.perf_counter()
        result = await call_tool(session, tool, args)
        actions.append({"tool": tool, "args": args, "result": result,
                        "duration_ms": round((time.perf_counter() - t) * 1000)})
        actions_taken.append(f"{summary}: {result}")

    if decision.get("ticket_id_to_check"):
        await act("Checking ticket status", "check_ticket_status",
                  {"ticket_id": decision["ticket_id_to_check"]}, "Ticket status")

    if decision.get("needs_ticket"):
        await act("Creating ticket", "create_ticket", {
            "employee_name": employee_name,
            "issue_summary": query,
            "priority": decision.get("ticket_priority", "medium"),
        }, "Ticket created")

    if decision.get("needs_slack"):
        await act("Notifying Slack", "notify_slack", {
            "channel": "it-help",
            "message": f"Employee {employee_name} needs help: {query}",
            "urgency": decision.get("slack_urgency", "normal"),
        }, "Slack notified")

    if not actions_taken:
        print("  ✓ No actions needed - RAG answer is sufficient")

    final_response = rag_answer
    if actions_taken:
        final_response += "\n\n--- Actions Taken ---"
        for action in actions_taken:
            final_response += f"\n• {action}"

    return {
        "answer": rag_answer,
        "final_response": final_response,
        "sources": [_describe_chunk(c) for c in chunks],
        "answered_from_kb": answered_from_kb,
        "relevance_threshold": MIN_RELEVANCE,
        "decision": decision,
        "actions": actions,
        "timings_ms": timings,
    }


async def main():
    print("=== IT Support Copilot - Orchestrator ===")
    print("Type 'quit' to exit\n")

    employee = (await asyncio.to_thread(input, "Your name: ")).strip() or "Anonymous"
    print(f"\nHello {employee}! How can I help you today?")
    print("(Type 'reset' to start a new conversation)\n")

    history = []

    # One MCP server process and session for the whole conversation, rather
    # than spawning a new subprocess for every tool call.
    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            while True:
                question = (await asyncio.to_thread(input, "You: ")).strip()

                if question.lower() in ("quit", "exit"):
                    print("Goodbye!")
                    break
                if question.lower() == "reset":
                    history.clear()
                    print("Conversation reset! Starting fresh.\n")
                    continue
                if not question:
                    continue

                try:
                    answer = await orchestrate(session, question, employee, history)
                except Exception as e:
                    print(f"\nSomething went wrong: {e}\n")
                    continue

                # Append AFTER answering so the current turn isn't in its own history.
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": answer})
                print(f"\n🤖 IT Copilot:\n{answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
