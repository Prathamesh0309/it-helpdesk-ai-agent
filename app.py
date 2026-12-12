"""Streamlit UI for the IT helpdesk agent: chat on the left, how the agent got there under each answer."""
import json
import os

import pandas as pd
import streamlit as st

import ui_service as svc

st.set_page_config(page_title="IT Helpdesk Agent", page_icon="🛠️", layout="wide")

REPO_URL = "https://github.com/Prathamesh0309/it-helpdesk-ai-agent"
PER_SESSION = int(os.getenv("DEMO_MESSAGES_PER_SESSION", "10"))
PER_DAY = int(os.getenv("DEMO_MESSAGES_PER_DAY", "150"))
EXAMPLES = [
    "My VPN keeps dropping every 20 minutes",
    "How many sick days do I get?",
    "I lost my receipt for a work dinner",
    "I got a new phone and my MFA codes stopped working",
    "What is the company's visa sponsorship policy?",
]


@st.cache_resource
def get_limiter():
    return svc.UsageLimiter(PER_SESSION, PER_DAY)


def init_state():
    st.session_state.setdefault("messages", [])  # what is shown
    st.session_state.setdefault("history", [])  # what the agent sees
    st.session_state.setdefault("tickets", [])
    st.session_state.setdefault("shared_used", 0)


def sidebar():
    with st.sidebar:
        st.header("IT Helpdesk Agent")
        st.caption("Hybrid RAG over a fictional company's IT and HR documents, with MCP tools for tickets and Slack.")
        st.session_state["employee"] = st.text_input("Your name", value=st.session_state.get("employee", "Alex"))

        if svc.has_shared_key():
            choice = st.radio("Gemini API key", ["Shared demo key (limited)", "My own key"], index=0)
        else:
            choice = "My own key"
            st.info("Paste a Gemini API key to chat. It stays in this browser session and is not stored.")
        st.session_state["api_key"] = None
        if choice == "My own key":
            st.session_state["api_key"] = st.text_input("Gemini API key", type="password") or None
        else:
            left = max(PER_SESSION - st.session_state["shared_used"], 0)
            st.caption(f"{left} of {PER_SESSION} shared-key messages left this session.")

        st.subheader("Try one")
        for text in EXAMPLES:
            if st.button(text, use_container_width=True):
                st.session_state["pending"] = text

        if st.button("Reset conversation"):
            for key in ("messages", "history", "tickets"):
                st.session_state[key] = []
            st.rerun()
        st.markdown(f"[Source code]({REPO_URL})")


def render_details(result, expanded=False):
    with st.expander("How the agent got there", expanded=expanded):
        st.markdown("**1. Retrieval and guardrail**")
        st.write(svc.guardrail_summary(result))
        st.dataframe(pd.DataFrame(svc.source_rows(result)), hide_index=True, use_container_width=True)
        st.markdown("**2. Decision**")
        st.write(result["decision"].get("reasoning", ""))
        st.markdown("**3. Tool calls**")
        if not result["actions"]:
            st.write("None. The knowledge-base answer was enough.")
        for action in result["actions"]:
            st.code(f"{action['tool']}({json.dumps(action['args'])})\n-> {action['result']}", language="text", wrap_lines=True)
        t = result["timings_ms"]
        st.caption(" · ".join(f"{k} {v} ms" for k, v in t.items()))


def answer(prompt):
    key = st.session_state["api_key"]
    if not key and not svc.has_shared_key():
        st.warning("Add a Gemini API key in the sidebar first.")
        return
    if not key:
        allowed, reason = get_limiter().try_acquire(st.session_state["shared_used"])
        if not allowed:
            st.warning(reason + " Paste your own Gemini key in the sidebar to keep going.")
            return
        st.session_state["shared_used"] += 1

    employee = st.session_state.get("employee") or "Anonymous"
    with st.spinner("Retrieving, reasoning and acting..."):
        try:
            result = svc.handle_message(prompt, employee, st.session_state["history"], api_key=key)
        except Exception as exc:  # a bad key, a quota error, a network failure
            st.error(f"Something went wrong: {exc}")
            return

    st.session_state["messages"] += [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": result["answer"], "result": result},
    ]
    st.session_state["history"] += [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": result["final_response"]},
    ]
    st.session_state["tickets"] += svc.ticket_ids(result)


def main():
    init_state()
    sidebar()
    st.title("IT Helpdesk Agent")
    st.caption("Ask about VPN, laptops, email, security, leave, benefits or expenses. Every answer shows its sources and what the agent did.")

    prompt = st.chat_input("Ask a question") or st.session_state.pop("pending", None)
    if prompt:
        answer(prompt)

    chat_tab, tickets_tab, about_tab = st.tabs(["Chat", "Tickets from this session", "How it works"])
    with chat_tab:
        if not st.session_state["messages"]:
            st.info("Pick an example in the sidebar or type a question below. The last example is deliberately outside the knowledge base: watch it refuse and open a ticket.")
        last = len(st.session_state["messages"]) - 1
        for i, msg in enumerate(st.session_state["messages"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                result = msg.get("result")
                if result:
                    for action in result["actions"]:
                        st.success(svc.action_summary(action), icon="✅")
                    render_details(result, expanded=(i == last))
    with tickets_tab:
        tickets = svc.load_tickets(st.session_state["tickets"])
        if tickets:
            st.dataframe(pd.DataFrame(tickets)[["id", "priority", "status", "issue", "created_at"]],
                         hide_index=True, use_container_width=True)
        else:
            st.write("No tickets yet. They are mock tickets stored on the server, and only the ones you create are listed.")
    with about_tab:
        st.markdown(
            "**Pipeline per message:** rewrite follow-ups into standalone queries, search with dense embeddings and BM25, "
            "merge with reciprocal rank fusion, check the best cosine similarity against a threshold, then answer or "
            "refuse. A schema-constrained decision step picks tools (ticket, Slack, status check), and a fixed rule "
            "always opens a ticket when the knowledge base has nothing relevant.\n\n"
            f"The knowledge base is fictional: IT guides (txt, markdown) and HR and IT policies (PDF). See the [README]({REPO_URL}) "
            "for the chunking comparison, the eval set and its limits."
        )


main()
