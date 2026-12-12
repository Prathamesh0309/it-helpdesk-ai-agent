"""Shared settings and the Gemini client used by every module."""
import contextlib
import contextvars
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors

from observability import span

load_dotenv()

_api_key = os.getenv("GEMINI_API_KEY")

# Default client, built from the environment. It is None when no key is set, which
# is allowed: the hosted demo can run entirely on keys that visitors paste in.
gemini_client = genai.Client(api_key=_api_key) if _api_key else None

# A per-request key (see use_api_key). A ContextVar rather than a global, so two
# visitors using the same server process can never see each other's key. It also
# follows asyncio.to_thread, which the orchestrator uses.
_client_override = contextvars.ContextVar("gemini_client_override", default=None)


def get_client():
    """The client for the current request: a per-request key if one is set, else the default."""
    client = _client_override.get() or gemini_client
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to a .env file (see README).")
    return client


@contextlib.contextmanager
def use_api_key(key):
    """Run the enclosed calls with this API key instead of the default one."""
    token = _client_override.set(genai.Client(api_key=key))
    try:
        yield
    finally:
        _client_override.reset(token)

# Models
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.1-flash-lite"
# The judge is deliberately a different model from the generator, so the system
# is not grading its own homework.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.8-flash")

# Vector store
DOCS_DIR = "./data"
CHROMA_DIR = "./db"
COLLECTION_NAME = "it_knowledge_base"

# Retrieval
# dense  = embeddings only (Gemini + ChromaDB)
# bm25   = lexical only (rag/bm25.py)
# hybrid = both, merged with Reciprocal Rank Fusion
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
# structure = split on each document's own headings (.md, numbered PDF headings, '---'
#             blocks in .txt) and prefix a "Document > Section" header; the default
# section   = split on '---' only (on PDFs/markdown this is just a sliding window)
# fixed     = plain sliding window, the baseline
CHUNKING = os.getenv("CHUNKING", "structure")
RRF_K = 60
# How many candidates each retriever contributes before fusion.
CANDIDATE_POOL = 50
TOP_K = 3
# Cosine similarity below this means "nothing relevant found"; we skip the LLM
# and escalate instead of letting it improvise.
# Calibrated empirically on the original two-document KB: in-scope questions
# scored 0.66-0.74, out-of-scope ones 0.51-0.60, so 0.62 sat in the gap. The KB has
# grown since (now ~65 chunks across txt/md/pdf): recalibrate with
# `python evaluate_rag.py --calibrate` and update this value.
MIN_RELEVANCE = 0.62


def generate(model, contents, config=None, retries=6):
    """generate_content with exponential backoff on transient errors.

    Retries 5xx (server overload) and 429 (rate limit / quota burst). Other 4xx
    errors (bad model name, blocked request) are not fixed by waiting, so they
    propagate immediately. Each call is a traced span with latency and token use.
    """
    with span("llm.generate", model=model) as s:
        for attempt in range(retries + 1):
            try:
                response = get_client().models.generate_content(
                    model=model, contents=contents, config=config
                )
            except (errors.ServerError, errors.ClientError) as e:
                transient = isinstance(e, errors.ServerError) or getattr(e, "code", None) == 429
                if not transient or attempt == retries:
                    raise
                s.set(retries=attempt + 1)
                time.sleep(min(2 ** (attempt + 1), 30))
                continue

            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                s.set(
                    prompt_tokens=getattr(usage, "prompt_token_count", None),
                    output_tokens=getattr(usage, "candidates_token_count", None),
                )
            return response
