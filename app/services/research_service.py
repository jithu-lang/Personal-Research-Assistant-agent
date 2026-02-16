
from app.services.arxiv_service import fetch_papers
from app.services.embedding_service import embed_texts
from app.memory.vector_store import VectorStore
from app.utils.text_splitter import split_text
import time
from typing import List


_query_cache = {}

def build_research_context(query: str, top_k: int = 3) -> str:
    """
    Full RAG pipeline returning a string context built from top_k unique paper chunks.
    """
    # 1) fetch (with caching)
    papers = _query_cache.get(query)
    if papers is None:
        papers = fetch_papers(query, max_results=12)
        _query_cache[query] = papers
        # be gentle with arXiv
        time.sleep(0.5)

    if not papers:
        return "No research papers found for this query."

    # 2) optional filter for healthcare terms
    filtered = []
    for p in papers:
        text = (p.get("title", "") + " " + p.get("summary", "")).lower()
        if any(k in text for k in ("health", "medical", "clinical", "healthcare")):
            filtered.append(p)
    papers = filtered if filtered else papers

    # 3) chunk and add to vector store
    documents = []
    for p in papers:
        full_text = p["title"] + "\n\n" + (p.get("summary") or "")
        chunks = split_text(full_text)
        for c in chunks:
            documents.append({"content": c, "title": p["title"], "url": p["pdf_url"]})

    if not documents:
        return "No valid document content found."

    texts = [d["content"] for d in documents]
    embeddings = embed_texts(texts)
    if not embeddings:
        return "Embedding generation failed."

    dim = len(embeddings[0])
    store = VectorStore(dim)
    store.add(embeddings, documents)

    # retrieve a bit more then dedupe by title
    q_emb = embed_texts([query])[0]
    retrieved = store.search(q_emb, k=10)

    unique = []
    seen = set()
    for doc in retrieved:
        if doc["title"] not in seen:
            unique.append(doc)
            seen.add(doc["title"])
        if len(unique) >= top_k:
            break

    # build the context string
    context_parts = []
    for d in unique:
        part = f"Title: {d['title']}\nContent: {d['content']}\nSource: {d['url']}"
        context_parts.append(part)

    return "\n\n".join(context_parts)

def get_top_healthcare_papers(query: str, top_n: int = 5):
    """
    Return top_n raw papers (title, summary, pdf_url) from arXiv for the query.
    Useful when you want the user to pick two specific papers to compare.
    """
    papers = fetch_papers(query, max_results=top_n)
    return papers

def compare_two_papers(paper_a: dict, paper_b: dict, llm) -> str:
    """
    Given two paper dicts (title, summary, pdf_url), ask the LLM to compare them.
    llm must provide an invoke(prompt) -> response.content
    """
    prompt = f"""
You are an expert research assistant. Compare two research papers and produce a structured comparison.
Structure:
1) Short summary of Paper A
2) Short summary of Paper B
3) Key differences (methods, datasets, strengths, weaknesses, results)
4) Practical implications / use in healthcare
5) Which paper is better suited for clinical application and why
Please use only the information provided below.

=== PAPER A ===
Title: {paper_a.get('title')}
Summary: {paper_a.get('summary')}
URL: {paper_a.get('pdf_url')}

=== PAPER B ===
Title: {paper_b.get('title')}
Summary: {paper_b.get('summary')}
URL: {paper_b.get('pdf_url')}
"""
    resp = llm.invoke(prompt)
    # assume resp has .content if using ChatGroq wrapper like your earlier code
    return getattr(resp, "content", str(resp))
