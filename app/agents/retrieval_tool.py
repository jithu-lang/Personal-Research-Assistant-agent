
from langchain.tools import Tool
from app.services.research_service import build_research_context, get_top_healthcare_papers

def retrieval_tool(query: str) -> str:
    """Return an assembled context for a query (RAG context)."""
    return build_research_context(query)

def list_papers_tool(query: str) -> str:
    """
    Return a short enumerated list of top paper titles to let the user pick 2 to compare.
    Format:
    1) title - url
    2) ...
    """
    papers = get_top_healthcare_papers(query, top_n=8)
    if not papers:
        return "No papers found for this query."
    lines = []
    for i, p in enumerate(papers, start=1):
        lines.append(f"{i}) {p['title']} - {p['pdf_url']}")
    return "\n".join(lines)


