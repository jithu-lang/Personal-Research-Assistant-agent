# app/tools/tools.py
from langchain.tools import Tool
from app.tools.retrieval_tool import retrieval_tool, list_papers_tool
from app.services.research_service import compare_two_papers, get_top_healthcare_papers
from app.services.llm_service import get_llm

def compare_by_index_tool(selection: str) -> str:
    """
    selection: "query|index_a|index_b"
    Example: "healthcare LLM|2|5"
    This tool fetches top 8 papers for 'query', picks indices, and returns an LLM comparison.
    """
    try:
        parts = [p.strip() for p in selection.split("|")]
        if len(parts) != 3:
            return "Invalid format. Use: query|index_a|index_b"
        q, a_idx, b_idx = parts
        a_idx = int(a_idx) - 1
        b_idx = int(b_idx) - 1
        papers = get_top_healthcare_papers(q, top_n=10)
        if not papers:
            return "No papers found for that query."
        if a_idx < 0 or a_idx >= len(papers) or b_idx < 0 or b_idx >= len(papers):
            return f"indices out of range (found {len(papers)} papers)."
        a = papers[a_idx]
        b = papers[b_idx]
        llm = get_llm()
        return compare_two_papers(a, b, llm)
    except Exception as e:
        return f"Error: {e}"

def get_tools():
    """
    Returns a list of LangChain Tool objects.
    We're NOT using decorators here; instead we wrap the callables in Tool(...)
    """
    return [
        Tool(
            name="ResearchRetriever",
            func=retrieval_tool,
            description="Retrieve RAG context (academic papers and summaries) for a research query."
        ),
        Tool(
            name="ListPapers",
            func=list_papers_tool,
            description="List top arXiv paper titles and links for a research query. Use this to pick indices for comparison."
        ),
        Tool(
            name="CompareByIndex",
            func=compare_by_index_tool,
            description="Compare two papers given a string: 'query|index_a|index_b'. Index refers to the output from ListPapers."
        )
    ]
