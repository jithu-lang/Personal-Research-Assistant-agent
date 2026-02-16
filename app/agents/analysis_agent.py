from app.services.llm_service import get_llm

def analysis_agent(query: str, context: str) -> str:
    llm = get_llm()

    prompt = f"""
Analyze the research context below.

Query:
{query}

Context:
{context}
"""

    return llm.invoke(prompt).content
