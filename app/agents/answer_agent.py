from app.services.llm_service import get_llm

def answer_agent(query: str, analysis: str) -> str:
    llm = get_llm()

    prompt = f"""
Generate final structured answer.

Query:
{query}

Analysis:
{analysis}
"""

    return llm.invoke(prompt).content
