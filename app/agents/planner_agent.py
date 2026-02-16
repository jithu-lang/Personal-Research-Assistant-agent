from app.services.llm_service import get_llm

def planner_agent(query: str) -> str:
    llm = get_llm()

    prompt = f"""
Break the user query into research objectives.

Query:
{query}
"""

    return llm.invoke(prompt).content
