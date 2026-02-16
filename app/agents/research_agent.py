from app.services.research_service import build_research_context

def research_agent(query: str) -> str:
    return build_research_context(query)
