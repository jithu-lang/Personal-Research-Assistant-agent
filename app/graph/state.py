from typing import TypedDict, List, Dict

class ResearchState(TypedDict):
    user_query: str
    rewritten_query: str
    papers: List[Dict]
    retrieved_docs: List[Dict]
    analysis: str
    final_answer: str
