from typing import TypedDict
from langgraph.graph import StateGraph, END

from app.agents.planner_agent import planner_agent
from app.agents.research_agent import research_agent
from app.agents.analysis_agent import analysis_agent
from app.agents.answer_agent import answer_agent



class ResearchState(TypedDict):
    user_query: str
    plan: str
    context: str
    analysis: str
    final_answer: str

def planner_node(state: ResearchState):
    plan = planner_agent(state["user_query"])
    return {"plan": plan}

def research_node(state: ResearchState):
    context = research_agent(state["user_query"])
    return {"context": context}

def analysis_node(state: ResearchState):
    analysis = analysis_agent(
        state["user_query"],
        state["context"]
    )
    return {"analysis": analysis}

def answer_node(state: ResearchState):
    final = answer_agent(
        state["user_query"],
        state["analysis"]
    )
    return {"final_answer": final}

def build_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("research", research_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("answer", answer_node)

    builder.set_entry_point("planner")

    builder.add_edge("planner", "research")
    builder.add_edge("research", "analysis")
    builder.add_edge("analysis", "answer")
    builder.add_edge("answer", END)

    return builder.compile()
