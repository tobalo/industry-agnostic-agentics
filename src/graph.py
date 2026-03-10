"""Build and compile the orchestrator-worker LangGraph."""

from langgraph.graph import END, START, StateGraph

from src.nodes import assign_workers, orchestrator, synthesizer, worker
from src.schemas import State


def build_graph():
    """
    Wire the graph:  START → orchestrator → fan-out workers → synthesizer → END
    """
    g = StateGraph(State)

    g.add_node("orchestrator", orchestrator)
    g.add_node("worker", worker)
    g.add_node("synthesizer", synthesizer)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", assign_workers, ["worker"])
    g.add_edge("worker", "synthesizer")
    g.add_edge("synthesizer", END)

    return g.compile()
