from langgraph.graph import StateGraph, START, END

from backend.app.agents.state import InvestigationState
from backend.app.agents.context import InvestigationContext

from backend.app.agents.nodes import (
    risk_analysis_node,
    regulatory_research_node,
    investigation_report_node
)

def build_graph():

    builder = StateGraph(
        InvestigationState,
        context_schema=InvestigationContext
    )

    builder.add_node("risk_analysis", risk_analysis_node)

    builder.add_node("regulatory_research",regulatory_research_node)

    builder.add_node("investigation_report", investigation_report_node)

    builder.add_edge(START, "risk_analysis")

    builder.add_edge(
        "risk_analysis",
        "regulatory_research"
    )

    builder.add_edge(
        "regulatory_research",
        "investigation_report"
    )

    builder.add_edge(
        "investigation_report",
        END
    )

    graph = builder.compile()

    return graph