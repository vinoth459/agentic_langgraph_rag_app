"""Compile the employee handbook assistant's LangGraph workflow."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from hr_assist_lg_proj.config.settings import check_config
from hr_assist_lg_proj.graph.edges import (
    after_hr_tools,
    after_retrieval,
    route_question,
)
from hr_assist_lg_proj.graph.nodes import HRNodes
from hr_assist_lg_proj.graph.state import HRState
from hr_assist_lg_proj.providers.chat import create_chat_model
from hr_assist_lg_proj.retrieval.retriever import build_retriever
from hr_assist_lg_proj.tools import HR_TOOLS


def build_graph(
    llm: BaseChatModel | None = None,
    retriever: BaseRetriever | None = None,
):
    """Build and compile the graph, allowing injected components for tests."""
    if llm is None or retriever is None:
        check_config()
    if llm is None:
        llm = create_chat_model()
    if retriever is None:
        retriever = build_retriever()

    nodes = HRNodes(llm, retriever)
    graph = StateGraph(HRState)

    graph.add_node("router", nodes.router)
    graph.add_node("retrieve_policy", nodes.retrieve_policy)
    graph.add_node("policy_answer", nodes.policy_answer)
    graph.add_node("hr_agent", nodes.hr_agent)
    graph.add_node("tools", ToolNode(HR_TOOLS))
    graph.add_node("out_of_scope", nodes.out_of_scope)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_question,
        {
            "policy_question": "retrieve_policy",
            "hr_action": "hr_agent",
            "out_of_scope": "out_of_scope",
        },
    )
    graph.add_conditional_edges(
        "retrieve_policy",
        after_retrieval,
        {"policy_answer": "policy_answer", "hr_agent": "hr_agent"},
    )
    graph.add_conditional_edges(
        "hr_agent",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph.add_conditional_edges(
        "tools",
        after_hr_tools,
        {"hr_agent": "hr_agent", "explain_rejection": "retrieve_policy"},
    )
    graph.add_edge("policy_answer", END)
    graph.add_edge("out_of_scope", END)

    return graph.compile()
