import json
from json import JSONDecodeError

from langchain_core.messages import AIMessage, ToolMessage

from hr_assist_lg_proj.graph.state import HRState


def route_question(state: HRState) -> str:
    """Branch 1: send the question down the right path."""
    route = state.get("route")
    if route is None:
        raise ValueError("The router did not set a route.")
    return route


def after_hr_tools(state: HRState) -> str:
    """Branch 2: did a validation tool REJECT the request?

    - Yes, and we have not explained it yet -> "explain_rejection"
      (detour through retrieve_policy to fetch the rule behind the rejection)
    - Otherwise                             -> "hr_agent"
      (the normal agent <-> tools loop)
    """
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage):
            break
        if isinstance(message, ToolMessage):
            if not isinstance(message.content, str):
                return "hr_agent"
            try:
                result = json.loads(message.content)
            except JSONDecodeError:
                return "hr_agent"
            if (
                isinstance(result, dict)
                and result.get("valid") is False
                and not state.get("rejection_explained")
            ):
                return "explain_rejection"
            return "hr_agent"
    return "hr_agent"


def after_retrieval(state: HRState) -> str:
    """Branch 3: retrieve_policy is shared by two paths -- where do we go next?"""
    if state.get("route") == "hr_action":
        return "hr_agent"
    return "policy_answer"
