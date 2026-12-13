"""Shared state schema for the employee handbook LangGraph."""

from typing import Literal, Required, TypedDict
from typing_extensions import Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Route = Literal["policy_question", "hr_action", "out_of_scope"]


class HRState(TypedDict, total=False):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    route: Route
    policy_context: str
    rejection_explained: bool