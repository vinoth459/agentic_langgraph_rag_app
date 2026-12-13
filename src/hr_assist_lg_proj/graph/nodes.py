"""LangGraph node implementations for the employee handbook assistant."""

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.retrievers import BaseRetriever
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from hr_assist_lg_proj.graph.state import HRState, Route
from hr_assist_lg_proj.prompts.hr_assistant import (
    HR_AGENT_PROMPT,
    OUT_OF_SCOPE_MESSAGE,
    POLICY_ANSWER_PROMPT,
    REJECTION_CONTEXT_SUFFIX,
    ROUTER_PROMPT,
)
from hr_assist_lg_proj.retrieval.citations import format_docs
from hr_assist_lg_proj.tools import HR_TOOLS


def message_text(message: BaseMessage) -> str:
    """Return readable text from a LangChain message content value."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return str(content)


def latest_question(state: HRState) -> str:
    """Return the latest employee message or fail for an invalid graph input."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message_text(message)
    raise ValueError("The graph input must contain an employee message.")


class RouteDecision(BaseModel):
    """Structured output used to select a graph branch."""

    route: Route = Field(description="The single route this question belongs to.")
    reason: str = Field(description="One short sentence explaining the choice.")


class HRNodes:
    """Node functions configured with one chat model and one handbook retriever."""

    def __init__(self, llm: BaseChatModel, retriever: BaseRetriever) -> None:
        self.llm = llm
        self.retriever = retriever
        self.router_llm = llm.with_structured_output(RouteDecision)
        self.llm_with_tools = llm.bind_tools(HR_TOOLS)

    def router(self, state: HRState) -> dict[str, object]:
        decision_result = self.router_llm.invoke(
            [
                SystemMessage(content=ROUTER_PROMPT),
                HumanMessage(content=latest_question(state)),
            ]
        )
        decision = RouteDecision.model_validate(decision_result)
        return {
            "route": decision.route,
            "policy_context": "",
            "rejection_explained": False,
        }

    def retrieve_policy(self, state: HRState) -> dict[str, object]:
        question = latest_question(state)
        update: dict[str, object] = {}

        if state.get("route") == "hr_action":
            for message in reversed(state["messages"]):
                if isinstance(message, ToolMessage):
                    question = f"{question}\n{message_text(message)}"
                    break
            update["rejection_explained"] = True

        documents = self.retriever.invoke(question)
        update["policy_context"] = (
            format_docs(documents)
            or "No relevant section was found in the Employee Handbook."
        )
        return update

    def policy_answer(self, state: HRState) -> dict[str, object]:
        system = SystemMessage(
            content=POLICY_ANSWER_PROMPT.format(
                context=state.get("policy_context", "")
            )
        )
        response = self.llm.invoke([system, *state["messages"]])
        return {"messages": [response]}

    def hr_agent(self, state: HRState) -> dict[str, object]:
        if state.get("rejection_explained"):
            prompt = HR_AGENT_PROMPT + REJECTION_CONTEXT_SUFFIX.format(
                context=state.get("policy_context", "")
            )
            response = self.llm.invoke(
                [SystemMessage(content=prompt), *state["messages"]]
            )
        else:
            response = self.llm_with_tools.invoke(
                [SystemMessage(content=HR_AGENT_PROMPT), *state["messages"]]
            )
        return {"messages": [response]}

    @staticmethod
    def out_of_scope(state: HRState) -> dict[str, object]:
        del state
        return {"messages": [AIMessage(content=OUT_OF_SCOPE_MESSAGE)]}
