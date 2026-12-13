"""Interactive command-line interface for the employee handbook assistant."""

from langchain_core.messages import AnyMessage, HumanMessage

from hr_assist_lg_proj.config.logging_config import configure_logging
from hr_assist_lg_proj.constants.app_constants import APP_NAME
from hr_assist_lg_proj.graph.nodes import message_text
from hr_assist_lg_proj.graph.workflow import build_graph


def main() -> None:
    """Run an interactive handbook Q&A session."""
    configure_logging()
    graph = build_graph()
    messages: list[AnyMessage] = []
    print(f"{APP_NAME}. Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = graph.invoke(
            {"messages": [*messages, HumanMessage(content=question)]}
        )
        messages = result["messages"]
        print(f"\nAssistant: {message_text(messages[-1])}")
