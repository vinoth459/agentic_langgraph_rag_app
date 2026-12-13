"""Unit tests for routing, citations, and deterministic HR policy tools."""

import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from hr_assist_lg_proj.config.logging_config import configure_logging
from hr_assist_lg_proj.enums.model_provider import ModelProvider
from hr_assist_lg_proj.graph.edges import (
    after_hr_tools,
    after_retrieval,
    route_question,
)
from hr_assist_lg_proj.graph.nodes import latest_question
from hr_assist_lg_proj.graph.state import HRState
from hr_assist_lg_proj.ingestion.chunker import split_handbook
from hr_assist_lg_proj.retrieval.citations import format_docs
from hr_assist_lg_proj.tools.expenses import validate_reimbursement_claim
from hr_assist_lg_proj.tools.leave import validate_leave_request
from hr_assist_lg_proj.tools.payroll import calculate_probation_end


class RAGWorkflowTests(unittest.TestCase):
    def test_model_provider_parses_environment_values(self) -> None:
        self.assertIs(ModelProvider.from_value(" GEMINI "), ModelProvider.GEMINI)

    def test_model_provider_rejects_unsupported_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "Choose one of: openai, gemini"):
            ModelProvider.from_value("local")

    def test_logging_configuration_is_idempotent(self) -> None:
        logger_name = f"hr_assist_lg_proj.tests.logging.{self.id()}"
        logger = configure_logging(logger_name)
        handlers = tuple(logger.handlers)

        try:
            self.assertIs(configure_logging(logger_name), logger)
            self.assertEqual(tuple(logger.handlers), handlers)
        finally:
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()

    def test_latest_question_ignores_earlier_turns(self) -> None:
        question = latest_question(
            {
                "messages": [
                    HumanMessage(content="What is leave?"),
                    AIMessage(content="The handbook says..."),
                    HumanMessage(content="How much leave do I get?"),
                ]
            }
        )

        self.assertEqual(question, "How much leave do I get?")

    def test_policy_context_includes_handbook_page(self) -> None:
        context = format_docs(
            [Document(page_content="Leave policy text", metadata={"page": 17})]
        )

        self.assertIn("[Employee Handbook, page 18]", context)
        self.assertIn("Leave policy text", context)

    def test_chunking_preserves_source_page_metadata(self) -> None:
        chunks = split_handbook(
            [
                Document(
                    page_content="Employee policy " * 150,
                    metadata={"page": 7},
                )
            ]
        )

        self.assertTrue(chunks)
        self.assertTrue(all(chunk.metadata["page"] == 7 for chunk in chunks))

    def test_router_edge_requires_a_route(self) -> None:
        with self.assertRaisesRegex(ValueError, "did not set a route"):
            route_question({"messages": []})

    def test_rejected_tool_result_fetches_policy_context(self) -> None:
        state: HRState = {
            "messages": [
                AIMessage(content=""),
                ToolMessage(content='{"valid": false}', tool_call_id="call-1"),
            ],
            "rejection_explained": False,
        }

        self.assertEqual(after_hr_tools(state), "explain_rejection")

    def test_non_rejected_tool_result_returns_to_agent(self) -> None:
        state: HRState = {
            "messages": [
                AIMessage(content=""),
                ToolMessage(content='{"valid": true}', tool_call_id="call-1"),
            ],
            "rejection_explained": False,
        }

        self.assertEqual(after_hr_tools(state), "hr_agent")

    def test_unstructured_tool_result_returns_to_agent(self) -> None:
        state: HRState = {
            "messages": [
                AIMessage(content=""),
                ToolMessage(content="not-json", tool_call_id="call-1"),
            ],
            "rejection_explained": False,
        }

        self.assertEqual(after_hr_tools(state), "hr_agent")

    def test_retrieval_returns_to_hr_agent_for_action_route(self) -> None:
        self.assertEqual(
            after_retrieval({"messages": [], "route": "hr_action"}),
            "hr_agent",
        )

    def test_leadership_probation_uses_180_days(self) -> None:
        result = calculate_probation_end.invoke(
            {"joining_date": "2026-01-01", "probation_days": 180}
        )

        self.assertEqual(result["probation_end_date"], "2026-06-30")

    def test_sick_leave_reports_certificate_requirement(self) -> None:
        result = validate_leave_request.invoke(
            {
                "leave_type": "SL",
                "days": 5,
                "is_on_probation": False,
                "advance_days": 0,
                "has_medical_certificate": False,
            }
        )

        self.assertIsNone(result["valid"])
        self.assertEqual(result["policy_reference"], "Chapter 7.4")

    def test_long_earned_leave_uses_calendar_day_notice(self) -> None:
        result = validate_leave_request.invoke(
            {
                "leave_type": "EL",
                "days": 4,
                "is_on_probation": False,
                "advance_days": 20,
            }
        )

        self.assertFalse(result["valid"])
        self.assertIn("21 days notice", result["reason"])

    def test_overdue_reimbursement_requires_finance_review(self) -> None:
        result = validate_reimbursement_claim.invoke(
            {
                "days_since_return": 60,
                "amount": 1000,
                "has_approved_travel_request": True,
                "has_required_documents": True,
            }
        )

        self.assertIsNone(result["valid"])
        self.assertIn("Finance Head approval", result["reason"])


if __name__ == "__main__":
    unittest.main()
