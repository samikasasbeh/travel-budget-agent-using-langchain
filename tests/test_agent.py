"""Offline checks for calculations and the agent's tool loop."""

import unittest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from agent import build_agent
from travel_tools import calculate_hotel_cost, calculate_transport_cost, check_budget


class ScriptedToolModel(GenericFakeChatModel):
    """Return scripted tool calls without contacting a model provider."""

    def bind_tools(self, tools, **kwargs):
        return self


class TravelToolsTest(unittest.TestCase):
    def test_hotel_and_transport(self):
        hotel = calculate_hotel_cost.invoke({"nightly_rate": 120, "nights": 3})
        transport = calculate_transport_cost.invoke({"ticket_price": 90})
        self.assertEqual(hotel, 360)
        self.assertEqual(transport, 90)

    def test_multiple_rooms_and_travelers(self):
        self.assertEqual(
            calculate_hotel_cost.invoke({"nightly_rate": 95, "nights": 4, "rooms": 2}), 760
        )
        self.assertEqual(
            calculate_transport_cost.invoke({"ticket_price": 45, "travelers": 3}), 135
        )

    def test_budget_and_rounding(self):
        result = check_budget.invoke({"costs": [360, 90], "budget": 500})
        self.assertEqual(result["remaining"], 50)
        self.assertTrue(result["within_budget"])
        over = check_budget.invoke({"costs": [10.1, 0.2], "budget": 10})
        self.assertEqual(over["total"], 10.3)
        self.assertEqual(over["remaining"], -0.3)
        self.assertFalse(over["within_budget"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValidationError):
            calculate_hotel_cost.invoke({"nightly_rate": -10, "nights": 2})
        with self.assertRaises(ValidationError):
            check_budget.invoke({"costs": [], "budget": 100})

    def test_agent_returns_tool_results_to_model(self):
        model = ScriptedToolModel(messages=iter([
            AIMessage(content="", tool_calls=[{
                "name": "calculate_hotel_cost",
                "args": {"nightly_rate": 120, "nights": 3},
                "id": "hotel-1",
                "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "check_budget",
                "args": {"costs": [360, 90], "budget": 500},
                "id": "budget-1",
                "type": "tool_call",
            }]),
            AIMessage(content="The total is 450, with 50 remaining."),
        ]))
        result = build_agent(model).invoke({
            "messages": [{"role": "user", "content": "Can I afford the trip?"}]
        })
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 2)
        self.assertEqual(tool_messages[0].name, "calculate_hotel_cost")
        self.assertEqual(tool_messages[1].name, "check_budget")
        self.assertIn("450", result["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()
