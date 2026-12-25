"""Build and run the travel budget agent."""

import argparse
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from prompts import SYSTEM_PROMPT
from react_agent import build_react_agent
from travel_tools import TRAVEL_TOOLS, calculate_hotel_cost, calculate_transport_cost, check_budget

EXAMPLE_QUESTION = (
    "I am visiting Paris for 3 nights. My hotel costs €120 per night and my return "
    "train ticket costs €90. Can I stay within my €500 budget?"
)


def build_agent(model):
    """Connect the model, tools, and instructions to LangChain's agent loop."""
    return create_agent(model=model, tools=TRAVEL_TOOLS, system_prompt=SYSTEM_PROMPT)


def run_demo() -> None:
    """Show the calculations directly, without calling a hosted model."""
    hotel = calculate_hotel_cost.invoke({"nightly_rate": 120, "nights": 3})
    transport = calculate_transport_cost.invoke({"ticket_price": 90})
    result = check_budget.invoke({"costs": [hotel, transport], "budget": 500})
    print("Local tool demonstration")
    print(f"Hotel cost: {hotel:.2f}")
    print(f"Transport cost: {transport:.2f}")
    print(f"Total: {result['total']:.2f}")
    print(f"Budget: {result['budget']:.2f}")
    print(f"Remaining: {result['remaining']:.2f}")
    print(f"Within budget: {result['within_budget']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate travel costs with a LangChain agent.")
    parser.add_argument("--question", default=EXAMPLE_QUESTION, help="Travel budget question")
    parser.add_argument("--demo", action="store_true", help="Run the local tools without a model")
    parser.add_argument("--show-tools", action="store_true", help="Print tool calls and results")
    parser.add_argument("--agent-mode", choices=["react", "modern"], default="react",
                        help="Use the text ReAct prompt or structured tool calling")
    args = parser.parse_args()
    load_dotenv()

    if args.demo:
        run_demo()
        return
    if not os.getenv("OPENAI_API_KEY"):
        parser.exit(1, "Set OPENAI_API_KEY in .env or your environment, or use --demo.\n")

    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if args.agent_mode == "react":
        result = build_react_agent(model).invoke({"input": args.question})
        if args.show_tools:
            for action, observation in result["intermediate_steps"]:
                print(f"Tool call: {action.tool} {action.tool_input}")
                print(f"Tool result ({action.tool}): {observation}")
        print(result["output"])
        return
    agent = build_agent(model)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": args.question}]},
        config={"recursion_limit": 30},
    )
    if args.show_tools:
        for message in result["messages"]:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    print(f"Tool call: {call['name']} {call['args']}")
            elif isinstance(message, ToolMessage):
                print(f"Tool result ({message.name}): {message.content}")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
