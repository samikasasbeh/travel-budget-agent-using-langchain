"""Text ReAct execution with JSON arguments for multi-argument travel tools."""

import json
import re

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.agents.agent import AgentOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.exceptions import OutputParserException
from langchain_core.tools.render import render_text_description_and_args

from prompts import prompt
from travel_tools import TRAVEL_TOOLS


class TravelReActOutputParser(AgentOutputParser):
    """Read the action and JSON arguments, or the final answer, from model text."""

    def parse(self, text: str) -> AgentAction | AgentFinish:
        final = re.search(r"^Final Answer:\s*(.*)", text, re.MULTILINE | re.DOTALL)
        if final:
            return AgentFinish(return_values={"output": final.group(1).strip()}, log=text)

        action = re.search(r"^Action:\s*([^\n]+)", text, re.MULTILINE)
        action_input = re.search(r"^Action Input:\s*(.*)", text, re.MULTILINE | re.DOTALL)
        if action and action_input:
            try:
                arguments = json.loads(action_input.group(1).strip())
                if isinstance(arguments, dict):
                    return AgentAction(
                        tool=action.group(1).strip(), tool_input=arguments, log=text
                    )
            except json.JSONDecodeError:
                pass
        raise OutputParserException(
            "Expected Action and a JSON object in Action Input, or Final Answer.",
            llm_output=text,
        )


def build_react_agent(model) -> AgentExecutor:
    """Fill tool descriptions and names, then run the ReAct prompt in an executor."""
    agent = create_react_agent(
        llm=model,
        tools=TRAVEL_TOOLS,
        prompt=prompt,
        output_parser=TravelReActOutputParser(),
        tools_renderer=render_text_description_and_args,
    )
    return AgentExecutor(
        agent=agent,
        tools=TRAVEL_TOOLS,
        max_iterations=12,
        handle_parsing_errors="Use Action and JSON Action Input, or Final Answer.",
        return_intermediate_steps=True,
    )
