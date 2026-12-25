"""Verify the text prompt, tool arguments, and scratchpad without a model API."""

import unittest

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from prompts import prompt
from react_agent import TravelReActOutputParser, build_react_agent


class PromptRecorder(BaseCallbackHandler):
    def __init__(self):
        self.prompts = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.prompts.append(messages[0][0].content)


class ReActPromptTest(unittest.TestCase):
    def test_prompt_variables(self):
        self.assertEqual(set(prompt.input_variables),
                         {"tools", "tool_names", "input", "agent_scratchpad"})

    def test_parser_rejects_non_object_arguments(self):
        with self.assertRaises(OutputParserException):
            TravelReActOutputParser().parse('Action: check_budget\nAction Input: "hello"')

    def test_executor_runs_tools_and_returns_observations(self):
        model = GenericFakeChatModel(messages=iter([
            AIMessage(content='Thought: Need hotel cost.\nAction: calculate_hotel_cost\n'
                              'Action Input: {"nightly_rate": 120, "nights": 3}'),
            AIMessage(content='Thought: Need budget comparison.\nAction: check_budget\n'
                              'Action Input: {"costs": [360, 90], "budget": 500}'),
            AIMessage(content='Thought: Ready to answer.\nFinal Answer: Total 450, remaining 50.'),
        ]))
        recorder = PromptRecorder()
        result = build_react_agent(model).invoke(
            {"input": "Can I afford the trip?"}, config={"callbacks": [recorder]}
        )
        steps = result["intermediate_steps"]
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0][1], 360)
        self.assertEqual(steps[1][1]["remaining"], 50)
        self.assertIn("450", result["output"])
        self.assertIn("calculate_hotel_cost", recorder.prompts[0])
        self.assertIn("Can I afford the trip?", recorder.prompts[0])
        self.assertIn("Observation: 360", recorder.prompts[1])
        self.assertIn("Observation:", recorder.prompts[2])


if __name__ == "__main__":
    unittest.main()
