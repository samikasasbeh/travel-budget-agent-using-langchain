# LangChain Travel Budget Agent

A Python agent that estimates trip costs from prices supplied by the user. It can calculate lodging and transport costs, compare the total with a budget, and explain the result.

The project follows the tool and agent workflow from the LangChain course using the current `create_agent` API. It includes a local demonstration, an optional live model connection, and offline checks.

## What's included

| Feature | What it does | Where to look |
| --- | --- | --- |
| Agent | Connects the chat model, tools and system instructions, then runs the tool loop. | [build_agent in agent.py](agent.py) |
| Custom tools | Calculates hotel and transport costs and checks the total against a budget. | [travel_tools.py](travel_tools.py) |
| Tool definitions | Uses `@tool` and typed inputs to describe each calculation to the model. | [travel_tools.py](travel_tools.py) |
| Tool collection | Groups the available tools in `TRAVEL_TOOLS`. | [travel_tools.py](travel_tools.py) |
| Prompt template | Formats the system instructions with the task before creating the agent. | [prompts.py](prompts.py) |
| Tool results | Shows tool calls and returned values with the `--show-tools` option. | [agent.py](agent.py) |
| Local demonstration | Runs the calculations directly without an API key. | [run_demo in agent.py](agent.py) |
| Offline checks | Checks calculations, input validation and a scripted agent tool loop. | [tests/test_agent.py](tests/test_agent.py) |

## How it works

![The agent calls calculation tools and receives their results before answering the user](docs/agent-workflow.svg)

The user asks a question. The model can request a tool with named arguments. LangChain executes that tool and sends its result back to the model. The model can request another tool or return its answer.

For example, a user can ask whether three hotel nights at €120 each and a €90 return ticket fit a €500 budget. A possible sequence is shown below.

| Tool | Arguments | Result |
| --- | --- | --- |
| `calculate_hotel_cost` | `nightly_rate=120, nights=3` | `360.0` |
| `calculate_transport_cost` | `ticket_price=90` | `90.0` |
| `check_budget` | `costs=[360, 90], budget=500` | Total 450, remaining 50, within budget |

The final answer can say that the trip costs €450 and leaves €50. The model chooses which tools to call and their order. The local demo runs the same calculations in a fixed order.

### Thought, action, observation

The [system prompt template](prompts.py) instructs the agent to follow this pattern when a calculation is needed.

| Step | What happens in this project |
| --- | --- |
| Thought | The model decides which calculation it needs, such as the hotel cost. |
| Action | The model requests `calculate_hotel_cost` with `nightly_rate=120` and `nights=3`. |
| Observation | LangChain returns the tool result, `360.0`, to the model. |

The model can then request another tool or answer the user. With `create_agent`, actions and observations are carried in tool call and tool result messages. The prompt asks the model to keep its internal reasoning private.

## How this relates to the course screenshots

The course shows a text based ReAct prompt with `create_react_agent` and `AgentExecutor`. This project uses LangChain's current tool calling agent. The model receives tool definitions and returns tool calls as structured messages.

| Course component | In this project |
| --- | --- |
| `{tools}` and `{tool_names}` | LangChain supplies the tool schemas from `TRAVEL_TOOLS`. |
| `{input}` | The question is passed as a user message to `agent.invoke`. |
| `{agent_scratchpad}` | The agent's message history carries tool calls and results through the loop. |
| `PromptTemplate.from_template` | [prompts.py](prompts.py) formats the task into the system instructions. |
| `create_react_agent` and `AgentExecutor` | [create_agent](https://reference.langchain.com/python/langchain/agents/factory/create_agent) builds the model and tool loop. |

The core setup in [agent.py](agent.py) uses the formatted instructions and the tool collection.

```python
agent = create_agent(
    model=model,
    tools=TRAVEL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Can I afford this trip?"}]
})
print(result["messages"][-1].content)
```

The example question above lacks prices, so the agent should ask for the amounts it needs.

## Run locally

Use Python 3.11 or newer. From the repository directory, create an environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the local calculation demo without a model key.

```bash
python agent.py --demo
```

The demo prints

```text
Local tool demonstration
Hotel cost: 360.00
Transport cost: 90.00
Total: 450.00
Budget: 500.00
Remaining: 50.00
Within budget: True
```

## Run with a model

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` to your own key. You can also set `OPENAI_MODEL` to a model available to your account that supports tool calling. Keep your key out of Git.

```bash
cp .env.example .env
python agent.py --show-tools
python agent.py --question "Can I afford 4 nights at 95 euros each and a 45 euro ticket with a 500 euro budget?" --show-tools
```

Live requests send the question and tool results to the model provider and may incur charges. The `--show-tools` flag prints the calls and results returned in the agent messages.

## Check the project

The checks use a scripted model and run locally without an API key.

```bash
python -m unittest discover -s tests -v
```

## Project scope

The agent calculates costs from supplied prices. It does not search for live fares, convert currencies or make bookings. Use the same currency for all amounts. Hotel rates are per room per night and ticket prices are per traveler. One room and one traveler are the defaults.

## LangChain references

- [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [Tools and the `@tool` decorator](https://docs.langchain.com/oss/python/langchain/tools)
- [PromptTemplate.from_template](https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate/from_template)
- [ReAct prompt API used in the course](https://reference.langchain.com/python/langchain-classic/agents/react/agent/create_react_agent)
