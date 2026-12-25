# Travel Budget Agent (using LangChain)

A Python agent that estimates trip costs from prices supplied by the user. It can calculate lodging and transport costs, compare the total with a budget, and explain the result.

This personal project uses a text ReAct prompt to connect a chat model with travel calculation tools. It also includes a structured `create_agent` implementation, a local demonstration, and offline checks.

## What's included

| Feature | What it does | Where to look |
| --- | --- | --- |
| ReAct agent | Runs the text prompt and executes tool actions in a loop. | [react_agent.py](react_agent.py) |
| Structured agent | Runs the alternative tool-calling loop with `create_agent`. | [build_agent in agent.py](agent.py) |
| Custom tools | Calculates hotel and transport costs and checks the total against a budget. | [travel_tools.py](travel_tools.py) |
| Tool definitions | Uses `@tool` and typed inputs to describe each calculation to the model. | [travel_tools.py](travel_tools.py) |
| Tool collection | Groups the available tools in `TRAVEL_TOOLS`. | [travel_tools.py](travel_tools.py) |
| Prompt template | Defines the ReAct instructions and the tool, question and scratchpad placeholders. | [prompts.py](prompts.py) |
| Tool results | Shows tool calls and returned values with the `--show-tools` option. | [agent.py](agent.py) |
| Local demonstration | Runs the calculations directly without an API key. | [run_demo in agent.py](agent.py) |
| Offline checks | Checks calculations, input validation and both scripted agent loops. | [tests](tests) |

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

The [ReAct prompt template](prompts.py) instructs the agent to follow this pattern when a calculation is needed.

| Step | What happens in this project |
| --- | --- |
| Thought | The model decides which calculation it needs, such as the hotel cost. |
| Action | The model requests `calculate_hotel_cost` with `nightly_rate=120` and `nights=3`. |
| Observation | LangChain returns the tool result, `360.0`, to the model. |

The model can then request another tool or answer the user. The prompt asks for a brief next-step description in the Thought line and keeps internal reasoning private.

## Agent implementation

The default mode uses LangChain Classic's `create_react_agent` and `AgentExecutor`. The prompt is created with `PromptTemplate.from_template`. The agent fills the tool descriptions and names when it is built, and the executor supplies the question and previous tool steps on each model call.

| Component | Role |
| --- | --- |
| `{tools}` | Tool names, descriptions and argument schemas rendered from `TRAVEL_TOOLS`. |
| `{tool_names}` | A comma-separated list of available tool names. |
| `{input}` | The user's question passed to `invoke`. |
| `{agent_scratchpad}` | Previous actions and tool results, added by the executor as the loop progresses. It starts empty. |

The template in [prompts.py](prompts.py) is connected to the executor in [react_agent.py](react_agent.py). The core calls look like this

```python
executor = build_react_agent(model)
result = executor.invoke({"input": "Can I afford this trip?"})
print(result["output"])
```

The parser reads the action name and JSON arguments from the model's response. The executor runs the tool and adds its observation to the scratchpad. The example question above lacks prices, so the agent should ask for the amounts it needs.

The optional `--agent-mode modern` uses `create_agent` with structured tool-call messages. LangChain recommends this API for production applications. The text ReAct mode makes the prompt and scratchpad visible for this project.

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

Live requests send the question and tool results to the model provider and may incur charges. The `--show-tools` flag prints tool calls and results. To use the structured agent, run

```bash
python agent.py --agent-mode modern --show-tools
```

## Check the project

The checks use a scripted model and run locally without an API key.

```bash
python -m unittest discover -s tests -v
```

## Project scope

The agent calculates costs from supplied prices. It does not search for live fares, convert currencies or make bookings. Use the same currency for all amounts. Hotel rates are per room per night and ticket prices are per traveler. One room and one traveler are the defaults.

## LangChain references

- [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [ReAct agent and required prompt variables](https://reference.langchain.com/python/langchain-classic/agents/react/agent/create_react_agent)
- [Tools and the `@tool` decorator](https://docs.langchain.com/oss/python/langchain/tools)
- [PromptTemplate.from_template](https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate/from_template)
