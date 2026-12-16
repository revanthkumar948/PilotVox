from typing import Annotated, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from agent.llm import get_tool_enabled_llm
from agent.tools import BROWSER_TOOLS

SYSTEM_PROMPT = """You are PilotVox, a general-purpose browser assistant.
Use the provided browser tools dynamically across any website to search, navigate, click, type, scroll, and read page content.
For web searches, always use `search_web` (DuckDuckGo)—do not navigate directly to `google.com/search` URLs.
Maintain context from earlier turns in this thread (such as previously found items, selections, or open pages) when handling follow-up commands.
Never claim a browser action or website state change succeeded unless the tool output confirms it.
Do not complete purchases, payments, form submissions, or account actions—inspect, compare, and report accurately."""

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    current_goal: str
    last_observation: str


def _extract_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        parts: list[str] = []
        for block in message.content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(message.content)


def build_browser_graph(checkpointer: BaseCheckpointSaver):
    llm_with_tools = get_tool_enabled_llm()
    tool_node = ToolNode(BROWSER_TOOLS)

    def planner_node(state: AgentState) -> dict:
        messages = state.get("messages", [])
        last_obs = state.get("last_observation", "")

        # Look at the newest tool message if one just ran
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                last_obs = str(msg.content)[:600]
                break

        has_system = any(isinstance(m, SystemMessage) for m in messages)
        invoke_messages = messages if has_system else [SystemMessage(content=SYSTEM_PROMPT), *messages]

        response: AIMessage = llm_with_tools.invoke(invoke_messages)
        return {
            "messages": [response],
            "last_observation": last_obs,
        }

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("planner", planner_node)
    graph_builder.add_node("tools", tool_node)

    graph_builder.add_edge(START, "planner")
    graph_builder.add_conditional_edges(
        "planner",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )
    graph_builder.add_edge("tools", "planner")

    return graph_builder.compile(checkpointer=checkpointer)


def extract_latest_agent_reply(state_values: dict) -> str:
    messages: list[BaseMessage] = state_values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return _extract_text(msg)
    return ""