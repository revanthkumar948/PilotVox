from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from agent.llm import get_tool_enabled_llm
from agent.tools import BROWSER_TOOLS
from automation.browser import browser_controller

SYSTEM_PROMPT = """You are a general-purpose browser assistant.
Use the provided browser tools dynamically to inspect websites, search for information,
navigate pages, and extract accurate details.
Never claim an action succeeded unless the tool output confirms it.
Do not perform purchases, payments, form submissions, or account actions—only inspect and gather information in this prototype."""


def _extract_text(response: AIMessage) -> str:
    if isinstance(response.content, str):
        return response.content
    if isinstance(response.content, list):
        parts = []
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(response.content)


def run_agent() -> None:
    model_with_tools = get_tool_enabled_llm()
    tools_by_name = {t.name: t for t in BROWSER_TOOLS}
    chat_history = [SystemMessage(content=SYSTEM_PROMPT)]

    print("Browser Agent (Blocks 1 & 2) ready. Type 'exit' to quit.\n")
    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            chat_history.append(HumanMessage(content=user_input))

            while True:
                response: AIMessage = model_with_tools.invoke(chat_history)
                chat_history.append(response)

                if not response.tool_calls:
                    print(f"\nAgent: {_extract_text(response)}\n")
                    break

                for call in response.tool_calls:
                    tool_name = call["name"]
                    tool_args = call["args"]
                    print(f"  [Tool] {tool_name}({tool_args})")
                    selected_tool = tools_by_name.get(tool_name)
                    if selected_tool is None:
                        observation = f"Error: Unknown tool '{tool_name}'"
                    else:
                        observation = selected_tool.invoke(tool_args)

                    chat_history.append(
                        ToolMessage(content=str(observation), tool_call_id=call["id"])
                    )
    finally:
        browser_controller.close()
        print("Browser closed cleanly.")


if __name__ == "__main__":
    run_agent()