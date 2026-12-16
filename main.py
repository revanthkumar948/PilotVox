import uuid
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agent.graph import build_browser_graph, extract_latest_agent_reply
from automation.browser import browser_controller
from database.storage import get_sqlite_checkpointer
from langchain_google_genai.chat_models import GoogleRateLimitError


def run_agent() -> None:
    checkpointer, conn = get_sqlite_checkpointer()
    app = build_browser_graph(checkpointer=checkpointer)
    thread_id = "default_session"

    print("PilotVox (Block 3: LangGraph + SQLite) ready.")
    print("Commands: 'exit' to quit | '/new' to start a fresh conversation thread.\n")

    try:
        while True:
            user_input = input(f"[{thread_id}] You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            if user_input.lower() == "/new":
                thread_id = f"session_{uuid.uuid4().hex[:8]}"
                print(f"Started new thread: {thread_id}\n")
                continue

            config = {"configurable": {"thread_id": thread_id}}
            existing_snapshot = app.get_state(config)
            prior_goal = (
                existing_snapshot.values.get("current_goal", "")
                if existing_snapshot and existing_snapshot.values
                else ""
            )

            seen_msg_count = (
                len(existing_snapshot.values.get("messages", []))
                if existing_snapshot and existing_snapshot.values
                else 0
            )

            # Stream updates so you see tool executions live
            try:
                for event in app.stream(
                    {
                        "messages": [HumanMessage(content=user_input)],
                        "current_goal": prior_goal or user_input,
                    },
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, node_update in event.items():
                        if node_name == "tools":
                            for m in node_update.get("messages", []):
                                if isinstance(m, ToolMessage):
                                    print(f"  [Tool Result] {m.name} -> {str(m.content)[:140].replace(chr(10), ' ')}")
                        elif node_name == "planner":
                            for m in node_update.get("messages", []):
                                if isinstance(m, AIMessage) and m.tool_calls:
                                    for call in m.tool_calls:
                                        print(f"  [Planner -> Tool] {call['name']}({call['args']})")
            except GoogleRateLimitError as exc:
                print(f"\n[Quota Limit] {exc}\n")
                continue

            final_snapshot = app.get_state(config)
            if final_snapshot and final_snapshot.values:
                new_msgs = final_snapshot.values.get("messages", [])[seen_msg_count:]
                _ = new_msgs  # kept for clarity
                reply = extract_latest_agent_reply(final_snapshot.values)
                print(f"\nAgent: {reply}\n")
    finally:
        browser_controller.close()
        conn.close()
        print("Browser and SQLite connection closed cleanly.")


if __name__ == "__main__":
    run_agent()