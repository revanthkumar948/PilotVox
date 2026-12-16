from langchain_google_genai import ChatGoogleGenerativeAI
from agent.tools import BROWSER_TOOLS
from config import settings


def get_tool_enabled_llm():
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file before running.")

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
    )
    return llm.bind_tools(BROWSER_TOOLS)