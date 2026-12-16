from urllib.parse import quote_plus
from langchain_core.tools import tool
from automation.browser import browser_controller


@tool
def open_browser() -> str:
    """Open the browser session so websites can be loaded and inspected."""
    return browser_controller.open_browser()


@tool
def open_url(url: str) -> str:
    """Navigate to a specific website URL and return the resulting URL and page title."""
    return browser_controller.goto(url)


@tool
def search_web(query: str) -> str:
    """Search the web for a query and return the search results page summary."""
    search_url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    nav_status = browser_controller.goto(search_url)
    page_summary = browser_controller.read_page(max_chars=2500)
    return f"{nav_status}\n\n{page_summary}"


@tool
def click_element(target: str) -> str:
    """Click a button, link, or element matching a CSS selector or visible text."""
    return browser_controller.click(target)


@tool
def type_in_element(target: str, text: str, press_enter: bool = False) -> str:
    """Type text into an input field matching a CSS selector, placeholder, or label."""
    return browser_controller.type_text(target, text, press_enter=press_enter)


@tool
def read_page(max_chars: int = 4000) -> str:
    """Read the visible text, current URL, and title of the active webpage."""
    return browser_controller.read_page(max_chars=max_chars)


@tool
def scroll_page(direction: str = "down", amount: int = 700) -> str:
    """Scroll the active webpage up or down to reveal more content."""
    return browser_controller.scroll(direction=direction, amount=amount)


BROWSER_TOOLS = [
    open_browser,
    open_url,
    search_web,
    click_element,
    type_in_element,
    read_page,
    scroll_page,
]