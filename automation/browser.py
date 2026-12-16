from typing import Optional
from playwright.sync_api import (
    Browser,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)
from config import settings


class BrowserController:
    """Reusable Playwright browser controller for general web navigation and inspection."""

    def __init__(self, headless: Optional[bool] = None, timeout_ms: Optional[int] = None) -> None:
        self.headless = settings.browser_headless if headless is None else headless
        self.timeout_ms = settings.action_timeout_ms if timeout_ms is None else timeout_ms
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._page: Optional[Page] = None

    def _reset_state(self) -> None:
        for obj, method in (
            (self._browser, "close"),
            (self._playwright, "stop"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._browser = None
        self._playwright = None
        self._page = None

    def open_browser(self) -> str:
        if self._page is not None:
            try:
                if not self._page.is_closed():
                    title = self._page.title()
                    return f"Browser already open. Current URL: {self._page.url} | Title: {title}"
            except Exception:
                self._reset_state()

        self._reset_state()
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless)
        context = self._browser.new_context(viewport={"width": 1280, "height": 800})
        context.set_default_timeout(self.timeout_ms)
        self._page = context.new_page()
        return f"Browser launched (headless={self.headless}). Ready for navigation."

    def _ensure_page(self) -> Page:
        if self._page is None or self._page.is_closed():
            self.open_browser()
        assert self._page is not None
        return self._page

    def goto(self, url: str) -> str:
        page = self._ensure_page()
        target = url if url.startswith(("http://", "https://")) else f"https://{url}"
        try:
            page.goto(target, wait_until="domcontentloaded")
            page.wait_for_timeout(800)
            return f"Navigated to {page.url} | Title: {page.title()}"
        except PlaywrightTimeoutError:
            return f"Navigation timed out for {target}. Current URL: {page.url}"
        except Exception as exc:
            return f"Failed to navigate to {target}: {exc}"

    def click(self, selector_or_text: str) -> str:
        page = self._ensure_page()
        try:
            locator = page.locator(selector_or_text).first
            if locator.count() == 0:
                locator = page.get_by_text(selector_or_text, exact=False).first
            locator.click(timeout=self.timeout_ms)
            page.wait_for_timeout(600)
            return f"Clicked '{selector_or_text}'. Current URL: {page.url} | Title: {page.title()}"
        except Exception as exc:
            return f"Could not click '{selector_or_text}': {exc}"

    def type_text(
        self, selector_or_placeholder: str, text: str, press_enter: bool = False
    ) -> str:
        page = self._ensure_page()
        try:
            locator = page.locator(selector_or_placeholder).first
            if locator.count() == 0:
                locator = page.get_by_placeholder(selector_or_placeholder, exact=False).first
            if locator.count() == 0:
                locator = page.get_by_label(selector_or_placeholder, exact=False).first
            locator.fill(text, timeout=self.timeout_ms)
            if press_enter:
                locator.press("Enter")
                page.wait_for_timeout(800)
            return f"Typed '{text}' into '{selector_or_placeholder}'. Current URL: {page.url}"
        except Exception as exc:
            return f"Could not type into '{selector_or_placeholder}': {exc}"

    def read_page(self, max_chars: Optional[int] = None) -> str:
        page = self._ensure_page()
        limit = settings.max_read_chars if max_chars is None else max_chars
        try:
            body_text = page.inner_text("body")
            cleaned = "\n".join(line.strip() for line in body_text.splitlines() if line.strip())
            snippet = cleaned[:limit]
            truncated = len(cleaned) > limit
            return (
                f"URL: {page.url}\n"
                f"Title: {page.title()}\n"
                f"Truncated: {truncated}\n"
                f"Visible Text:\n{snippet}"
            )
        except Exception as exc:
            return f"Failed to read page content: {exc}"

    def scroll(self, direction: str = "down", amount: int = 700) -> str:
        page = self._ensure_page()
        delta_y = amount if direction.lower() == "down" else -amount
        try:
            page.mouse.wheel(0, delta_y)
            page.wait_for_timeout(400)
            return f"Scrolled {direction} by {amount}px on {page.url}"
        except Exception as exc:
            return f"Failed to scroll {direction}: {exc}"

    def close(self) -> None:
        self._reset_state()


browser_controller = BrowserController()