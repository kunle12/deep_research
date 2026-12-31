"""browser tool — Playwright MCP async client.

P8: real implementation. Spawns an MCP stdio subprocess via
`npx -y @playwright/mcp@latest` (configurable in `config.browser`), opens a
`ClientSession`, and bridges a curated subset of the Playwright MCP tools
(`browser_navigate`, `browser_snapshot`, `browser_click`, `browser_evaluate`)
into our `ToolRegistry`.

Design choices:

1. **Lazy connection.** Spawning a chromium-backed MCP server is expensive
   (~1-3s warm-up). Many research runs won't need the browser at all (Tavily
   + fetch_page get most content). So the MCP subprocess is spawned on the
   first `browser_navigate` / `browser_snapshot` / etc. call, not at
   `register()` time.

2. **Graceful degradation.** Subprocess spawn failures, missing `npx`,
   initial-connection timeouts, and MCP call errors all return a clean
   `ToolResult(error=...)` with a README-pointing hint. The downstream
   `fetch_page` already detects browser errors and falls back to raw HTML,
   so a broken browser does not break a research run.
3. **Curated tool subset.** @playwright/mcp@latest exposes 24 tools. We
   expose 5 to keep the LLM's tool-schema context small: navigate, snapshot,
   click, evaluate, plus take_screenshot (used by the library's image-fallback
   archiving). The other 19 (file_upload, drop, fill_form, press_key, type,
   hover, drag, select_option, tabs, console_messages, network_request, etc.)
   are uninteresting for read-only research and would waste context tokens.

4. **Teardown.** The MCP subprocess is killed in `_MCPClientCtx.close()`.
   The agent calls `reg._browser_close()` from its `_ToolsCtx.__aexit__`
   so the chromium process is reaped when the research run ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from typing import Any

from deep_research.config import AgentTopConfig
from deep_research.llm.tool_loop import ToolRegistry, ToolResult
from deep_research.state import BLOCKED_PREFIX, Citation, ToolName
from deep_research.tools.fetch_page import detect_challenge_vendor
from deep_research.tools.url_policy import URLPolicyError, validate_public_url

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas (LLM-facing)
# ---------------------------------------------------------------------------


NAVIGATE_SCHEMA = {
    "type": "function",
    "description": (
        "Open a URL in a headless browser (Playwright MCP, --headless). "
        "Useful for JS-heavy pages where fetch_page returns little "
        "content. Returns the page's accessibility snapshot summary."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute URL to navigate to"},
        },
        "required": ["url"],
    },
}


SNAPSHOT_SCHEMA = {
    "type": "function",
    "description": (
        "Capture an accessibility-tree snapshot of the current page. "
        "The page must have been opened by browser_navigate first."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}


CLICK_SCHEMA = {
    "type": "function",
    "description": (
        "Click an element on the current page. `target` is an element "
        "reference from browser_snapshot's accessibility tree."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "Element reference from the snapshot",
            },
            "element": {
                "type": "string",
                "description": "Human-readable element description",
            },
        },
        "required": ["target"],
    },
}


EVALUATE_SCHEMA = {
    "type": "function",
    "description": (
        "Evaluate a JavaScript expression on the current page and return "
        "the result as text. Use sparingly; prefer browser_navigate + "
        "browser_snapshot for content extraction. Use only when the "
        "page exposes JS hooks not in the DOM."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "function": {
                "type": "string",
                "description": "JavaScript function body to evaluate",
            },
        },
        "required": ["function"],
    },
}


SCREENSHOT_SCHEMA = {
    "type": "function",
    "description": (
        "Take a screenshot of the current page. The page must have "
        "been opened by browser_navigate first. Returns the screenshot as a "
        "base64-encoded PNG string."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}


# ---------------------------------------------------------------------------
# MCP client lifecycle
# ---------------------------------------------------------------------------


# Hard timeout for the initial MCP session.initialize() call. If the MCP
# server takes longer than this to come up, we assume it's broken (rare on a
# warm box; common on first npx fetch). 30s is generous; the @playwright/mcp
# warm-up is typically 1-3s.
_INIT_TIMEOUT_S = 30.0


class _MCPClientCtx:
    """Async context-managed wrapper around stdio_client + ClientSession.

    Use:
        async with _MCPClientCtx(params) as mcp:
            result = await mcp.call("browser_navigate", {"url": "..."})
    """

    def __init__(self, command: str, args: list[str]) -> None:
        self._command = command
        self._args = list(args)
        self._stack: contextlib.AsyncExitStack | None = None
        self._session: Any | None = None

    async def __aenter__(self) -> _MCPClientCtx:
        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        self._stack = contextlib.AsyncExitStack()
        params = StdioServerParameters(command=self._command, args=self._args)
        try:
            transport = await self._stack.enter_async_context(stdio_client(params))
            read, write = transport
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=_INIT_TIMEOUT_S)
            self._session = session
        except FileNotFoundError as e:
            await self._stack.aclose()
            self._stack = None
            self._session = None
            raise _MCPStartupError(
                f"failed to spawn MCP subprocess: {type(e).__name__}: {e}. "
                f"Command was: {self._command} {self._args!r}. "
                "Is `npx` / Node.js installed? See README."
            ) from e
        except OSError as e:
            await self._stack.aclose()
            self._stack = None
            self._session = None
            raise _MCPStartupError(
                f"OS error spawning MCP subprocess: {type(e).__name__}: {e}. "
                "See README's browser setup section."
            ) from e
        except TimeoutError as e:
            await self._stack.aclose()
            self._stack = None
            self._session = None
            raise _MCPStartupError(
                f"Playwright MCP server did not initialize within {_INIT_TIMEOUT_S:.0f}s. "
                "Verify `npx -y @playwright/mcp@latest` works on your host "
                "(first run downloads chromium; subsequent runs are faster)."
            ) from e
        except Exception as e:
            await self._stack.aclose()
            self._stack = None
            self._session = None
            raise _MCPStartupError(f"MCP initialize() failed: {type(e).__name__}: {e}") from e

        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            try:
                await self._stack.aclose()
            except Exception as e:
                logger.debug("MCP teardown raised: %s: %s", type(e).__name__, e)
            self._stack = None
        self._session = None

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a remote MCP tool. Returns the CallToolResult from the session."""
        if self._session is None:
            raise RuntimeError("MCP session not initialized")
        return await self._session.call_tool(name, arguments)


class _MCPStartupError(RuntimeError):
    """Raised when we cannot bring up the MCP subprocess / session."""


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


async def register(reg: ToolRegistry, config: AgentTopConfig) -> None:
    """Register the curated Playwright browser tools.

    The MCP connection is established lazily on the first call. After that,
    the same session reuses across all calls until the agent tears down via
    `reg._browser_close()`.
    """
    cfg = config.browser
    command = cfg.mcp_command
    args = list(cfg.mcp_args)
    blocked = [o.strip() for o in cfg.blocked_origins if o.strip()]
    if blocked and "--blocked-origins" not in args:
        args.extend(["--blocked-origins", ";".join(blocked)])

    # Hold the MCP client in a single-slot list so the local closures can
    # mutate it without `nonlocal` declarations.
    mcp_holder: list[_MCPClientCtx | None] = [None]
    startup_error: list[str] = []
    # Serializes lazy MCP spawn: the tool loop batches tool calls, so two
    # concurrent browser calls could otherwise each spawn a subprocess and
    # orphan one of them.
    _mcp_spawn_lock = asyncio.Lock()

    async def _ensure_mcp() -> _MCPClientCtx | None:
        if mcp_holder[0] is not None:
            return mcp_holder[0]
        if startup_error:
            # If we already failed once, do not retry within a single run.
            # (A subsequent run will get a fresh register() call.)
            return None

        async with _mcp_spawn_lock:
            # Re-check after acquiring: another caller may have spawned
            # (or failed) while we waited.
            if mcp_holder[0] is not None:
                return mcp_holder[0]
            if startup_error:
                return None

            # Pre-flight: is the npx command even on PATH? Otherwise the spawn
            # failure will be unwind-friendly.
            if not shutil.which(command):
                msg = (
                    f"`{command}` not found on PATH. The browser tool requires "
                    "Node.js + npx. See README's browser setup section."
                )
                startup_error.append(msg)
                logger.warning("browser tool: %s", msg)
                return None

            try:
                mcp = _MCPClientCtx(command, args)
                await mcp.__aenter__()
            except _MCPStartupError as e:
                startup_error.append(str(e))
                logger.warning("browser tool disabled: %s", e)
                # _MCPClientCtx.__aenter__ already cleaned up its partial state.
                return None
            mcp_holder[0] = mcp
            return mcp

    async def _invoke(mcp_name: str, arguments: dict[str, Any]) -> ToolResult:
        mcp = await _ensure_mcp()
        if mcp is None:
            err = (
                startup_error[0]
                if startup_error
                else ("browser tool unavailable (no MCP connection)")
            )
            return ToolResult(content="", error=err)
        try:
            result = await mcp.call(mcp_name, arguments)
        except Exception as e:
            logger.warning("MCP tool %s raised: %s: %s", mcp_name, type(e).__name__, e)
            return ToolResult(
                content="",
                error=f"MCP call {mcp_name} failed: {type(e).__name__}: {e}",
            )
        return _mcp_result_to_tool_result(result, mcp_name, arguments)

    async def _navigate(url: str, **_: Any) -> ToolResult:
        if not cfg.allow_navigation:
            return ToolResult(
                content="",
                error=(
                    "browser navigation is disabled by default "
                    "(browser.allow_navigation=false); enable only for trusted "
                    "network deployments"
                ),
            )
        if not url or not url.startswith(("http://", "https://")):
            return ToolResult(content="", error=f"invalid url: {url!r}")
        try:
            await validate_public_url(url)
        except URLPolicyError as e:
            return ToolResult(content="", error=f"URL_POLICY: {e}")
        result = await _invoke("browser_navigate", {"url": url})
        if result.error:
            return result
        vendor = detect_challenge_vendor(result.content or "")
        if vendor is not None:
            # The rendered page is a bot challenge (Cloudflare etc.), not the
            # article. Surface a structured BLOCKED verdict so callers skip the
            # source instead of parsing the challenge or trying to circumvent it.
            return ToolResult(
                content="",
                error=f"{BLOCKED_PREFIX}bot_detection:{vendor} (browser challenge)",
            )
        # Attach a Citation so downstream know where this content came from.
        # fetch_page's low-yield fallback relies on this for provenance.
        cit = Citation(
            url=url,
            title=_title_from_content(result.content) or url,
            snippet=result.content[:200] if result.content else "",
            source_type="html",
            confidence_score=0.6,
            discovered_by=ToolName.browser,
        )
        # Avoid overwriting citations the MCP might have surfaced (none today
        # but the type signature allows it).
        result.citations = result.citations or [cit]
        return result

    async def _snapshot(**_: Any) -> ToolResult:
        return await _invoke("browser_snapshot", {})

    async def _click(target: str, element: str = "", **_: Any) -> ToolResult:
        args: dict[str, Any] = {"target": target}
        if element:
            args["element"] = element
        return await _invoke("browser_click", args)

    async def _evaluate(function: str, **_: Any) -> ToolResult:
        return await _invoke("browser_evaluate", {"function": function})

    async def _screenshot(**_: Any) -> ToolResult:
        # Unlike the other tools, take_screenshot returns an ImageContent
        # (base64 PNG) which `_mcp_result_to_tool_result` deliberately drops.
        # Extract the image data here and surface it as the tool's content so
        # the library's image-fallback archiving can persist it.
        mcp = await _ensure_mcp()
        if mcp is None:
            err = (
                startup_error[0]
                if startup_error
                else ("browser tool unavailable (no MCP connection)")
            )
            return ToolResult(content="", error=err)
        try:
            result = await mcp.call("browser_take_screenshot", {})
        except Exception as e:
            logger.warning(
                "MCP tool browser_take_screenshot raised: %s: %s",
                type(e).__name__,
                e,
            )
            return ToolResult(
                content="",
                error=f"MCP call browser_take_screenshot failed: {type(e).__name__}: {e}",
            )
        if getattr(result, "isError", False):
            return ToolResult(content="", error="browser_take_screenshot returned isError")
        data = ""
        mime = ""
        for item in getattr(result, "content", None) or []:
            if getattr(item, "type", None) == "image":
                data = getattr(item, "data", "") or ""
                mime = getattr(item, "mimeType", "") or ""
                break
        if not data:
            return ToolResult(
                content="",
                error="browser_take_screenshot returned no image data",
            )
        logger.debug("browser screenshot captured (%s, %d b64 chars)", mime, len(data))
        return ToolResult(content=data, citations=[])

    reg.register("browser_navigate", _navigate, NAVIGATE_SCHEMA)
    reg.register("browser_snapshot", _snapshot, SNAPSHOT_SCHEMA)
    reg.register("browser_click", _click, CLICK_SCHEMA)
    reg.register("browser_evaluate", _evaluate, EVALUATE_SCHEMA)
    reg.register("browser_take_screenshot", _screenshot, SCREENSHOT_SCHEMA)

    async def _close() -> None:
        mcp = mcp_holder[0]
        if mcp is not None:
            mcp_holder[0] = None
            try:
                await mcp.__aexit__(None, None, None)
            except Exception as e:
                logger.debug("browser MCP close raised: %s: %s", type(e).__name__, e)

    # Register the close hook on the registry so ToolRegistry.close() tears
    # down the MCP subprocess when the agent finishes.
    reg.add_close_hook(_close)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mcp_result_to_tool_result(
    mcp_result: Any,
    mcp_name: str,
    arguments: dict[str, Any],
) -> ToolResult:
    """Translate a `mcp.types.CallToolResult` into our `ToolResult`.

    MCP `content` is a list of `TextContent` / `ImageContent` / `AudioContent` /
    `EmbeddedResource`. We only surface text content; binary content gets counted
    but not extracted (binary content isn't useful in plain-text research; it'd
    have to be saved as a separate file and we don't support that today).
    If `isError` is set, the content is the server-side error message.
    """
    is_error = bool(getattr(mcp_result, "isError", False))
    content_items = getattr(mcp_result, "content", None) or []
    text_parts: list[str] = []
    binary_count = 0
    for item in content_items:
        # mcp.types.TextContent has a `type` field == "text" and a `text` field
        item_type = getattr(item, "type", None)
        if item_type == "text":
            text_parts.append(getattr(item, "text", ""))
        else:
            binary_count += 1
    body = "\n".join(text_parts)
    if binary_count:
        body += f"\n({binary_count} non-text content item(s) omitted)"
    if is_error:
        return ToolResult(
            content=body,
            error=f"browser_{mcp_name.removeprefix('browser_')} returned isError: {body[:500]}",
        )
    return ToolResult(content=body, citations=[])


def _title_from_content(content: str) -> str:
    """Best-effort: extract a title from an MCP browser tool output.

    `@playwright/mcp` versions vary the format. We try, in order:

    1. `- Page Title: <title>` line (newer `browser_navigate`/`browser_snapshot`
       outputs wrap the actual snapshot in a file reference and include a
       metadata block with this line).
    2. `- heading "<title>" [ref=...]` line (inlined accessibility snapshots).
    3. `# <title>` heading line (older snapshot inline format).
    """
    if not content:
        return ""
    # 1. `- Page Title: <title>` (newer MCP wrap format)
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("- Page Title:"):
            after = stripped[len("- Page Title:") :].strip()
            if after:
                return after
    # 2. `- heading "<title>" [ref=...]` (inlined a11y tree)
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("- heading "):
            after = stripped[len("- heading ") :]
            if after.startswith('"'):
                end = after.find('"', 1)
                if end > 0:
                    return after[1:end]
            # Fallback: take everything up to " [ref="
            ref = after.find(" [ref=")
            if ref > 0:
                return after[:ref].strip(' "')
    # 3. `# <title>` heading (older inlined snapshot)
    for line in content.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            return stripped[2:].strip()
    return ""


__all__ = ["register"]
