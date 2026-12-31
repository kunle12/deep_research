"""Async tool-calling loop — raw, no LangChain.

Implements:
1. A tool registry: `name -> async_callable(**kwargs) -> ToolResult`
2. A run loop: dispatches tool calls requested by the LLM, concurrently
   via `asyncio.gather`, up to `max_turns`.
3. Context management: when total tokens exceed 75% of `max_context_tokens`,
   older turns are summarised into a single compressed message to stay
   within the model's context window.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, Protocol

from deep_research.llm.tokens import count_message_tokens
from deep_research.state import Citation

logger = logging.getLogger(__name__)

_DEFAULT_TOOL_TIMEOUT_S: float = 120.0

# Hard cap on tool-result content length (chars) before it enters the message
# history. Prevents a single large tool result (e.g. full PDF text extraction)
# from blowing the context window in one shot.
_MAX_TOOL_RESULT_CHARS: int = 12000
# Model-facing schemas omit these tools; model callers cannot invoke them.
# Internal maintenance/test callers can use call_internal.
_MODEL_HIDDEN_TOOLS: set[str] = {"browser_evaluate"}


class ToolResult:
    """Standard return shape for tool calls.

    - `content` becomes the string the LLM sees in the tool role message.
    - `citations` are absorbed by the agent's state.
    """

    def __init__(
        self,
        content: str,
        citations: list[Citation] | None = None,
        error: str | None = None,
        *,
        raw_html: str | None = None,
        pdf_path: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> None:
        self.content = content
        self.citations = citations or []
        self.error = error
        # Optional provenance carried out-of-band so archival can use the
        # original bytes (raw HTML / local PDF) instead of extracted text.
        # These are never serialized into the LLM's tool message.
        self.raw_html = raw_html
        self.pdf_path = pdf_path
        # Out-of-band snapshot identifier assigned by SourceTrackingRegistry.
        self.source_id = source_id
        self.document_id = document_id

    def to_json(self, max_chars: int = _MAX_TOOL_RESULT_CHARS) -> str:
        # The OpenAI tool-message role expects a string content; we send JSON.
        content = self.content
        if max_chars > 0 and len(content) > max_chars:
            # Head + tail truncation preserves the opening context and the
            # conclusions/figures that often sit at the end of a long page.
            head = max(1, (max_chars * 2) // 3)
            tail = max(1, max_chars - head)
            omitted = len(content) - head - tail
            content = (
                content[:head]
                + f"\n\n[... {omitted} chars omitted to fit the tool-result budget ...]\n\n"
                + content[-tail:]
            )
        payload: dict[str, Any] = {"content": content}
        if self.error:
            payload["error"] = self.error
        return json.dumps(payload, ensure_ascii=False)


class ToolFunc(Protocol):
    def __call__(self, **kwargs: Any) -> Awaitable[ToolResult]: ...


class ToolRegistry:
    """Async registry of named tools + their JSON schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolFunc] = {}
        self._schemas: list[dict] = []
        self._semaphore: asyncio.Semaphore | None = None  # set by agent
        self.writer: Any | None = None  # optional LibraryWriter for tool-side archival
        self._close_hooks: list = []  # async callables to run during close()
        # Per-tool-call hard-kill timeout. Prevents a single slow tool
        # (e.g. fetch_page on a hung server, browser_navigate on a JS-heavy
        # page) from monopolising the researcher's overall time budget.
        # Override via `set_tool_timeout()`; default is conservative.
        self._tool_timeout_s: float = _DEFAULT_TOOL_TIMEOUT_S
        # Managed PDF roots and document IDs. Paths from models are accepted
        # only when canonical and contained in one of these configured roots.
        self._document_roots: list[Path] = []
        self._documents: dict[str, str] = {}

    def set_tool_timeout(self, seconds: float) -> None:
        """Override the per-tool-call hard timeout. Use `float("inf")` to disable."""
        self._tool_timeout_s = seconds

    def set_document_roots(self, roots: list[str | Path]) -> None:
        resolved: list[Path] = []
        for root in roots:
            try:
                p = Path(root).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            if p not in resolved:
                resolved.append(p)
        self._document_roots = resolved

    def validate_document_path(self, path: str | Path) -> Path:
        """Resolve a trusted/system path and require containment + PDF magic."""
        try:
            p = Path(path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"PDF file not found: {path}") from exc
        if not any(p.is_relative_to(root) for root in self._document_roots):
            raise ValueError("PDF path is outside allowed document roots")
        if not p.is_file():
            raise ValueError(f"PDF file not found: {path}")
        return p

    def register_document(self, path: str | Path) -> str:
        p = self.validate_document_path(path)
        digest = hashlib.sha256(str(p).encode()).hexdigest()[:20]
        document_id = f"doc_{digest}"
        self._documents[document_id] = str(p)
        return document_id

    def resolve_document(self, document_id: str) -> Path:
        raw = self._documents.get(document_id or "")
        if not raw:
            raise ValueError("unknown document_id for this run")
        return self.validate_document_path(raw)

    async def close(self) -> None:
        """Close any async resources held by tools (e.g., browser MCP)."""
        for hook in self._close_hooks:
            try:
                await hook()
            except Exception as e:
                logger.debug("tool close hook raised: %s: %s", type(e).__name__, e)

    def add_close_hook(self, hook) -> None:
        """Register an async callable to run during close()."""
        self._close_hooks.append(hook)

    def register(
        self,
        name: str,
        func: ToolFunc,
        schema: dict,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        # OpenAI API expects `type` at top level and `function` wrapper
        # containing `name`, `description`, `parameters`.
        wrapped = {
            "type": "function",
            "function": {
                "name": name,
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {}),
            },
        }
        self._tools[name] = func
        self._schemas.append(wrapped)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self) -> list[dict]:
        return [
            s
            for s in self._schemas
            if s.get("function", {}).get("name") not in _MODEL_HIDDEN_TOOLS
        ]

    def set_concurrency(self, n: int) -> None:
        self._semaphore = asyncio.Semaphore(n)

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        func = self._tools.get(name)
        if func is None:
            return ToolResult(content="", error=f"unknown tool: {name}")
        if name in _MODEL_HIDDEN_TOOLS:
            return ToolResult(content="", error=f"tool {name} is not available to model callers")

        # Run under the registry-wide semaphore if configured
        async def _run() -> ToolResult:
            try:
                return await func(**arguments)
            except Exception as e:
                logger.exception("tool %s raised", name)
                return ToolResult(content="", error=f"{type(e).__name__}: {e}")
            except BaseException:
                # Re-raise KeyboardInterrupt, SystemExit, CancelledError
                # so they propagate up and are not swallowed.
                raise

        async def _guarded() -> ToolResult:
            # Inner timeout protects a single tool call from infinite hangs.
            # We use asyncio.wait_for instead of asyncio.timeout because
            # wait_for actually cancels the inner task when the deadline
            # passes, preventing orphaned tool calls from consuming
            # resources indefinitely.
            if self._tool_timeout_s == float("inf"):
                return await _run()
            try:
                return await asyncio.wait_for(
                    _run(),
                    timeout=self._tool_timeout_s,
                )
            except TimeoutError:
                logger.warning(
                    "tool %s exceeded per-call timeout %.1fs",
                    name,
                    self._tool_timeout_s,
                )
                return ToolResult(
                    content="",
                    error=f"tool {name} timed out after {self._tool_timeout_s:.1f}s",
                )

        return await self._run_guarded(name, arguments, acquire_semaphore=True)

    async def call_internal(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a tool call WITHOUT acquiring the registry-wide semaphore.

        Tools that internally invoke other tools (e.g. ``fetch_page`` calling
        ``pdf_extract_text`` / ``browser_navigate``) must use this so a batch
        that saturates ``max_concurrent_tools`` does not self-deadlock: the
        outer call already holds a semaphore permit, and re-acquiring the same
        non-reentrant semaphore would block every nested call until the
        per-tool timeout fires. The per-call timeout still applies.
        """
        return await self._run_guarded(name, arguments, acquire_semaphore=False)

    async def call_callable(
        self,
        name: str,
        func: ToolFunc,
        arguments: dict[str, Any],
        *,
        acquire_semaphore: bool = False,
    ) -> ToolResult:
        """Run a scoped/extra callable with the registry's same timeout guard."""
        return await self._run_guarded_callable(
            name, func, arguments, acquire_semaphore=acquire_semaphore
        )

    async def _run_guarded(
        self, name: str, arguments: dict[str, Any], *, acquire_semaphore: bool
    ) -> ToolResult:
        func = self._tools.get(name)
        if func is None:
            return ToolResult(content="", error=f"unknown tool: {name}")
        return await self._run_guarded_callable(
            name, func, arguments, acquire_semaphore=acquire_semaphore
        )

    async def _run_guarded_callable(
        self,
        name: str,
        func: ToolFunc,
        arguments: dict[str, Any],
        *,
        acquire_semaphore: bool,
    ) -> ToolResult:
        # Run under the registry-wide semaphore if configured
        async def _run() -> ToolResult:
            try:
                return await func(**arguments)
            except Exception as e:
                logger.exception("tool %s raised", name)
                return ToolResult(content="", error=f"{type(e).__name__}: {e}")
            except BaseException:
                # Re-raise KeyboardInterrupt, SystemExit, CancelledError
                # so they propagate up and are not swallowed.
                raise

        async def _guarded() -> ToolResult:
            # Inner timeout protects a single tool call from infinite hangs.
            # We use asyncio.wait_for instead of asyncio.timeout because
            # wait_for actually cancels the inner task when the deadline
            # passes, preventing orphaned tool calls from consuming
            # resources indefinitely.
            if self._tool_timeout_s == float("inf"):
                return await _run()
            try:
                return await asyncio.wait_for(
                    _run(),
                    timeout=self._tool_timeout_s,
                )
            except TimeoutError:
                logger.warning(
                    "tool %s exceeded per-call timeout %.1fs",
                    name,
                    self._tool_timeout_s,
                )
                return ToolResult(
                    content="",
                    error=f"tool {name} timed out after {self._tool_timeout_s:.1f}s",
                )

        async def _with_slot() -> ToolResult:
            if acquire_semaphore and self._semaphore is not None:
                async with self._semaphore:
                    return await _run()
            return await _run()

        # ONE absolute deadline covers queue wait, the call, retries, and
        # nested work. A caller that waited on the semaphore does not receive a
        # fresh timeout after admission.
        if self._tool_timeout_s == float("inf"):
            return await _with_slot()
        try:
            return await asyncio.wait_for(_with_slot(), timeout=self._tool_timeout_s)
        except TimeoutError:
            logger.warning(
                "tool %s exceeded per-call timeout %.1fs", name, self._tool_timeout_s
            )
            return ToolResult(
                content="",
                error=f"tool {name} timed out after {self._tool_timeout_s:.1f}s",
            )


class ScopedToolRegistry:
    """Wraps a parent ToolRegistry, adding per-scope tools.

    Used by the researcher to inject the `refine` tool without mutating
    the shared registry (which would raise on duplicate registration
    when multiple researchers run in parallel).
    """

    def __init__(self, parent: ToolRegistry) -> None:
        self._parent = parent
        self._extra_tools: dict[str, ToolFunc] = {}
        self._extra_schemas: list[dict] = []

    def register(self, name: str, func: ToolFunc, schema: dict) -> None:
        wrapped = {
            "type": "function",
            "function": {
                "name": name,
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {}),
            },
        }
        self._extra_tools[name] = func
        self._extra_schemas.append(wrapped)

    def names(self) -> list[str]:
        return self._parent.names() + list(self._extra_tools)

    def schemas(self) -> list[dict]:
        return self._parent.schemas() + self._extra_schemas

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name in self._extra_tools:
            try:
                return await self._parent.call_callable(
                    name,
                    self._extra_tools[name],
                    arguments,
                    acquire_semaphore=False,
                )
            except Exception as e:
                logger.exception("scoped tool %s raised", name)
                return ToolResult(content="", error=f"{type(e).__name__}: {e}")
        return await self._parent.call(name, arguments)

    def validate_document_path(self, path: str | Path) -> Path:
        return self._parent.validate_document_path(path)

    def register_document(self, path: str | Path) -> str:
        return self._parent.register_document(path)

    def resolve_document(self, document_id: str) -> Path:
        return self._parent.resolve_document(document_id)


# ---------------------------------------------------------------------------
# Context management helpers
# ---------------------------------------------------------------------------


_MAX_SUMMARY_INPUT_CHARS: int = 60000


async def _summarize_turns(
    client,
    model: str,
    messages_to_summarize: list[dict],
    max_summary_tokens: int = 2048,
) -> str:
    """Ask the LLM to compress a sequence of conversation turns into a short
    summary paragraph that preserves all key findings, evidence, and sources.

    Individual message contents are truncated so the summarisation request
    itself cannot exceed the model's context window.
    """
    parts: list[str] = []
    budget = _MAX_SUMMARY_INPUT_CHARS
    for m in messages_to_summarize:
        if not isinstance(m, dict):
            continue
        content = m.get("content", "(no text)") or "(no text)"
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") for block in content if isinstance(block, dict)
            )
        if len(content) > 4000:
            content = content[:4000] + " [...truncated]"
        parts.append(f"--- {m.get('role', '?')} ---\n{content}")
        budget -= len(parts[-1])
        if budget <= 0:
            parts.append("[... remaining turns omitted for length]")
            break

    summary_messages = [
        {
            "role": "system",
            "content": (
                "You are a conversation summariser. Condense the following "
                "research conversation turns into a single concise paragraph "
                "that preserves every important finding, citation URL, "
                "source title, and data point. Omit tool-call mechanics; "
                "keep only the substance."
            ),
        },
        {
            "role": "user",
            "content": "Summarise the following conversation turns:\n\n" + "\n\n".join(parts),
        },
    ]
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=summary_messages,
            max_tokens=max_summary_tokens,
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        logger.warning("context summarization failed: %s — keeping original messages", e)
        return ""


async def _maybe_summarise(
    client,
    messages: list[dict],
    model: str,
    max_context_tokens: int,
) -> list[dict]:
    """If total token usage exceeds 75 % of *max_context_tokens*, compress
    older turns into a single summary message injected as a 'user' role.

    The system message (index 0) is always preserved as-is. The *last 3*
    conversational exchanges (assistant + tool messages) are kept intact.
    Everything before that is summarised.
    """
    if max_context_tokens <= 0:
        return messages
    total = count_message_tokens(messages, model)
    threshold = int(max_context_tokens * 0.75)
    if total <= threshold:
        return messages  # no summarization needed

    logger.info(
        "context %.1f%% of %d — summarising older turns",
        total / max_context_tokens * 100,
        max_context_tokens,
    )

    # Find boundaries:
    #   [system, user, assistant, tool, assistant, tool, ...]
    # Keep system, then keep last 3 exchanges, summarise the rest.
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    body = messages[len(system) :]

    # Walk backwards collecting up to 3 exchanges. An "exchange" is an
    # assistant (or user) message plus *every tool message that follows it*
    # — a tool message responds to the tool_calls of the assistant directly
    # before it, so it must always be kept together with that assistant for
    # the message list to remain valid for the API. Walking backwards, we
    # skip trailing tool messages (they belong to the nearest preceding
    # assistant) and, when we hit an assistant/user message, scan forward to
    # gather all of its tool responses.
    kept: list[dict] = []
    i = len(body) - 1
    exchange_count = 0
    while i >= 0 and exchange_count < 3:
        # Standalone tool messages belong to the assistant that precedes
        # them; skip until we reach that assistant.
        if body[i]["role"] == "tool":
            i -= 1
            continue
        # body[i] is an assistant or user message — this starts an exchange.
        # The exchange extends forward to include every following tool
        # message (they respond to this assistant's tool_calls).
        start = i
        end = i + 1
        while end < len(body) and body[end]["role"] == "tool":
            end += 1
        # Insert this exchange block at the front of kept
        kept[0:0] = body[start:end]
        exchange_count += 1
        i = start - 1

    to_summarise = body[: len(body) - len(kept)]
    if not to_summarise:
        return messages

    summary_text = await _summarize_turns(client, model, to_summarise)
    if not summary_text:
        # Summarisation failed — keep original messages unchanged
        return messages

    # Rebuild: system + summary (user) + kept messages
    rebuilt = list(system)
    rebuilt.append(
        {
            "role": "user",
            "content": (
                "[EARLIER RESEARCH SUMMARY]\n"
                + summary_text
                + "\n\n(Continue research using the full conversation below.)"
            ),
        }
    )
    rebuilt.extend(kept)
    return rebuilt


async def run_with_tools(
    client,  # openai.AsyncOpenAI
    messages: list[dict],
    tools: ToolRegistry,
    model: str,
    max_turns: int = 10,
    extra: dict | None = None,
    max_context_tokens: int = 131072,
) -> tuple[list[dict], list[Citation]]:
    """Run a chat-completions loop, dispatching any tool calls in parallel.

    *max_context_tokens* — maximum model context window; when total tokens
    reach 75 % of this value, older turns are summarised into a single
    compressed message.

    Returns the final message list (including assistant + tool messages)
    and the union of all citations surfaced by tool calls.
    """
    citations: list[Citation] = []
    messages = list(messages)
    extra = extra or {}

    # Apply context management before the first turn too, in case the
    # initial system + user prompt already fills a large portion of the
    # context window.
    messages = await _maybe_summarise(client, messages, model, max_context_tokens)

    for _turn in range(max_turns):
        turn_t0 = time.monotonic()
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools.schemas() or None,
            **extra,
        )
        msg = resp.choices[0].message
        llm_ms = (time.monotonic() - turn_t0) * 1000.0

        # Append assistant message — must be reconstructed as a dict
        # to preserve tool_calls for subsequent rounds.
        assistant_record: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_record["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_record)

        if not msg.tool_calls:
            logger.debug(
                "tool_loop turn %d/%d: llm=%.0fms; no tool calls — finishing",
                _turn + 1,
                max_turns,
                llm_ms,
            )
            return messages, citations

        # Dispatch all tool_calls concurrently via asyncio.gather.
        tasks = []
        for tc in msg.tool_calls:
            name = tc.function.name
            parse_error: str | None = None
            args: Any = None
            try:
                args = json.loads(tc.function.arguments or "{}")
            except (json.JSONDecodeError, TypeError) as exc:
                parse_error = f"invalid JSON arguments: {exc}"
                logger.warning("tool %s: malformed JSON arguments: %r", name, tc.function.arguments)
            if not isinstance(args, dict):
                parse_error = "tool arguments must be a JSON object"
                logger.warning("tool %s: arguments are not a dict: %r", name, type(args).__name__)

            async def _invalid(error: str = parse_error or "invalid arguments") -> ToolResult:
                return ToolResult(content="", error=error)

            coro = _invalid() if parse_error else tools.call(name, args)
            tasks.append((tc, args if isinstance(args, dict) else {}, coro))

        if tasks:
            tool_t0 = time.monotonic()
            results = await asyncio.gather(*[t[2] for t in tasks])
            tool_ms = (time.monotonic() - tool_t0) * 1000.0
            tool_names = ", ".join(t[0].function.name for t in tasks)
            logger.info(
                "tool_loop turn %d/%d: llm=%.0fms tools=%.0fms (%d call(s): %s)",
                _turn + 1,
                max_turns,
                llm_ms,
                tool_ms,
                len(tasks),
                tool_names,
            )
        else:
            results = []

        for (tc, _args, _), result in zip(tasks, results):
            citations.extend(result.citations)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result.to_json(),
                }
            )

        # Check context after tool results are appended
        messages = await _maybe_summarise(client, messages, model, max_context_tokens)

    logger.warning("tool loop exceeded max_turns=%d", max_turns)
    return messages, citations


__all__ = ["ScopedToolRegistry", "ToolFunc", "ToolRegistry", "ToolResult", "run_with_tools"]
