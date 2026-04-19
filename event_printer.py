"""Pretty-print Copilot SDK session events to the terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchmark_logger import BenchmarkLogger

# ── ANSI colour constants ─────────────────────────────────────────────
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

_turn_counter = 0

# Optional benchmark logger — set via set_benchmark_logger() to
# automatically accumulate token usage from assistant.usage events.
_benchmark_logger: BenchmarkLogger | None = None


def set_benchmark_logger(logger: BenchmarkLogger | None) -> None:
    """Attach a BenchmarkLogger to receive token counts from usage events."""
    global _benchmark_logger
    _benchmark_logger = logger


def _truncate(text: str, max_len: int = 500) -> str:
    """Truncate *text* for display, appending an ellipsis if clipped."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "…"


def _fmt_args(arguments) -> str:
    """Format tool arguments for display, truncating large values."""
    if arguments is None:
        return ""
    if isinstance(arguments, dict):
        parts = []
        for k, v in arguments.items():
            v_str = str(v)
            parts.append(f"{k}={_truncate(v_str, 120)}")
        return ", ".join(parts)
    return _truncate(str(arguments), 300)


def print_event(event) -> None:
    """Print a Copilot SDK session event to the terminal.

    Handles: message streaming, tool planning, tool execution,
    reasoning/thinking, turn boundaries, usage stats, and session
    lifecycle (compaction, truncation).
    """
    global _turn_counter
    t = event.type.value

    # ── Streaming assistant text ──
    if t == "assistant.message_delta":
        delta = event.data.delta_content or ""
        print(delta, end="", flush=True)

    elif t == "assistant.message":
        print()  # newline after streamed message

        # Show planned tool calls (if any)
        tool_requests = getattr(event.data, "tool_requests", None)
        if tool_requests:
            for tr in tool_requests:
                intent = ""
                if tr.intention_summary:
                    intent = f"  # {tr.intention_summary}"
                print(
                    f"  {CYAN}⚙ {tr.name}({_fmt_args(tr.arguments)})"
                    f"{DIM}{intent}{RESET}"
                )

    # ── Reasoning / thinking (extended-thinking models) ──
    elif t == "assistant.reasoning_delta":
        delta = event.data.delta_content or ""
        print(f"{DIM}{delta}{RESET}", end="", flush=True)

    elif t == "assistant.reasoning":
        text = getattr(event.data, "reasoning_text", None)
        if text:
            print(f"\n{DIM}[Reasoning] {_truncate(text, 800)}{RESET}")
        else:
            print()  # close the streaming line

    # ── Turn boundaries ──
    elif t == "assistant.turn_start":
        _turn_counter += 1
        print(f"\n{BOLD}{'─' * 60}{RESET}")
        print(f"{BOLD}  Turn {_turn_counter}{RESET}")
        print(f"{BOLD}{'─' * 60}{RESET}")

    elif t == "assistant.turn_end":
        pass  # turn_start is enough; avoid clutter

    # ── Tool execution lifecycle ──
    elif t == "tool.execution_start":
        name = getattr(event.data, "tool_name", "?")
        print(f"  {CYAN}▶ Executing: {name}{RESET}")

    elif t == "tool.execution_complete":
        name = getattr(event.data, "tool_name", "?")
        result = getattr(event.data, "result", None)
        if result and result.content:
            snippet = _truncate(result.content, 500)
            print(f"  {GREEN}✓ {name} → {snippet}{RESET}")
        else:
            print(f"  {GREEN}✓ {name} (done){RESET}")

    elif t == "tool.execution_partial_result":
        partial = getattr(event.data, "partial_output", "")
        if partial:
            print(f"  {DIM}… {_truncate(partial, 200)}{RESET}", flush=True)

    # ── Usage stats ──
    elif t == "assistant.usage":
        inp = getattr(event.data, "input_tokens", None)
        out = getattr(event.data, "output_tokens", None)
        model = getattr(event.data, "model", None)
        parts = []
        if model:
            parts.append(f"model={model}")
        if inp is not None:
            parts.append(f"in={int(inp)}")
        if out is not None:
            parts.append(f"out={int(out)}")
        cache_read = getattr(event.data, "cache_read_tokens", None)
        if cache_read is not None and cache_read > 0:
            parts.append(f"cache_read={int(cache_read)}")
        if parts:
            print(f"  {DIM}[usage] {', '.join(parts)}{RESET}")

        # Feed token counts to the benchmark logger if attached
        if _benchmark_logger is not None:
            _benchmark_logger.log_usage(
                tokens_sent=int(inp) if inp is not None else 0,
                tokens_received=int(out) if out is not None else 0,
            )

    # ── Session lifecycle ──
    elif t == "session.compaction_start":
        print(f"\n  {YELLOW}⚠ Context compaction starting…{RESET}")

    elif t == "session.compaction_complete":
        pre = getattr(event.data, "pre_compaction_tokens", "?")
        post = getattr(event.data, "post_compaction_tokens", "?")
        print(
            f"  {YELLOW}⚠ Compaction done: {pre} → {post} tokens{RESET}\n"
        )

    elif t == "session.truncation":
        print(f"  {YELLOW}⚠ Session truncated{RESET}")

    # ── Intent ──
    elif t == "assistant.intent":
        intent = getattr(event.data, "intent", None)
        if intent:
            print(f"  {DIM}[intent] {_truncate(str(intent), 300)}{RESET}")
