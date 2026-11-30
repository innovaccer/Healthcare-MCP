"""Tests for the opt-in ``summary_in_content`` guardrail summary.

Synthetic data only. Uses a plain ``MCPServer`` plus the in-memory ``Client``;
``scope_for`` is backed by a dict so no ``hmcp.server.hmcp_server`` import is
needed. No network, no fake LLM/deid providers -- deterministic patterns only.

The flag appends ONE human-readable ``TextContent`` as the last content item so
clients that ignore ``_meta`` (e.g. Claude Desktop) can still see what the
guardrails did. It is off by default, so results stay byte-identical.
"""

from __future__ import annotations

from typing import Any, Callable

from mcp.client import Client
from mcp.server.mcpserver import MCPServer

from hmcp.server.guardrails import GuardrailsConfig, GuardrailsExtension
from hmcp.shared.constants import GUARDRAILS_EXTENSION, META_REPORT
from hmcp.shared.guardrails.definition import (
    ActionSpec,
    AppliesTo,
    GuardrailDefinition,
    PatternEvaluatorSpec,
)
from hmcp.shared.guardrails.reference import PHI_IDENTIFIER_TYPES
from hmcp.shared.types import ToolPatientScope

# An obviously fake SSN; the pattern is \d{3}-\d{2}-\d{4}.
FAKE_SSN = "555-010-0199"
SECOND_FAKE_SSN = "555-010-0188"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scope_for() -> Callable[[str], ToolPatientScope]:
    def scope_for(name: str) -> ToolPatientScope:
        return "none"

    return scope_for


def _pattern_definition(
    *,
    gid: str,
    stages: tuple[str, ...] = ("input",),
    action: str = "redact",
    applies_tools: tuple[str, ...] | None = None,
) -> GuardrailDefinition:
    return GuardrailDefinition(
        id=gid,
        version="1.0.0",
        title="test pattern",
        stages=stages,
        applies_to=AppliesTo(tools=applies_tools) if applies_tools else AppliesTo(),
        evaluator=PatternEvaluatorSpec(
            kind="pattern", identifier_types=PHI_IDENTIFIER_TYPES
        ),
        action=ActionSpec(on_finding=action),
    )


def _extension(
    definition: GuardrailDefinition, *, summary: bool
) -> GuardrailsExtension:
    return GuardrailsExtension(
        GuardrailsConfig(
            definitions=[definition],
            mandatory=[definition.id],
            summary_in_content=summary,
        ),
        _scope_for(),
    )


def _report(result: Any) -> list[dict[str, Any]]:
    return result.meta[GUARDRAILS_EXTENSION][META_REPORT]


def _last_text(result: Any) -> str:
    return result.content[-1].text


# ---------------------------------------------------------------------------
# Flag off: byte-identical to the report-only behaviour
# ---------------------------------------------------------------------------


async def test_flag_off_content_is_unchanged() -> None:
    """Off: content is exactly the tool output, with no summary appended."""
    definition = _pattern_definition(gid="com.example.test/phi-off")
    server = MCPServer("t", extensions=[_extension(definition, summary=False)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": "nothing to redact"})

    assert [item.text for item in result.content] == ["ok"]
    assert result.is_error is False
    # The report is still attached -- only the content summary is absent.
    assert _report(result)[0]["verdict"] == "pass"


async def test_flag_off_matches_flag_on_without_the_summary() -> None:
    """Off content == on content minus its last (summary) item, on one tool."""
    definition = _pattern_definition(gid="com.example.test/phi-compare")

    async def run(*, summary: bool) -> Any:
        server = MCPServer("t", extensions=[_extension(definition, summary=summary)])

        @server.tool()
        async def demo(text: str) -> str:
            return "ok"

        async with Client(server) as client:
            return await client.call_tool("demo", {"text": FAKE_SSN})

    off = await run(summary=False)
    on = await run(summary=True)

    assert [item.text for item in off.content] == ["ok"]
    assert [item.text for item in on.content][:-1] == ["ok"]
    assert (
        _last_text(on) == "[HMCP guardrails] phi-compare (input): redacted, 1 item(s)"
    )


# ---------------------------------------------------------------------------
# Flag on: no applicable guardrail appends nothing
# ---------------------------------------------------------------------------


async def test_flag_on_no_applicable_guardrail_appends_no_summary() -> None:
    """An empty report must not append a summary even with the flag on."""
    definition = _pattern_definition(
        gid="com.example.test/phi-other", applies_tools=("other_tool",)
    )
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": f"SSN {FAKE_SSN}"})

    assert [item.text for item in result.content] == ["ok"]
    assert GUARDRAILS_EXTENSION not in (result.meta or {})


# ---------------------------------------------------------------------------
# Flag on: exact summary format
# ---------------------------------------------------------------------------


async def test_flag_on_pass_summary() -> None:
    definition = _pattern_definition(gid="com.example.test/phi-pass")
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": "no identifiers here"})

    assert [item.text for item in result.content] == [
        "ok",
        "[HMCP guardrails] phi-pass (input): pass",
    ]
    assert _report(result)[0]["verdict"] == "pass"
    assert _report(result)[0]["findings"] == 0


async def test_flag_on_redaction_summary_reports_findings() -> None:
    definition = _pattern_definition(gid="com.example.test/phi-redact")
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool(
            "demo", {"text": f"a {FAKE_SSN} b {SECOND_FAKE_SSN}"}
        )

    summary = _last_text(result)
    assert summary == ("[HMCP guardrails] phi-redact (input): redacted, 2 item(s)")
    # The report agrees on the count and the summary carries no matched value.
    assert _report(result)[0]["findings"] == 2
    assert FAKE_SSN not in summary
    assert SECOND_FAKE_SSN not in summary


async def test_flag_on_two_entries_join_with_semicolon() -> None:
    """Two report entries are joined with ``"; "`` in report order."""
    definition = _pattern_definition(
        gid="com.example.test/phi-both", stages=("input", "output")
    )
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        # Echo the (input-redacted) text so the output stage finds nothing.
        return text

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": f"SSN {FAKE_SSN}"})

    assert _report(result)[0]["stage"] == "input"
    assert _report(result)[1]["stage"] == "output"
    assert len(result.content) == 2
    assert FAKE_SSN not in result.content[0].text
    assert _last_text(result) == (
        "[HMCP guardrails] phi-both (input): redacted, 1 item(s); "
        "phi-both (output): pass"
    )


async def test_flag_on_input_stage_block_summary() -> None:
    definition = _pattern_definition(
        gid="com.example.test/phi-input-block", stages=("input",), action="block"
    )
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": f"SSN {FAKE_SSN}"})

    assert result.is_error is True
    assert [item.text for item in result.content] == [
        "Blocked by guardrail com.example.test/phi-input-block",
        "[HMCP guardrails] phi-input-block (input): blocked, 1 item(s)",
    ]
    assert _report(result)[0]["verdict"] == "blocked"


async def test_flag_on_output_stage_block_summary_after_blocked_text() -> None:
    definition = _pattern_definition(
        gid="com.example.test/phi-output-block", stages=("output",), action="block"
    )
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def chart() -> str:
        return f"SSN {FAKE_SSN}"

    async with Client(server) as client:
        result = await client.call_tool("chart", {})

    assert result.is_error is True
    # A string tool result is inspected as content AND structured content, so
    # the one SSN is found twice.
    assert [item.text for item in result.content] == [
        "Blocked by guardrail com.example.test/phi-output-block",
        "[HMCP guardrails] phi-output-block (output): blocked, 2 item(s)",
    ]
    assert _report(result)[0]["verdict"] == "blocked"
    assert _report(result)[0]["stage"] == "output"


async def test_summary_never_contains_the_redacted_value() -> None:
    definition = _pattern_definition(gid="com.example.test/phi-secret")
    server = MCPServer("t", extensions=[_extension(definition, summary=True)])

    @server.tool()
    async def demo(text: str) -> str:
        return "ok"

    async with Client(server) as client:
        result = await client.call_tool("demo", {"text": f"ssn {FAKE_SSN}"})

    summary = _last_text(result)
    assert summary.startswith("[HMCP guardrails] ")
    assert FAKE_SSN not in summary
    assert all(FAKE_SSN not in str(value) for value in _report(result)[0].values())


# ---------------------------------------------------------------------------
# _meta report unchanged by the flag
# ---------------------------------------------------------------------------


async def test_meta_report_unchanged_by_flag() -> None:
    definition = _pattern_definition(gid="com.example.test/phi-meta")

    async def run(*, summary: bool) -> Any:
        server = MCPServer("t", extensions=[_extension(definition, summary=summary)])

        @server.tool()
        async def demo(text: str) -> str:
            return "ok"

        async with Client(server) as client:
            return await client.call_tool("demo", {"text": f"SSN {FAKE_SSN}"})

    off = await run(summary=False)
    on = await run(summary=True)

    def _stable(entry: dict[str, Any]) -> dict[str, Any]:
        # durationMs is a real timing measurement and legitimately varies.
        return {key: value for key, value in entry.items() if key != "durationMs"}

    assert [_stable(entry) for entry in _report(off)] == [
        _stable(entry) for entry in _report(on)
    ]
    assert set(_report(off)[0]) == set(_report(on)[0])
