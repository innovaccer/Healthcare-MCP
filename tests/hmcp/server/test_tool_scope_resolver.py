"""Public tool-scope resolver and the ``stamp_patient_scope`` helper.

Synthetic tool names only. Uses the real in-memory ``Client`` (no mocks of the
SDK): a proxy-like ``HMCPServer`` subclass that overrides ``call_tool`` /
``list_tools`` and never calls ``add_tool``, so the only way a forwarded tool
gets a non-default scope is through ``tool_scope_resolver``.
"""

from __future__ import annotations

import logging
from typing import Any

import mcp.types as types
import pytest
from mcp.client import Client
from mcp.shared.exceptions import MCPError

from hmcp.server import HMCPServer, stamp_patient_scope
from hmcp.server.patient_context import PatientContextConfig
from hmcp.server.patient_context.policy import AccessDecision
from hmcp.shared.constants import META_SCOPE, PATIENT_CONTEXT_EXTENSION
from hmcp.shared.errors import HMCPErrorCode

_LOGGER = "hmcp.server.hmcp_server"
_PROXIED = "proxied_srv1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _RecordingPolicy:
    """Permissive policy that records the population tools it was asked about."""

    def __init__(self) -> None:
        self.population_calls: list[str] = []

    async def authorize_open(self, *, principal, token, patient, purpose_of_use):
        return AccessDecision(allowed=True, reason="ok")

    async def authorize_population(self, *, principal, token, tool_name):
        self.population_calls.append(tool_name)
        return AccessDecision(allowed=True, reason="ok")


class _ProxyLike(HMCPServer):
    """A gateway-style server: forwards tools, registers none.

    ``list_tools`` stamps each forwarded tool with the same scope the server
    would enforce, exactly as a real proxy should, so advertised == enforced.
    """

    def __init__(
        self,
        name: str,
        *,
        forwarded_tools: tuple[str, ...] = (_PROXIED,),
        **kwargs: Any,
    ) -> None:
        self._forwarded_tools = tuple(forwarded_tools)
        super().__init__(name, **kwargs)

    async def call_tool(self, name, arguments, context=None):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"REACHED:{name}")]
        )

    async def list_tools(self):
        return [
            stamp_patient_scope(
                types.Tool(name=name, inputSchema={"type": "object"}),
                self.resolve_tool_scope(name),
            )
            for name in self._forwarded_tools
        ]


def _config(
    *,
    default_tool_scope: str = "patient",
    policy: Any | None = None,
) -> PatientContextConfig:
    return PatientContextConfig(
        allow_unauthenticated=True,
        default_tool_scope=default_tool_scope,
        policy=policy if policy is not None else _RecordingPolicy(),
    )


# ---------------------------------------------------------------------------
# resolve_tool_scope / _scope_for
# ---------------------------------------------------------------------------


def test_scope_for_aliases_resolve_tool_scope() -> None:
    server = HMCPServer(
        "t", patient_context=PatientContextConfig(default_tool_scope="none")
    )
    assert server.resolve_tool_scope("missing") == "none"
    assert server._scope_for("missing") == server.resolve_tool_scope("missing")


def test_resolver_without_patient_context_rejected() -> None:
    with pytest.raises(ValueError) as excinfo:
        HMCPServer("t", tool_scope_resolver=lambda name: "none")
    assert "patient_context" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Resolver driving enforcement through the real interceptor
# ---------------------------------------------------------------------------


async def test_resolver_none_scope_call_reaches_override() -> None:
    server = _ProxyLike(
        "probe",
        patient_context=_config(),
        tool_scope_resolver=lambda name: "none",
    )
    async with Client(server) as client:
        result = await client.call_tool(_PROXIED, {})
    assert result.content[0].text == f"REACHED:{_PROXIED}"


async def test_resolver_patient_scope_requires_context() -> None:
    server = _ProxyLike(
        "probe",
        patient_context=_config(),
        tool_scope_resolver=lambda name: "patient",
    )
    async with Client(server) as client:
        with pytest.raises(MCPError) as excinfo:
            await client.call_tool(_PROXIED, {})
    assert excinfo.value.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)


async def test_resolver_returning_none_falls_back_to_config_default() -> None:
    # The config default is "none" (not the patient fallback): a resolver that
    # declines to decide must let the call through, proving the config default
    # was used rather than the hard-coded "patient".
    server = _ProxyLike(
        "probe",
        patient_context=_config(default_tool_scope="none"),
        tool_scope_resolver=lambda name: None,
    )
    assert server.resolve_tool_scope(_PROXIED) == "none"
    async with Client(server) as client:
        result = await client.call_tool(_PROXIED, {})
    assert result.content[0].text == f"REACHED:{_PROXIED}"


async def test_registered_tool_scope_beats_resolver() -> None:
    server = HMCPServer(
        "t",
        patient_context=_config(),
        tool_scope_resolver=lambda name: "patient",
    )

    async def plain() -> str:
        return "plain-ran"

    server.add_tool(plain, patient_scope="none")
    assert server.resolve_tool_scope("plain") == "none"

    async with Client(server) as client:
        result = await client.call_tool("plain", {})
    assert result.content[0].text == "plain-ran"


async def test_invalid_resolver_scope_fails_closed_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = _ProxyLike(
        "probe",
        patient_context=_config(),
        tool_scope_resolver=lambda name: "bogus",  # type: ignore[return-value]
    )
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        async with Client(server) as client:
            with pytest.raises(MCPError) as excinfo:
                await client.call_tool(_PROXIED, {})
    assert excinfo.value.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)
    assert any("invalid scope" in r.getMessage() for r in caplog.records)
    assert any(_PROXIED in r.getMessage() for r in caplog.records)
    # The bad value must not leak through as a usable scope.
    assert server.resolve_tool_scope(_PROXIED) == "patient"


async def test_raising_resolver_fails_closed_even_when_default_is_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A resolver that raises must fail closed to "patient", NOT fall through to
    # the "none" config default (which would let the call run).
    def _boom(name: str) -> str:
        raise RuntimeError("boom")

    server = _ProxyLike(
        "probe",
        patient_context=_config(default_tool_scope="none"),
        tool_scope_resolver=_boom,
    )
    assert server.resolve_tool_scope(_PROXIED) == "patient"
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        async with Client(server) as client:
            with pytest.raises(MCPError) as excinfo:
                await client.call_tool(_PROXIED, {})
    assert excinfo.value.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)


async def test_non_string_resolver_scope_fails_closed_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A value whose __eq__ raises (or is otherwise not a str) must not escape
    # as an internal error: it fails closed to "patient".
    server = _ProxyLike(
        "probe",
        patient_context=_config(default_tool_scope="none"),
        tool_scope_resolver=lambda name: object(),  # type: ignore[return-value]
    )
    assert server.resolve_tool_scope(_PROXIED) == "patient"
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        async with Client(server) as client:
            with pytest.raises(MCPError) as excinfo:
                await client.call_tool(_PROXIED, {})
    assert excinfo.value.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)
    assert any("invalid scope" in r.getMessage() for r in caplog.records)


async def test_raising_resolver_fails_closed_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _boom(name: str) -> str:
        raise RuntimeError("details-that-must-not-be-logged")

    server = _ProxyLike("probe", patient_context=_config(), tool_scope_resolver=_boom)
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        async with Client(server) as client:
            with pytest.raises(MCPError) as excinfo:
                await client.call_tool(_PROXIED, {})
    assert excinfo.value.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)
    # The exception message is never logged (it may carry PHI).
    assert not any(
        "details-that-must-not-be-logged" in r.getMessage() for r in caplog.records
    )


async def test_population_resolver_calls_authorize_population() -> None:
    policy = _RecordingPolicy()
    server = _ProxyLike(
        "probe",
        patient_context=_config(policy=policy),
        tool_scope_resolver=lambda name: "population",
    )
    async with Client(server) as client:
        result = await client.call_tool(_PROXIED, {})
    assert result.content[0].text == f"REACHED:{_PROXIED}"
    assert policy.population_calls == [_PROXIED]


async def test_advertised_scope_equals_enforced_scope() -> None:
    scopes = {
        "srv_none": "none",
        "srv_patient": "patient",
        "srv_population": "population",
    }
    server = _ProxyLike(
        "probe",
        patient_context=_config(default_tool_scope="none"),
        tool_scope_resolver=lambda name: scopes.get(name),
        forwarded_tools=tuple(scopes),
    )
    async with Client(server) as client:
        tools = await client.list_tools()
    advertised = {
        tool.name: (tool.meta or {}).get(PATIENT_CONTEXT_EXTENSION, {}).get(META_SCOPE)
        for tool in tools.tools
    }
    for name, scope in scopes.items():
        assert advertised[name] == scope
        # advertised == enforced
        assert advertised[name] == server.resolve_tool_scope(name)


# ---------------------------------------------------------------------------
# stamp_patient_scope
# ---------------------------------------------------------------------------


def test_stamp_patient_scope_preserves_meta_and_does_not_mutate() -> None:
    original = types.Tool(
        name="forwarded",
        inputSchema={"type": "object"},
        _meta={
            "other": {"nested": 1},
            PATIENT_CONTEXT_EXTENSION: {"keep": "yes"},
        },
    )

    stamped = stamp_patient_scope(original, "population")

    # A copy, not the input.
    assert stamped is not original
    # The input is untouched.
    assert original.meta == {
        "other": {"nested": 1},
        PATIENT_CONTEXT_EXTENSION: {"keep": "yes"},
    }
    # Other top-level _meta keys are preserved.
    assert stamped.meta is not None
    assert stamped.meta["other"] == {"nested": 1}
    # Other nested keys are preserved, the scope is written.
    assert stamped.meta[PATIENT_CONTEXT_EXTENSION] == {
        "keep": "yes",
        META_SCOPE: "population",
    }
    # Other tool fields are preserved.
    assert stamped.name == "forwarded"
    assert stamped.input_schema == {"type": "object"}


def test_stamp_patient_scope_rejects_invalid_scope() -> None:
    tool = types.Tool(name="forwarded", inputSchema={"type": "object"})
    with pytest.raises(ValueError):
        stamp_patient_scope(tool, "bogus")  # type: ignore[arg-type]
