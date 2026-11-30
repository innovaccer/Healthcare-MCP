"""Tests for token-bound patient context (HMCP 0.2.0, piece A2).

When a patient-scoped tool call carries no context handle but the caller's
access token names a patient, the extension opens (or reuses) a context through
the normal open path and binds it for the call. Synthetic values only.
"""

from __future__ import annotations

import asyncio
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx2
import mcp.types as types
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from hmcp.server.patient_context.audit import AuditEvent
from hmcp.server.patient_context.extension import (
    PatientContextConfig,
    PatientContextExtension,
    PatientContextIdParams,
    PatientContextOpenParams,
    TokenBinding,
)
from hmcp.server.patient_context.policy import SmartLaunchPolicy
from hmcp.server.patient_context.store import InMemoryContextStore
from hmcp.shared.constants import (
    CONTEXT_ID_PREFIX,
    META_CONTEXT_ID,
    METHOD_PATIENT_CONTEXT_CLOSE,
    METHOD_PATIENT_CONTEXT_OPEN,
    PATIENT_CONTEXT_EXTENSION,
)
from hmcp.shared.errors import HMCPErrorCode
from hmcp.shared.types import (
    ContextStatus,
    PatientContext,
    PatientRef,
    Principal,
    current_patient_context,
)

PATIENT_REF = "Patient/test-0001"
PATIENT_REF_B = "Patient/test-0002"

BASE = "http://127.0.0.1:8000"
AUTH = AuthSettings(
    issuer_url="https://auth.example.com",
    resource_server_url=f"{BASE}/mcp",
    validate_token_resource=True,
)

SCOPES = {"get_meds": "patient", "plain_tool": "none"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


class RecordingAuditSink:
    """In-memory AuditSink that keeps every emitted event."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    async def emit(self, event: AuditEvent) -> None:
        self.events.append(event)


class Verifier:
    """AccessToken verifier backed by an explicit token table."""

    def __init__(self, tokens: dict[str, AccessToken]) -> None:
        self._tokens = tokens

    async def verify_token(self, token: str) -> AccessToken | None:
        return self._tokens.get(token)


class YieldingFindStore:
    """Delegates to an in-memory store, yielding once inside ``find``.

    The yield forces two concurrent first token-bound calls to interleave
    between their reuse scan and the store put, so the per-key lock is the only
    thing that can keep them from opening two contexts. Without it the test
    would be vacuous: the shipped store, policy and audit sink never yield
    between ``find`` and ``put``.
    """

    def __init__(self, inner: InMemoryContextStore) -> None:
        self._inner = inner

    async def put(self, ctx: PatientContext) -> None:
        await self._inner.put(ctx)

    async def get(self, context_id: str) -> PatientContext | None:
        return await self._inner.get(context_id)

    async def set_status(
        self, context_id: str, status: ContextStatus
    ) -> PatientContext | None:
        return await self._inner.set_status(context_id, status)

    async def find(self, **kwargs: Any) -> list[PatientContext]:
        result = await self._inner.find(**kwargs)
        # Yield after the read so a concurrent caller also observes the
        # pre-open state, which is what makes the lock load-bearing.
        await asyncio.sleep(0)
        return result

    async def purge_expired(self, now: datetime) -> int:
        return await self._inner.purge_expired(now)


def make_token(
    name: str,
    *,
    claims: dict[str, Any] | None = None,
    expires_at: int | None = None,
    client_id: str = "app-1",
    subject: str = "user-a",
) -> AccessToken:
    return AccessToken(
        token=name,
        client_id=client_id,
        scopes=["patient/*.rs"],
        subject=subject,
        resource=f"{BASE}/mcp",
        expires_at=expires_at,
        claims={"iss": "https://auth.example.com", **(claims or {})},
    )


class OpenResult(BaseModel):
    model_config = {"extra": "allow"}

    contextId: str
    status: str
    expiresAt: str


class CloseResult(BaseModel):
    model_config = {"extra": "allow"}

    contextId: str
    status: str


def build_http_server(
    *,
    store: InMemoryContextStore,
    tokens: dict[str, AccessToken],
    token_binding: TokenBinding | None = None,
    audit: RecordingAuditSink | None = None,
    policy: Any | None = None,
    ttl: int = 3600,
):
    config = PatientContextConfig(
        store=store,
        policy=policy or SmartLaunchPolicy(),
        audit=audit or RecordingAuditSink(),
        context_ttl_seconds=ttl,
        allow_unauthenticated=False,
        token_binding=token_binding,
    )
    extension = PatientContextExtension(
        config, scope_for=lambda name: SCOPES.get(name, "none")
    )
    server = MCPServer(
        "t",
        token_verifier=Verifier(tokens),
        auth=AUTH,
        extensions=[extension],
    )
    called = {"get_meds": 0}

    @server.tool()
    async def get_meds() -> str:
        called["get_meds"] += 1
        context = current_patient_context()
        return context.context_id if context else "none"

    @server.tool()
    async def plain_tool() -> str:
        return "plain"

    return server, extension, config, called


async def _http_run(app, token: str, fn):
    headers = {"Authorization": f"Bearer {token}"}
    http_client = httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url=BASE, headers=headers
    )
    async with Client(
        streamable_http_client(f"{BASE}/mcp", http_client=http_client)
    ) as client:
        return await fn(client)


async def _call_meds(client: Client) -> str:
    result = await client.call_tool("get_meds", {})
    return result.content[0].text


async def _open(client: Client, reference: str, purpose: str = "TREAT") -> OpenResult:
    params = PatientContextOpenParams(
        patient=PatientRef(reference=reference), purpose_of_use=purpose
    )
    request = types.Request[PatientContextOpenParams, str](
        method=METHOD_PATIENT_CONTEXT_OPEN, params=params
    )
    return await client.session.send_request(request, OpenResult)


async def _close(client: Client, context_id: str) -> CloseResult:
    params = PatientContextIdParams(context_id=context_id)
    request = types.Request[PatientContextIdParams, str](
        method=METHOD_PATIENT_CONTEXT_CLOSE, params=params
    )
    return await client.session.send_request(request, CloseResult)


def ctx_meta(context_id: str) -> dict[str, Any]:
    return {PATIENT_CONTEXT_EXTENSION: {META_CONTEXT_ID: context_id}}


async def inject_context(
    store: Any,
    *,
    reference: str,
    principal: Principal,
    purpose: str = "TREAT",
    status: ContextStatus = ContextStatus.ACTIVE,
    expires_at: datetime | None = None,
) -> PatientContext:
    now = datetime.now(timezone.utc)
    context = PatientContext(
        context_id=CONTEXT_ID_PREFIX + secrets.token_urlsafe(32),
        patient=PatientRef(reference=reference),
        purpose_of_use=purpose,
        principal=principal,
        status=status,
        created_at=now,
        expires_at=expires_at or now + timedelta(seconds=3600),
    )
    await store.put(context)
    return context


def _open_events(audit: RecordingAuditSink) -> list[AuditEvent]:
    return [e for e in audit.events if e.action == "patient_context.open"]


# --------------------------------------------------------------------------- #
# (1) and (2): fall back to the existing -31001 path
# --------------------------------------------------------------------------- #


async def test_no_token_binding_with_patient_claim_still_requires_handle() -> None:
    store = InMemoryContextStore()
    tokens = {"tok": make_token("tok", claims={"patient": "test-0001"})}
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=None
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(c.call_tool("get_meds", {})),
        )
    assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)
    assert await store.find(patient_reference=PATIENT_REF) == []


async def test_token_binding_without_patient_claim_requires_handle() -> None:
    store = InMemoryContextStore()
    tokens = {"tok": make_token("tok", claims={})}
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(c.call_tool("get_meds", {})),
        )
    assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_REQUIRED)


# --------------------------------------------------------------------------- #
# (3): open then reuse the same context id
# --------------------------------------------------------------------------- #


async def test_patient_claim_opens_then_reuses_context() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), audit=audit
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        first = await _http_run(app, "tok", _call_meds)
        second = await _http_run(app, "tok", _call_meds)

    assert first != "none"
    assert first == second

    contexts = await store.find(patient_reference=PATIENT_REF)
    assert len(contexts) == 1
    assert contexts[0].context_id == first
    assert contexts[0].purpose_of_use == "TREAT"

    opened = [
        e
        for e in _open_events(audit)
        if e.outcome == "success" and e.reason == "token_bound"
    ]
    assert len(opened) == 1


# --------------------------------------------------------------------------- #
# (4): policy deny
# --------------------------------------------------------------------------- #


async def test_policy_deny_denies_and_tool_never_runs() -> None:
    store = InMemoryContextStore()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    # TREAT is not in the allowed set, so authorize_open denies.
    server, _ext, _config, called = build_http_server(
        store=store,
        tokens=tokens,
        token_binding=TokenBinding(),
        policy=SmartLaunchPolicy(allowed_purposes=frozenset({"HPAYMT"})),
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(c.call_tool("get_meds", {})),
        )

    assert error.code == int(HMCPErrorCode.PATIENT_NOT_AUTHORIZED)
    assert called["get_meds"] == 0
    assert await store.find(patient_reference=PATIENT_REF) == []


# --------------------------------------------------------------------------- #
# (5): bad claim shapes, missing purpose, default purpose
# --------------------------------------------------------------------------- #


async def test_bad_patient_claim_shape_denies() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {"tok": make_token("tok", claims={"patient": "bad id!"})}
    server, _ext, _config, called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), audit=audit
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(c.call_tool("get_meds", {})),
        )

    assert error.code == int(HMCPErrorCode.PATIENT_NOT_AUTHORIZED)
    assert called["get_meds"] == 0
    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "token_patient_invalid" in reasons


async def test_missing_purpose_without_default_denies() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {"tok": make_token("tok", claims={"patient": "test-0001"})}
    server, _ext, _config, _called = build_http_server(
        store=store,
        tokens=tokens,
        token_binding=TokenBinding(default_purpose=None),
        audit=audit,
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(c.call_tool("get_meds", {})),
        )

    assert error.code == int(HMCPErrorCode.PATIENT_NOT_AUTHORIZED)
    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "purpose_invalid" in reasons


async def test_default_purpose_used_when_claim_absent() -> None:
    store = InMemoryContextStore()
    tokens = {"tok": make_token("tok", claims={"patient": "test-0001"})}
    server, _ext, _config, _called = build_http_server(
        store=store,
        tokens=tokens,
        token_binding=TokenBinding(default_purpose="TREAT"),
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        context_id = await _http_run(app, "tok", _call_meds)

    assert context_id != "none"
    contexts = await store.find(patient_reference=PATIENT_REF)
    assert len(contexts) == 1
    assert contexts[0].purpose_of_use == "TREAT"


# --------------------------------------------------------------------------- #
# (6): expiry capped at the token expiry
# --------------------------------------------------------------------------- #


async def test_expiry_capped_at_token_expiry() -> None:
    store = InMemoryContextStore()
    now = datetime.now(timezone.utc)
    token_expiry = int((now + timedelta(seconds=100)).timestamp())
    tokens = {
        "tok": make_token(
            "tok",
            claims={"patient": "test-0001", "purpose_of_use": "TREAT"},
            expires_at=token_expiry,
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), ttl=3600
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        context_id = await _http_run(app, "tok", _call_meds)

    context = await store.get(context_id)
    assert context is not None
    expected = datetime.fromtimestamp(token_expiry, tz=timezone.utc)
    assert context.expires_at <= expected
    assert abs((context.expires_at - expected).total_seconds()) < 5
    # Capped below the 3600s TTL.
    assert context.expires_at < now + timedelta(seconds=3600)


# --------------------------------------------------------------------------- #
# (7): closing is sticky; the next call opens a new id
# --------------------------------------------------------------------------- #


async def test_close_then_next_call_opens_new_context() -> None:
    store = InMemoryContextStore()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        first = await _http_run(app, "tok", _call_meds)
        closed = await _http_run(app, "tok", lambda c: _close(c, first))
        second = await _http_run(app, "tok", _call_meds)

    assert closed.status == ContextStatus.CLOSED.value
    assert second != first
    contexts = await store.find(patient_reference=PATIENT_REF)
    assert {c.context_id for c in contexts} == {first, second}


# --------------------------------------------------------------------------- #
# (8): an explicit handle is still validated as before
# --------------------------------------------------------------------------- #


async def test_explicit_handle_for_other_principal_denies() -> None:
    store = InMemoryContextStore()
    tokens = {
        "tok-a": make_token(
            "tok-a",
            claims={"patient": "test-0001", "purpose_of_use": "TREAT"},
            subject="user-a",
        ),
        "tok-b": make_token(
            "tok-b",
            claims={"patient": "test-0002", "purpose_of_use": "TREAT"},
            subject="user-b",
        ),
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        opened = await _http_run(app, "tok-a", lambda c: _open(c, PATIENT_REF))
        error = await _http_run(
            app,
            "tok-b",
            lambda c: _expect_error(
                c.call_tool(
                    "get_meds",
                    {},
                    meta={
                        PATIENT_CONTEXT_EXTENSION: {META_CONTEXT_ID: opened.contextId}
                    },
                )
            ),
        )

    assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_INVALID)


# --------------------------------------------------------------------------- #
# (F1): operator holds on a token-bound context
# --------------------------------------------------------------------------- #


async def test_suspended_context_blocks_then_resume_reuses() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, extension, _config, called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), audit=audit
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        first = await _http_run(app, "tok", _call_meds)
        assert await extension.suspend(context_id=first) == 1

        error = await _http_run(
            app, "tok", lambda c: _expect_error(c.call_tool("get_meds", {}))
        )
        assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_SUSPENDED)
        assert called["get_meds"] == 1
        contexts = await store.find(patient_reference=PATIENT_REF)
        assert [c.context_id for c in contexts] == [first]

        assert await extension.resume(context_id=first) == 1
        again = await _http_run(app, "tok", _call_meds)
        assert again == first

    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "context_suspended" in reasons


async def test_revoked_context_blocks_token_bound_call() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, extension, _config, called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), audit=audit
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        first = await _http_run(app, "tok", _call_meds)
        assert await extension.revoke(context_id=first) == 1

        error = await _http_run(
            app, "tok", lambda c: _expect_error(c.call_tool("get_meds", {}))
        )
        assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_REVOKED)
        assert called["get_meds"] == 1
        contexts = await store.find(patient_reference=PATIENT_REF)
        assert [c.context_id for c in contexts] == [first]

    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "context_revoked" in reasons


async def test_expired_suspended_context_does_not_block() -> None:
    store = InMemoryContextStore()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()
    principal = Principal.from_access_token(tokens["tok"])
    expired = await inject_context(
        store,
        reference=PATIENT_REF,
        principal=principal,
        status=ContextStatus.SUSPENDED,
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )

    async with server.session_manager.run():
        opened = await _http_run(app, "tok", _call_meds)

    assert opened != "none"
    assert opened != expired.context_id
    contexts = await store.find(patient_reference=PATIENT_REF)
    assert {c.context_id for c in contexts} == {expired.context_id, opened}
    new_context = await store.get(opened)
    assert new_context is not None
    assert new_context.status is ContextStatus.ACTIVE


async def test_suspended_precedes_revoked_for_same_key() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding(), audit=audit
    )
    app = server.streamable_http_app()
    principal = Principal.from_access_token(tokens["tok"])
    await inject_context(
        store,
        reference=PATIENT_REF,
        principal=principal,
        status=ContextStatus.SUSPENDED,
    )
    await inject_context(
        store,
        reference=PATIENT_REF,
        principal=principal,
        status=ContextStatus.REVOKED,
    )

    async with server.session_manager.run():
        error = await _http_run(
            app, "tok", lambda c: _expect_error(c.call_tool("get_meds", {}))
        )

    assert error.code == int(HMCPErrorCode.PATIENT_CONTEXT_SUSPENDED)
    assert called["get_meds"] == 0
    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "context_suspended" in reasons
    assert "context_revoked" not in reasons


# --------------------------------------------------------------------------- #
# (F2): the handle guard honours a custom patient claim
# --------------------------------------------------------------------------- #


async def test_custom_patient_claim_handle_mismatch_denies() -> None:
    store = InMemoryContextStore()
    audit = RecordingAuditSink()
    tokens = {
        "tok": make_token(
            "tok", claims={"fhir_patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store,
        tokens=tokens,
        token_binding=TokenBinding(patient_claim="fhir_patient"),
        audit=audit,
    )
    app = server.streamable_http_app()
    principal = Principal.from_access_token(tokens["tok"])
    other = await inject_context(store, reference=PATIENT_REF_B, principal=principal)

    async with server.session_manager.run():
        error = await _http_run(
            app,
            "tok",
            lambda c: _expect_error(
                c.call_tool("get_meds", {}, meta=ctx_meta(other.context_id))
            ),
        )

    assert error.code == int(HMCPErrorCode.PATIENT_NOT_AUTHORIZED)
    reasons = [e.reason for e in audit.events if e.action == "tool.call"]
    assert "token_patient_mismatch" in reasons


# --------------------------------------------------------------------------- #
# (F5): reuse is keyed on purpose
# --------------------------------------------------------------------------- #


async def test_same_patient_two_purposes_two_contexts() -> None:
    store = InMemoryContextStore()
    tokens = {
        "tok-treat": make_token(
            "tok-treat", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        ),
        "tok-hpaymt": make_token(
            "tok-hpaymt", claims={"patient": "test-0001", "purpose_of_use": "HPAYMT"}
        ),
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        treat = await _http_run(app, "tok-treat", _call_meds)
        hpaymt = await _http_run(app, "tok-hpaymt", _call_meds)
        treat_again = await _http_run(app, "tok-treat", _call_meds)

    assert treat != hpaymt
    assert treat_again == treat
    contexts = {
        c.context_id: c for c in await store.find(patient_reference=PATIENT_REF)
    }
    assert set(contexts) == {treat, hpaymt}
    assert contexts[treat].purpose_of_use == "TREAT"
    assert contexts[hpaymt].purpose_of_use == "HPAYMT"


# --------------------------------------------------------------------------- #
# (9): concurrent first calls create exactly one context
# --------------------------------------------------------------------------- #


async def test_concurrent_first_calls_create_one_context() -> None:
    inner = InMemoryContextStore()
    store = YieldingFindStore(inner)
    tokens = {
        "tok": make_token(
            "tok", claims={"patient": "test-0001", "purpose_of_use": "TREAT"}
        )
    }
    server, _ext, _config, _called = build_http_server(
        store=store, tokens=tokens, token_binding=TokenBinding()
    )
    app = server.streamable_http_app()

    async with server.session_manager.run():
        first, second = await asyncio.gather(
            _http_run(app, "tok", _call_meds),
            _http_run(app, "tok", _call_meds),
        )

    assert first == second
    contexts = await inner.find(patient_reference=PATIENT_REF)
    assert len(contexts) == 1
    assert contexts[0].context_id == first


# --------------------------------------------------------------------------- #
# (10): settings advertisement
# --------------------------------------------------------------------------- #


def test_settings_advertise_token_binding_only_when_configured() -> None:
    base = PatientContextConfig(allow_unauthenticated=True)
    extension = PatientContextExtension(base, scope_for=lambda name: "none")
    assert "tokenBinding" not in extension.settings()

    bound = PatientContextConfig(
        allow_unauthenticated=True, token_binding=TokenBinding()
    )
    bound_extension = PatientContextExtension(bound, scope_for=lambda name: "none")
    assert bound_extension.settings()["tokenBinding"] is True


# --------------------------------------------------------------------------- #
# local assertion helper
# --------------------------------------------------------------------------- #


async def _expect_error(awaitable):
    import pytest
    from mcp.shared.exceptions import MCPError

    with pytest.raises(MCPError) as excinfo:
        await awaitable
    return excinfo.value
