"""HMCP server package.

The :class:`~hmcp.server.hmcp_server.HMCPServer` entry point is re-exported here
lazily via a module-level ``__getattr__`` (PEP 562), so ``from hmcp.server import
HMCPServer`` works without importing the full server stack at package-import
time and without introducing import cycles with the extensions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hmcp.server.hmcp_server import HMCPServer, stamp_patient_scope

__all__ = ["HMCPServer", "stamp_patient_scope"]


def __getattr__(name: str) -> object:
    if name == "HMCPServer":
        from hmcp.server.hmcp_server import HMCPServer

        return HMCPServer
    if name == "stamp_patient_scope":
        from hmcp.server.hmcp_server import stamp_patient_scope

        return stamp_patient_scope
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
