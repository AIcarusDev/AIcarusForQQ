"""Internal service for the Agent's model-facing Linux computer."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from .backend import WorkspaceBackend, WslWorkspaceBackend
from .config import (
    InstaBoxConfig,
    PROTOCOL_VERSION,
    WorkspaceConfig,
    WorkspaceProvisionConfig,
    workspace_backend_type,
)
from .errors import WorkspaceError, WorkspaceErrorCode
from .instabox_backend import InstaBoxWorkspaceBackend
from .models import CommandResult, EnsureResult, FileReadResult, HealthResult, TextListResult
from .service import WorkspaceService


def create_workspace_backend(
    config: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> WorkspaceBackend:
    """Create the configured workspace backend without starting it."""
    cfg_map = config if isinstance(config, Mapping) else {}
    if workspace_backend_type(cfg_map) == "instabox":
        workspace_block = cfg_map.get("workspace")
        raw_instabox = workspace_block.get("instabox") if isinstance(workspace_block, Mapping) else None
        instabox_cfg = InstaBoxConfig.from_mapping(raw_instabox)
        return InstaBoxWorkspaceBackend(instabox_cfg, environ=environ)
    return WslWorkspaceBackend()


async def reload_workspace_service(
    config: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> WorkspaceService | None:
    """Swap app_state.workspace_service cleanly when workspace config changes."""
    import app_state

    old_service = getattr(app_state, "workspace_service", None)
    if old_service is None and getattr(app_state, "webui_only", False):
        return None
    callback = old_service.get_terminal_callback() if old_service is not None else None
    new_service = WorkspaceService(create_workspace_backend(config, environ=environ))
    if callback is not None:
        new_service.set_terminal_callback(callback)
    app_state.workspace_service = new_service
    if old_service is not None:
        try:
            await old_service.close()
        except Exception:
            pass
    return new_service


__all__ = [
    "CommandResult",
    "EnsureResult",
    "FileReadResult",
    "HealthResult",
    "InstaBoxConfig",
    "InstaBoxWorkspaceBackend",
    "PROTOCOL_VERSION",
    "TextListResult",
    "WorkspaceBackend",
    "WorkspaceConfig",
    "WorkspaceProvisionConfig",
    "WorkspaceError",
    "WorkspaceErrorCode",
    "WorkspaceService",
    "WslWorkspaceBackend",
    "create_workspace_backend",
    "reload_workspace_service",
]
