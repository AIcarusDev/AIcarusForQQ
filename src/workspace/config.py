"""Internal configuration for the Agent's isolated Linux computer."""

from __future__ import annotations

import ctypes
import ntpath
import os
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil


PROTOCOL_VERSION = 5
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_AGENT_HOME = "/home/agent"
DEFAULT_DISTRO_NAME = "AICQ-Workspace"
DEFAULT_APPLIANCE_USER = "aicqws"
DEFAULT_BRIDGE_PATH = "/usr/local/bin/aicq-workspace-bridge"
DEFAULT_CONTAINER_NAME = "aicq-workspace-default"
DEFAULT_INSTALL_ROOT = "data/computer"
DEFAULT_BACKEND = "wsl"
SUPPORTED_BACKENDS = ("wsl", "instabox")
DEFAULT_INSTABOX_API_BASE_URL = "https://api.instabox.sh"
DEFAULT_INSTABOX_API_KEY_ENV = "INSTABOX_API_KEY"
DEFAULT_INSTABOX_REMOTE_HOME = "/data/home"
DEFAULT_INSTABOX_IDLE_SUSPEND_MINUTES = 15
DEFAULT_INSTABOX_KEEPALIVE_SECONDS = 240
DEFAULT_INSTABOX_MAX_RUN_GUARD_MINUTES = 10
MIN_IDLE_SUSPEND_MINUTES = 0
MAX_IDLE_SUSPEND_MINUTES = 240
MIN_KEEPALIVE_SECONDS = 30
MAX_KEEPALIVE_SECONDS = 1800
MIN_MAX_RUN_GUARD_MINUTES = 0
MAX_MAX_RUN_GUARD_MINUTES = 60
DEFAULT_CPUS = 4
DEFAULT_MEMORY_GIB = 8
DEFAULT_DISK_GIB = 64
MIN_MEMORY_GIB = 2
MAX_MEMORY_GIB = 64
MIN_DISK_GIB = 32
MAX_DISK_GIB = 512
FIXED_PIDS_LIMIT = 1024

ENSURE_TIMEOUT_SECONDS = 900.0
COMMAND_OBSERVATION_SECONDS = 15.0
MAX_COMMAND_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_COMMAND_PAGE_BYTES = 64 * 1024
MAX_COMMAND_BYTES = 64 * 1024
MAX_STDIN_BYTES = 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_READ_LINES = 2000
MAX_READ_CONTENT_CHARS = 5000

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")


def _mask_secret(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "*" * len(raw)
    return f"{raw[:4]}...{raw[-4:]}"


def _validate_api_base_url(value: Any) -> str:
    raw = str(value or DEFAULT_INSTABOX_API_BASE_URL).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_INSTABOX_API_BASE_URL
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("InstaBox api_base_url 必须是有效的 http(s) URL")
    return raw


def _validate_api_key_env(value: Any) -> str:
    raw = str(value or DEFAULT_INSTABOX_API_KEY_ENV).strip()
    if not raw:
        raw = DEFAULT_INSTABOX_API_KEY_ENV
    if not _ENV_VAR_NAME_RE.fullmatch(raw):
        raise ValueError("InstaBox api_key_env 必须是合法的环境变量名")
    return raw


def _validate_machine_id(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if any(ch in raw for ch in ("\x00", "\r", "\n", " ", "\t")) or not _MACHINE_ID_RE.fullmatch(raw):
        raise ValueError("InstaBox machine_id 格式无效")
    return raw


def _validate_remote_home(value: Any) -> str:
    raw = str(value or DEFAULT_INSTABOX_REMOTE_HOME).strip()
    if not raw:
        raw = DEFAULT_INSTABOX_REMOTE_HOME
    if "\x00" in raw or "\\" in raw or not raw.startswith("/"):
        raise ValueError("InstaBox remote_home 必须是绝对 Linux 路径")
    normalized = posixpath.normpath(raw)
    if normalized in {"", "/"}:
        raise ValueError("InstaBox remote_home 不能是根目录 /")
    return normalized


@dataclass(frozen=True, slots=True)
class InstaBoxConfig:
    """Native InstaBox cloud sandbox transport & lifecycle settings."""

    api_base_url: str = DEFAULT_INSTABOX_API_BASE_URL
    api_key_env: str = DEFAULT_INSTABOX_API_KEY_ENV
    machine_id: str = ""
    remote_home: str = DEFAULT_INSTABOX_REMOTE_HOME
    idle_suspend_minutes: int = DEFAULT_INSTABOX_IDLE_SUSPEND_MINUTES
    keepalive_interval_seconds: int = DEFAULT_INSTABOX_KEEPALIVE_SECONDS
    max_run_guard_minutes: int = DEFAULT_INSTABOX_MAX_RUN_GUARD_MINUTES
    browser_tunnel_enabled: bool = True

    @classmethod
    def from_mapping(cls, raw: Any) -> "InstaBoxConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("InstaBox workspace config must be a mapping")
        idle_suspend = _bounded_int(
            raw.get("idle_suspend_minutes", DEFAULT_INSTABOX_IDLE_SUSPEND_MINUTES),
            "InstaBox idle_suspend_minutes",
            MIN_IDLE_SUSPEND_MINUTES,
            MAX_IDLE_SUSPEND_MINUTES,
        )
        raw_keepalive = raw.get("keepalive_interval_seconds", DEFAULT_INSTABOX_KEEPALIVE_SECONDS)
        if isinstance(raw_keepalive, bool):
            raise ValueError("InstaBox keepalive_interval_seconds must be an integer")
        try:
            keepalive_seconds = int(raw_keepalive)
        except (TypeError, ValueError) as exc:
            raise ValueError("InstaBox keepalive_interval_seconds must be an integer") from exc
        if keepalive_seconds != 0 and not (MIN_KEEPALIVE_SECONDS <= keepalive_seconds <= MAX_KEEPALIVE_SECONDS):
            raise ValueError(
                f"InstaBox keepalive_interval_seconds must be 0 or between {MIN_KEEPALIVE_SECONDS} and {MAX_KEEPALIVE_SECONDS}"
            )
        max_run_guard = _bounded_int(
            raw.get("max_run_guard_minutes", DEFAULT_INSTABOX_MAX_RUN_GUARD_MINUTES),
            "InstaBox max_run_guard_minutes",
            MIN_MAX_RUN_GUARD_MINUTES,
            MAX_MAX_RUN_GUARD_MINUTES,
        )
        raw_tunnel = raw.get("browser_tunnel_enabled", True)
        browser_tunnel_enabled = bool(raw_tunnel) if isinstance(raw_tunnel, bool) else str(raw_tunnel).strip().lower() not in {"0", "false", "no", "off"}
        return cls(
            api_base_url=_validate_api_base_url(raw.get("api_base_url")),
            api_key_env=_validate_api_key_env(raw.get("api_key_env")),
            machine_id=_validate_machine_id(raw.get("machine_id")),
            remote_home=_validate_remote_home(raw.get("remote_home")),
            idle_suspend_minutes=idle_suspend,
            keepalive_interval_seconds=keepalive_seconds,
            max_run_guard_minutes=max_run_guard,
            browser_tunnel_enabled=browser_tunnel_enabled,
        )

    def resolve_api_key(self, environ: Mapping[str, str] | None = None) -> str:
        env = os.environ if environ is None else environ
        val = str(env.get(self.api_key_env) or "").strip()
        if val:
            return val
        if environ is None:
            try:
                from config_loader import read_env_values

                return str(read_env_values([self.api_key_env]).get(self.api_key_env) or "").strip()
            except Exception:
                return ""
        return ""

    def has_custom_values(self) -> bool:
        return self != InstaBoxConfig()

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "api_base_url": self.api_base_url,
            "api_key_env": self.api_key_env,
            "machine_id": self.machine_id,
            "remote_home": self.remote_home,
            "idle_suspend_minutes": self.idle_suspend_minutes,
            "keepalive_interval_seconds": self.keepalive_interval_seconds,
            "max_run_guard_minutes": self.max_run_guard_minutes,
            "browser_tunnel_enabled": self.browser_tunnel_enabled,
        }

    def to_public_dict(self, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
        api_key = self.resolve_api_key(environ)
        return {
            **self.to_config_dict(),
            "api_key_configured": bool(api_key),
            "api_key_masked": _mask_secret(api_key),
        }


@dataclass(frozen=True, slots=True)
class WorkspaceConfig:
    """Core-side transport settings.

    Constructing this value or a backend is deliberately side-effect free.
    WSL is only started by an explicit service method call.
    """

    distro_name: str = DEFAULT_DISTRO_NAME
    appliance_user: str = DEFAULT_APPLIANCE_USER
    bridge_path: str = DEFAULT_BRIDGE_PATH
    wsl_executable: str = "wsl.exe"
    bridge_grace_seconds: float = 30.0


_WINDOWS_ENV_RE = re.compile(r"%([^%]+)%")


def _expand_windows_env(value: str, environ: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        for candidate, replacement in environ.items():
            if candidate.casefold() == key.casefold():
                return replacement
        return match.group(0)

    return _WINDOWS_ENV_RE.sub(replace, value)


def _resolve_local_install_root(
    configured: str,
    *,
    environ: Mapping[str, str],
    root: Path,
) -> str:
    expanded = _expand_windows_env(configured, environ)
    if ntpath.isabs(expanded):
        install_root = ntpath.normpath(expanded)
    else:
        install_root = ntpath.normpath(str(root / Path(expanded)))

    drive, tail = ntpath.splitdrive(install_root)
    if len(drive) != 2 or drive[1] != ":" or not tail.startswith(("\\", "/")):
        raise ValueError("Agent computer install_root must be an absolute local Windows drive path")
    if install_root.startswith(("\\\\", "//")):
        raise ValueError("Agent computer install_root cannot be a UNC path")

    normalized_root = ntpath.normcase(ntpath.normpath(str(root)))
    normalized_install = ntpath.normcase(install_root)
    drive_root = ntpath.normcase(ntpath.normpath(f"{drive}\\"))
    if normalized_install == drive_root:
        raise ValueError("Agent computer install_root cannot be a drive root")
    if normalized_install == normalized_root or normalized_root.startswith(normalized_install + "\\"):
        raise ValueError("Agent computer install_root cannot be the project root or one of its parents")

    protected = [
        environ.get("WINDIR", ""),
        environ.get("ProgramFiles", ""),
        environ.get("ProgramFiles(x86)", ""),
        environ.get("ProgramData", ""),
        environ.get("USERPROFILE", ""),
    ]
    for raw_protected in protected:
        if not raw_protected:
            continue
        protected_path = ntpath.normcase(ntpath.normpath(str(raw_protected)))
        if normalized_install == protected_path or protected_path.startswith(normalized_install + "\\"):
            raise ValueError("Agent computer install_root cannot be a protected Windows directory")
    if os.name == "nt":
        # DRIVE_FIXED=3. Reject removable, optical and network-backed roots.
        drive_type = int(ctypes.windll.kernel32.GetDriveTypeW(f"{drive}\\"))
        if drive_type != 3:
            raise ValueError("Agent computer install_root must be on a fixed local drive")
    return install_root


@dataclass(frozen=True, slots=True)
class WorkspaceProvisionConfig:
    """Workspace backend and provisioning settings loaded from the user config.

    Reading this value is side-effect free: it does not inspect WSL, call
    InstaBox APIs, create directories, or start any computer appliance.
    """

    install_root: str
    enabled: bool = False
    cpus: int = DEFAULT_CPUS
    memory_gib: int = DEFAULT_MEMORY_GIB
    disk_gib: int = DEFAULT_DISK_GIB
    backend: str = DEFAULT_BACKEND
    instabox: InstaBoxConfig = field(default_factory=InstaBoxConfig)

    @classmethod
    def from_root_config(
        cls,
        config: Mapping[str, Any],
        *,
        environ: Mapping[str, str],
        project_root: str | os.PathLike[str] | None = None,
    ) -> "WorkspaceProvisionConfig":
        workspace = config.get("workspace", {})
        if workspace is None:
            workspace = {}
        if not isinstance(workspace, Mapping):
            raise ValueError("Agent computer config must be a mapping")

        backend = str(workspace.get("backend") or DEFAULT_BACKEND).strip().lower()
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported Agent computer backend: {backend!r}")
        instabox = InstaBoxConfig.from_mapping(workspace.get("instabox"))

        legacy = workspace.get("provisioning", {})
        if legacy is None:
            legacy = {}
        if not isinstance(legacy, Mapping):
            raise ValueError("legacy Agent computer provisioning config must be a mapping")
        resources = workspace.get("resources", {})
        if resources is None:
            resources = {}
        if not isinstance(resources, Mapping):
            raise ValueError("Agent computer resources config must be a mapping")

        configured = str(
            workspace.get("install_root", legacy.get("install_root", DEFAULT_INSTALL_ROOT))
            or DEFAULT_INSTALL_ROOT
        ).strip()
        root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        if backend == "wsl":
            install_root = _resolve_local_install_root(configured, environ=environ, root=root)
        else:
            try:
                install_root = _resolve_local_install_root(configured, environ=environ, root=root)
            except ValueError:
                install_root = ntpath.normpath(str(root / DEFAULT_INSTALL_ROOT))

        max_cpus = max(1, min(32, int(os.cpu_count() or 1)))
        cpus = _bounded_int(resources.get("cpus", DEFAULT_CPUS), "Agent computer CPU cores", 1, max_cpus)
        physical_memory_gib = max(1, int(psutil.virtual_memory().total // (1024**3)))
        max_memory = max(MIN_MEMORY_GIB, min(MAX_MEMORY_GIB, physical_memory_gib))
        memory_gib = _bounded_int(
            resources.get("memory_gib", DEFAULT_MEMORY_GIB),
            "Agent computer memory_gib",
            MIN_MEMORY_GIB,
            max_memory,
        )
        disk_gib = _bounded_int(
            resources.get("disk_gib", DEFAULT_DISK_GIB),
            "Agent computer disk_gib",
            MIN_DISK_GIB,
            MAX_DISK_GIB,
        )
        return cls(
            install_root=install_root,
            enabled=workspace.get("enabled") is True,
            cpus=cpus,
            memory_gib=memory_gib,
            disk_gib=disk_gib,
            backend=backend,
            instabox=instabox,
        )

    def to_config_dict(self, *, project_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        default_path = ntpath.normcase(ntpath.normpath(str(root / DEFAULT_INSTALL_ROOT)))
        install_root = (
            DEFAULT_INSTALL_ROOT
            if ntpath.normcase(ntpath.normpath(self.install_root)) == default_path
            else self.install_root
        )
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "install_root": install_root,
            "resources": {
                "cpus": self.cpus,
                "memory_gib": self.memory_gib,
                "disk_gib": self.disk_gib,
            },
        }
        if self.backend != DEFAULT_BACKEND or self.instabox.has_custom_values():
            payload["backend"] = self.backend
            payload["instabox"] = self.instabox.to_config_dict()
        return payload

    def to_public_dict(self, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "install_root": self.install_root,
            "resources": {
                "cpus": self.cpus,
                "memory_gib": self.memory_gib,
                "disk_gib": self.disk_gib,
            },
            "instabox": self.instabox.to_public_dict(environ=environ),
            "limits": {
                "max_cpus": max(1, min(32, int(os.cpu_count() or 1))),
                "max_memory_gib": max(
                    MIN_MEMORY_GIB,
                    min(MAX_MEMORY_GIB, int(psutil.virtual_memory().total // (1024**3))),
                ),
                "min_disk_gib": MIN_DISK_GIB,
                "max_disk_gib": MAX_DISK_GIB,
            },
        }


def _bounded_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


def normalize_workspace_config_inplace(
    config: dict[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    project_root: str | os.PathLike[str] | None = None,
) -> WorkspaceProvisionConfig:
    """Move legacy provisioning config into the single canonical workspace shape."""

    normalized = WorkspaceProvisionConfig.from_root_config(
        config,
        environ=environ or os.environ,
        project_root=project_root,
    )
    config["workspace"] = normalized.to_config_dict(project_root=project_root)
    return normalized


def workspace_enabled(config: Mapping[str, Any]) -> bool:
    workspace = config.get("workspace")
    return bool(isinstance(workspace, Mapping) and workspace.get("enabled") is True)


def workspace_backend_type(config: Mapping[str, Any]) -> str:
    workspace = config.get("workspace")
    if not isinstance(workspace, Mapping):
        return DEFAULT_BACKEND
    backend = str(workspace.get("backend") or DEFAULT_BACKEND).strip().lower()
    return backend if backend in SUPPORTED_BACKENDS else DEFAULT_BACKEND
