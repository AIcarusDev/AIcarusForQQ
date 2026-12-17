"""Migrate files from the local WSL Agent computer into a remote InstaBox sandbox."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import posixpath
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import DEFAULT_APPLIANCE_USER, DEFAULT_DISTRO_NAME
from .errors import WorkspaceError, WorkspaceErrorCode
from .instabox_backend import InstaBoxWorkspaceBackend

logger = logging.getLogger("AICQ.workspace.migration")

WSL_HOME_ROOT = "/var/lib/aicq-workspace/home"
DEFAULT_MIGRATION_SUBDIR = "wsl_workspace"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024 * 1024  # InstaBox PUT /files hard limit (5 GiB)


def normalize_target_subdir(raw: str | None) -> str:
    """Validate an optional relative subdirectory name under remote_home."""
    text = str(raw or "").strip().strip("/")
    if not text:
        return ""
    if "\\" in text or "\x00" in text:
        raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, "目标文件夹名称不能包含反斜杠或 NUL 字符")
    parts = [part for part in text.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, "目标文件夹名称不能包含 . 或 ..")
    return "/".join(parts)


@dataclass(frozen=True, slots=True)
class MigrationResult:
    ok: bool
    machine_id: str
    target_path: str
    logical_path: str
    archive_bytes: int
    extracted_entries: int
    extracted_size_bytes: int
    excluded: tuple[str, ...]
    qq_copied_to_home: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["excluded"] = list(self.excluded)
        return data


async def _pack_wsl_home_to_tar_gz(
    destination: Path,
    *,
    distro_name: str = DEFAULT_DISTRO_NAME,
    appliance_user: str = DEFAULT_APPLIANCE_USER,
    wsl_executable: str = "wsl.exe",
    excludes: tuple[str, ...] = (),
) -> int:
    """Stream tar.gz directly from WSL /var/lib/aicq-workspace/home into a local temp file."""
    tar_args = [
        wsl_executable,
        "--distribution",
        distro_name,
        "--user",
        appliance_user,
        "--exec",
        "/bin/tar",
        "-czf",
        "-",
        "--ignore-failed-read",
    ]
    for pattern in excludes:
        tar_args.extend(["--exclude", pattern])
    tar_args.extend(["-C", WSL_HOME_ROOT, "."])

    try:
        proc = await asyncio.create_subprocess_exec(
            *tar_args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (FileNotFoundError, OSError) as exc:
        raise WorkspaceError(
            WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
            f"无法启动 WSL 打包本地工作区: {exc}",
        ) from exc

    assert proc.stdout is not None and proc.stderr is not None
    total = 0
    stderr_chunks: list[bytes] = []

    async def drain_stderr() -> None:
        while True:
            chunk = await proc.stderr.read(16384)
            if not chunk:
                return
            if sum(len(c) for c in stderr_chunks) < 64 * 1024:
                stderr_chunks.append(chunk)

    stderr_task = asyncio.create_task(drain_stderr())
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = await proc.stdout.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    proc.kill()
                    raise WorkspaceError(
                        WorkspaceErrorCode.INVALID_ARGUMENT,
                        "打包后的工作区归档超过 InstaBox 单文件 5 GiB 上限，请勾选跳过缓存/虚拟环境后重试。",
                    )
            handle.flush()
        returncode = await proc.wait()
        await stderr_task
    except BaseException:
        if proc.returncode is None:
            proc.kill()
            await asyncio.shield(proc.wait())
        stderr_task.cancel()
        await asyncio.gather(stderr_task, return_exceptions=True)
        raise

    # tar exit code 1 means "file changed as we read it" (non-fatal warning); >1 is fatal.
    if returncode not in {0, 1}:
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-2048:]
        raise WorkspaceError(
            WorkspaceErrorCode.BROKER_UNAVAILABLE,
            f"打包本地 WSL 工作区失败 (exit {returncode}): {stderr_text}",
        )
    if total == 0:
        raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "本地 WSL 工作区打包输出为空")
    return total


async def _upload_file_streaming(
    backend: InstaBoxWorkspaceBackend,
    source: Path,
    remote_path: str,
) -> int:
    """Stream a local archive file to InstaBox via native PUT /v1/machines/{id}/files."""
    mid = await backend.resolve_machine_id()
    file_size = source.stat().st_size

    async def body_iter():
        with source.open("rb") as handle:
            while True:
                chunk = await asyncio.to_thread(handle.read, 1024 * 1024)
                if not chunk:
                    break
                yield chunk

    client = backend._get_client()
    headers = backend._headers(content_type="application/octet-stream")
    headers["Content-Length"] = str(file_size)
    resp = await client.put(
        f"/v1/machines/{quote(mid, safe='')}/files",
        params={"path": remote_path, "parents": "true", "mode": "0600"},
        content=body_iter(),
        headers=headers,
        timeout=httpx_long_timeout(),
    )
    if resp.status_code not in {200, 201}:
        backend._raise_for_api_error(resp, context="上传迁移归档到 InstaBox")
    return file_size


def httpx_long_timeout():
    import httpx

    return httpx.Timeout(connect=30.0, read=600.0, write=3600.0, pool=30.0)


async def migrate_wsl_home_to_instabox(
    backend: InstaBoxWorkspaceBackend,
    *,
    target_subdir: str = DEFAULT_MIGRATION_SUBDIR,
    exclude_caches: bool = True,
    copy_qq_to_home: bool = True,
    distro_name: str = DEFAULT_DISTRO_NAME,
    appliance_user: str = DEFAULT_APPLIANCE_USER,
    wsl_executable: str = "wsl.exe",
) -> MigrationResult:
    """Pack local WSL /home/agent, upload via native PUT /files, and extract into InstaBox."""
    subdir = normalize_target_subdir(target_subdir)
    excludes: list[str] = [
        "./.aicq",
        "./.aicq-qq-file-*",
        "./.sudo_as_admin_successful",
    ]
    if not subdir:
        # Avoid overwriting InstaBox's own shell rc files when extracting into remote_home root
        excludes.extend(["./.bashrc", "./.profile", "./.bash_logout", "./.ssh"])
    if exclude_caches:
        excludes.extend(["./.cache", "./venv", "./ppt_env", "./tmp"])
    exclude_tuple = tuple(excludes)

    backend._record_business_activity()
    await backend.ensure_running()
    await backend.sync_helper()
    mid = await backend.resolve_machine_id()

    remote_target = (
        posixpath.join(backend.config.remote_home, subdir)
        if subdir
        else backend.config.remote_home
    )
    logical_target = (
        posixpath.join("/home/agent", subdir)
        if subdir
        else "/home/agent"
    )
    remote_archive = posixpath.join(
        backend.config.remote_home,
        ".aicq",
        f"migrate-{uuid.uuid4().hex[:12]}.tar.gz",
    )

    fd, local_tmp = tempfile.mkstemp(prefix="aicq-wsl-migrate-", suffix=".tar.gz")
    os.close(fd)
    local_archive = Path(local_tmp)
    try:
        logger.info("[instabox-migrate] packing WSL home (%s) excludes=%s", distro_name, exclude_tuple)
        archive_bytes = await _pack_wsl_home_to_tar_gz(
            local_archive,
            distro_name=distro_name,
            appliance_user=appliance_user,
            wsl_executable=wsl_executable,
            excludes=exclude_tuple,
        )

        # Check remote disk space before uploading
        disk_resp = await backend._raw_request(
            "GET",
            f"/v1/machines/{quote(mid, safe='')}/disk",
            timeout=20.0,
        )
        if disk_resp.status_code == 200:
            try:
                disk_info = disk_resp.json()
                logger.info("[instabox-migrate] remote disk info: %s", disk_info)
            except Exception:
                pass

        logger.info(
            "[instabox-migrate] uploading %.2f MiB archive to %s:%s",
            archive_bytes / (1024 * 1024),
            mid,
            remote_archive,
        )
        await _upload_file_streaming(backend, local_archive, remote_archive)

        extract_script = (
            "import json, os, shutil, subprocess, sys\n"
            "archive, dest, remote_home, copy_qq = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == '1'\n"
            "os.makedirs(dest, exist_ok=True)\n"
            "try:\n"
            "    res = subprocess.run(['tar', '-xzf', archive, '-C', dest, '--no-same-owner'], capture_output=True, text=True)\n"
            "    if res.returncode != 0:\n"
            "        print(json.dumps({'ok': False, 'error': res.stderr[-2048:] or f'tar exit {res.returncode}'}))\n"
            "        raise SystemExit(0)\n"
            "    qq_copied = False\n"
            "    if copy_qq and os.path.normpath(dest) != os.path.normpath(remote_home):\n"
            "        src_qq = os.path.join(dest, 'qq')\n"
            "        dst_qq = os.path.join(remote_home, 'qq')\n"
            "        if os.path.isdir(src_qq):\n"
            "            shutil.copytree(src_qq, dst_qq, dirs_exist_ok=True)\n"
            "            qq_copied = True\n"
            "    entries = 0\n"
            "    total_bytes = 0\n"
            "    for root, dirs, files in os.walk(dest):\n"
            "        entries += len(files)\n"
            "        for name in files:\n"
            "            p = os.path.join(root, name)\n"
            "            try:\n"
            "                if not os.path.islink(p):\n"
            "                    total_bytes += os.path.getsize(p)\n"
            "            except OSError:\n"
            "                pass\n"
            "    print(json.dumps({'ok': True, 'entries': entries, 'total_bytes': total_bytes, 'qq_copied': qq_copied}))\n"
            "finally:\n"
            "    try:\n"
            "        os.unlink(archive)\n"
            "    except OSError:\n"
            "        pass\n"
        )
        exec_res = await backend._exec_raw(
            argv=[
                "python3",
                "-c",
                extract_script,
                remote_archive,
                remote_target,
                backend.config.remote_home,
                "1" if copy_qq_to_home else "0",
            ],
            timeout_seconds=600,
            no_history=False,
            history_command=f"migrate local WSL workspace -> {remote_target}",
        )
        if exec_res.get("exitCode") != 0:
            raise WorkspaceError(
                WorkspaceErrorCode.BROKER_UNAVAILABLE,
                f"远端解压失败: {str(exec_res.get('stderr') or '').strip()[-1024:]}",
            )
        try:
            decoded = json.loads(str(exec_res.get("stdout") or "").strip().splitlines()[-1])
        except Exception as exc:
            raise WorkspaceError(
                WorkspaceErrorCode.PROTOCOL_MISMATCH,
                f"远端解压返回无效结果: {str(exec_res.get('stdout') or '')[:512]}",
            ) from exc
        if not isinstance(decoded, dict) or decoded.get("ok") is not True:
            raise WorkspaceError(
                WorkspaceErrorCode.BROKER_UNAVAILABLE,
                f"远端解压失败: {decoded.get('error') if isinstance(decoded, dict) else 'unknown'}",
            )

        backend._record_business_activity()
        return MigrationResult(
            ok=True,
            machine_id=mid,
            target_path=remote_target,
            logical_path=logical_target,
            archive_bytes=archive_bytes,
            extracted_entries=int(decoded.get("entries") or 0),
            extracted_size_bytes=int(decoded.get("total_bytes") or 0),
            excluded=exclude_tuple,
            qq_copied_to_home=bool(decoded.get("qq_copied", False)),
        )
    finally:
        try:
            local_archive.unlink(missing_ok=True)
        except OSError:
            pass


__all__ = [
    "DEFAULT_MIGRATION_SUBDIR",
    "MigrationResult",
    "migrate_wsl_home_to_instabox",
    "normalize_target_subdir",
]
