# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared advisory file-lock helper for cache directories."""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

_LOG = logging.getLogger(__name__)

_READ_ONLY_LOCK_ERRNOS = (errno.EACCES, errno.EROFS, errno.EPERM)


def _open_lock_file(lock_path: Path, *, shared: bool, allow_read_only: bool) -> int | None:
    """Open *lock_path*, optionally falling back to read-only cache access."""
    read_only = shared and allow_read_only
    if read_only:
        # Reading an existing lock never requires write permission.
        try:
            return os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            pass
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        access = os.O_RDONLY if read_only else os.O_RDWR
        return os.open(lock_path, access | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except OSError as exc:
        if not allow_read_only or exc.errno not in _READ_ONLY_LOCK_ERRNOS:
            raise
        # A writer may have created the lock since the initial read attempt.
        # Never bypass an existing lock that this reader cannot open.
        try:
            return os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError as fallback_exc:
            if shared:
                if fallback_exc.errno == errno.ENOENT:
                    return None
                raise
            raise exc from fallback_exc


@contextmanager
def file_lock(
    lock_path: Path,
    *,
    shared: bool = False,
    timeout: float,
    retry_delay: Callable[[int], float],
    allow_read_only: bool = False,
    timeout_message: str | None = None,
) -> Iterator[bool]:
    """Acquire an advisory ``flock`` with configurable mode, retry and timeout.

    The lock file is never unlinked: removing a file a peer already opened
    would let two processes lock two different inodes. ``retry_delay`` receives
    a zero-based attempt number and returns the number of seconds to wait
    before the next try. When ``allow_read_only`` is true, shared readers can
    open an existing lock file without write permission and fall back to
    optimistic reads if the lock file is absent and cannot be created;
    exclusive openers can reuse an existing read-only lock descriptor. Yields
    whether the lock was acquired. A caller receiving False must verify a
    coherent snapshot and retry if a concurrent publication interrupts it.
    """
    fd = _open_lock_file(lock_path, shared=shared, allow_read_only=allow_read_only)
    if fd is None:
        _LOG.debug("Cannot open lock file %s; proceeding without lock", lock_path)
        yield False
        return
    lock_mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    owner_pid = os.getpid()
    acquired = False
    try:
        deadline = time.monotonic() + timeout
        attempt = 0
        while True:
            try:
                fcntl.flock(fd, lock_mode | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                # Only a held lock is worth waiting for; retrying a permanent
                # failure would stall for the budget and blame a peer instead.
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.monotonic() >= deadline:
                    if timeout_message is None:
                        timeout_message = f"timed out after {timeout:.0f}s waiting for file lock {lock_path}"
                    raise TimeoutError(timeout_message) from None
                time.sleep(retry_delay(attempt))
                attempt += 1
        yield True
    finally:
        try:
            # close() alone leaves the lock held by any fork-inherited fd.
            # A child leaving this scope must not unlock its parent's lock.
            if acquired and os.getpid() == owner_pid:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
