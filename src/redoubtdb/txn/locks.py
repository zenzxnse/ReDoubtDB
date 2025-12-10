"""Strict locks with timeouts and wait-for graph deadlock detection."""

from __future__ import annotations

import threading
import time
from enum import StrEnum
from typing import Any

from redoubtdb.errors import DeadlockDetected, LockTimeout


class LockMode(StrEnum):
    SHARED = "S"
    INTENT_EXCLUSIVE = "IX"
    EXCLUSIVE = "X"


class LockManager:
    """Coordinate reentrant shared and exclusive locks by resource name."""

    def __init__(self, default_timeout: float = 5.0) -> None:
        self.default_timeout = default_timeout
        self._condition = threading.Condition(threading.RLock())
        self._holders: dict[str, dict[int, LockMode]] = {}
        self._waiting: dict[int, set[int]] = {}

    @staticmethod
    def _compatible(requested: LockMode, held: LockMode) -> bool:
        return (requested, held) in {
            (LockMode.SHARED, LockMode.SHARED),
            (LockMode.INTENT_EXCLUSIVE, LockMode.INTENT_EXCLUSIVE),
        }

    def _blockers(self, transaction_id: int, resource: str, mode: LockMode) -> set[int]:
        holders = self._holders.get(resource, {})
        return {
            holder_id
            for holder_id, held_mode in holders.items()
            if holder_id != transaction_id and not self._compatible(mode, held_mode)
        }

    def _cycle_from(self, origin: int) -> bool:
        visiting: set[int] = set()
        visited: set[int] = set()

        def visit(transaction_id: int) -> bool:
            if transaction_id in visiting:
                return True
            if transaction_id in visited:
                return False
            visiting.add(transaction_id)
            for blocker in self._waiting.get(transaction_id, set()):
                if visit(blocker):
                    return True
            visiting.remove(transaction_id)
            visited.add(transaction_id)
            return False

        return visit(origin)

    def acquire(
        self,
        transaction_id: int,
        resource: str,
        mode: LockMode,
        timeout: float | None = None,
    ) -> None:
        deadline = time.monotonic() + (self.default_timeout if timeout is None else timeout)
        with self._condition:
            existing = self._holders.get(resource, {}).get(transaction_id)
            if existing is LockMode.EXCLUSIVE or existing is mode:
                return
            while True:
                blockers = self._blockers(transaction_id, resource, mode)
                if not blockers:
                    self._holders.setdefault(resource, {})[transaction_id] = mode
                    self._waiting.pop(transaction_id, None)
                    return
                self._waiting[transaction_id] = blockers
                if self._cycle_from(transaction_id):
                    self._waiting.pop(transaction_id, None)
                    raise DeadlockDetected(
                        f"deadlock while transaction {transaction_id} waited for {resource}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._waiting.pop(transaction_id, None)
                    raise LockTimeout(
                        f"transaction {transaction_id} timed out waiting for {resource}"
                    )
                self._condition.wait(remaining)

    def release_all(self, transaction_id: int) -> None:
        with self._condition:
            empty: list[str] = []
            for resource, holders in self._holders.items():
                holders.pop(transaction_id, None)
                if not holders:
                    empty.append(resource)
            for resource in empty:
                del self._holders[resource]
            self._waiting.pop(transaction_id, None)
            for blockers in self._waiting.values():
                blockers.discard(transaction_id)
            self._condition.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "holders": {
                    resource: {
                        str(transaction_id): mode.value
                        for transaction_id, mode in holders.items()
                    }
                    for resource, holders in self._holders.items()
                },
                "waiting": {
                    str(transaction_id): sorted(blockers)
                    for transaction_id, blockers in self._waiting.items()
                },
            }
