"""Synchronous Python client for a RedoubtDB TCP server."""

from __future__ import annotations

import socket
import threading
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

from redoubtdb.database import QueryResult
from redoubtdb.errors import RedoubtError
from redoubtdb.protocol import PROTOCOL_VERSION, receive_frame, send_frame


class RemoteDatabaseError(RedoubtError):
    """Error returned by the remote database process."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Client:
    """Keep one TCP connection and therefore one server-side session."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7432,
        timeout: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._connection: socket.socket | None = None
        self._lock = threading.RLock()
        self._request_id = 0

    def connect(self) -> Client:
        with self._lock:
            if self._connection is None:
                self._connection = socket.create_connection(
                    (self.host, self.port),
                    timeout=self.timeout,
                )
                self._connection.settimeout(self.timeout)
            return self

    def _request(self, operation: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self.connect()
            if self._connection is None:
                raise ConnectionError("client failed to connect")
            self._request_id += 1
            request = {
                "version": PROTOCOL_VERSION,
                "request_id": self._request_id,
                "op": operation,
                **payload,
            }
            send_frame(self._connection, request)
            response = receive_frame(self._connection)
            if response.get("request_id") != self._request_id:
                raise ConnectionError("server response id does not match the request")
            if not response.get("ok"):
                error = response.get("error", {})
                raise RemoteDatabaseError(
                    str(error.get("code", "REMOTE_ERROR")),
                    str(error.get("message", "remote request failed")),
                )
            return response

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
    ) -> list[QueryResult]:
        response = self._request("query", sql=sql, parameters=list(parameters))
        return [QueryResult(**item) for item in response.get("results", [])]

    def ping(self) -> dict[str, Any]:
        return dict(self._request("ping").get("server", {}))

    def metrics(self) -> dict[str, Any]:
        return dict(self._request("metrics").get("metrics", {}))

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                with suppress(OSError):
                    self._connection.shutdown(socket.SHUT_RDWR)
                self._connection.close()
                self._connection = None

    def __enter__(self) -> Client:
        return self.connect()

    def __exit__(self, *_: object) -> None:
        self.close()
