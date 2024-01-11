"""Concurrent asyncio TCP server with one database session per connection."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path
from typing import Any

from redoubtdb import __version__
from redoubtdb.database import Database
from redoubtdb.errors import ProtocolError, RedoubtError
from redoubtdb.protocol import (
    PROTOCOL_VERSION,
    receive_frame_async,
    send_frame_async,
)


LOGGER = logging.getLogger("redoubtdb.server")


class DatabaseServer:
    """Serve request frames while sharing one physical database instance."""

    def __init__(
        self,
        database: Database,
        host: str = "127.0.0.1",
        port: int = 7432,
        max_connections: int = 128,
    ) -> None:
        self.database = database
        self.host = host
        self.port = port
        self._semaphore = asyncio.Semaphore(max_connections)
        self._server: asyncio.Server | None = None
        self._closing = False
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def sockets(self) -> tuple[Any, ...]:
        if self._server is None or self._server.sockets is None:
            return ()
        return tuple(self._server.sockets)

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)

    async def serve_forever(self) -> None:
        await self.start()
        if self._server is None:
            raise RuntimeError("server failed to start")
        async with self._server:
            await self._server.serve_forever()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        self._writers.add(writer)
        async with self._semaphore:
            session = self.database.session()
            peer = writer.get_extra_info("peername")
            try:
                while not self._closing:
                    try:
                        request = await receive_frame_async(reader)
                    except EOFError:
                        return
                    request_id = request.get("request_id")
                    try:
                        response = await self._dispatch(request, session)
                        response.update({"ok": True, "request_id": request_id})
                    except RedoubtError as error:
                        response = {
                            "ok": False,
                            "request_id": request_id,
                            "error": error.as_dict(),
                        }
                    except Exception:
                        LOGGER.exception("request failed for peer %r", peer)
                        response = {
                            "ok": False,
                            "request_id": request_id,
                            "error": {
                                "code": "INTERNAL_ERROR",
                                "message": "internal server error",
                            },
                        }
                    await send_frame_async(writer, response)
            finally:
                await asyncio.to_thread(session.close)
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, asyncio.CancelledError):
                    pass
                self._writers.discard(writer)
                if task is not None:
                    self._client_tasks.discard(task)

    async def _dispatch(self, request: dict[str, Any], session: Any) -> dict[str, Any]:
        if request.get("version") != PROTOCOL_VERSION:
            raise ProtocolError(
                f"protocol version {request.get('version')} is not supported"
            )
        operation = request.get("op")
        if operation == "query":
            sql = request.get("sql")
            parameters = request.get("parameters", [])
            if not isinstance(sql, str):
                raise ProtocolError("query sql must be a string")
            if not isinstance(parameters, list):
                raise ProtocolError("query parameters must be an array")
            results = await asyncio.to_thread(session.execute, sql, parameters)
            return {"results": [result.to_dict() for result in results]}
        if operation == "ping":
            return {
                "server": {
                    "name": "RedoubtDB",
                    "version": __version__,
                    "protocol": PROTOCOL_VERSION,
                }
            }
        if operation == "metrics":
            return {"metrics": await asyncio.to_thread(self.database.metrics)}
        raise ProtocolError(f"unknown operation {operation!r}")

    async def close(self, close_database: bool = False) -> None:
        if self._closing:
            return
        self._closing = True
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        for writer in tuple(self._writers):
            writer.close()
        current = asyncio.current_task()
        tasks = [task for task in self._client_tasks if task is not current]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if close_database:
            await asyncio.to_thread(self.database.close)


async def run_server(arguments: argparse.Namespace) -> None:
    database = Database(
        arguments.data_dir,
        memtable_limit_bytes=arguments.memtable_mb * 1024 * 1024,
        buffer_pool_pages=arguments.buffer_pages,
        wal_segment_size=arguments.wal_segment_mb * 1024 * 1024,
        lock_timeout=arguments.lock_timeout,
    )
    server = DatabaseServer(
        database,
        arguments.host,
        arguments.port,
        arguments.max_connections,
    )
    await server.start()
    addresses = ", ".join(str(socket.getsockname()) for socket in server.sockets)
    LOGGER.info("RedoubtDB %s listening on %s", __version__, addresses)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signal_name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signal_name, stop.set)
        except NotImplementedError:
            pass
    serving = asyncio.create_task(server.serve_forever())
    await stop.wait()
    serving.cancel()
    try:
        await serving
    except asyncio.CancelledError:
        pass
    await server.close(close_database=True)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="redoubtdb-server")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7432)
    parser.add_argument("--max-connections", type=int, default=128)
    parser.add_argument("--memtable-mb", type=int, default=4)
    parser.add_argument("--buffer-pages", type=int, default=64)
    parser.add_argument("--wal-segment-mb", type=int, default=16)
    parser.add_argument("--lock-timeout", type=float, default=5.0)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, arguments.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    asyncio.run(run_server(arguments))


if __name__ == "__main__":
    main()
