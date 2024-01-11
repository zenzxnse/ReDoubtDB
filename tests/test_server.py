from __future__ import annotations

import asyncio
import tempfile
import unittest

from redoubtdb import Database
from redoubtdb.client import Client, RemoteDatabaseError
from redoubtdb.server import DatabaseServer


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Database(self.temporary.name)
        self.server = DatabaseServer(self.database, port=0)
        await self.server.start()
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self) -> None:
        await self.server.close()
        self.database.close()
        self.temporary.cleanup()

    async def test_client_query_parameters_and_metrics(self) -> None:
        def scenario() -> tuple[list[list[object]], dict[str, object]]:
            with Client(port=self.port) as client:
                self.assertEqual(client.ping()["name"], "RedoubtDB")
                client.execute(
                    "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)"
                )
                client.execute("INSERT INTO users VALUES (1, 'Ada', 37), (2, 'Linus', 24)")
                rows = client.execute(
                    "SELECT name FROM users WHERE age > ?",
                    [25],
                )[0].rows
                return rows, client.metrics()

        rows, metrics = await asyncio.to_thread(scenario)
        self.assertEqual(rows, [["Ada"]])
        self.assertGreaterEqual(metrics["commit_timestamp"], 1)

    async def test_connection_preserves_transaction_session(self) -> None:
        def scenario() -> list[list[object]]:
            with Client(port=self.port) as client:
                client.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, value INTEGER)")
                client.execute("BEGIN")
                client.execute("INSERT INTO t VALUES (1, 10)")
                client.execute("ROLLBACK")
                return client.execute("SELECT * FROM t")[0].rows

        rows = await asyncio.to_thread(scenario)
        self.assertEqual(rows, [])

    async def test_remote_error_is_structured(self) -> None:
        def scenario() -> str:
            with Client(port=self.port) as client:
                try:
                    client.execute("SELECT FROM")
                except RemoteDatabaseError as error:
                    return error.code
                return "missing"

        code = await asyncio.to_thread(scenario)
        self.assertEqual(code, "SYNTAX_ERROR")


if __name__ == "__main__":
    unittest.main()
