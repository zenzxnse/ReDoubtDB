from __future__ import annotations

import tempfile
import threading
import time
import unittest

from redoubtdb import Database
from redoubtdb.errors import (
    ConstraintViolation,
    DeadlockDetected,
    LockTimeout,
    SerializationFailure,
    TransactionError,
)
from redoubtdb.txn.locks import LockManager, LockMode


class TransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Database(self.temporary.name, lock_timeout=0.5)
        self.database.execute("CREATE TABLE counters (id INTEGER PRIMARY KEY, value INTEGER)")
        self.database.execute("INSERT INTO counters VALUES (1, 10)")

    def tearDown(self) -> None:
        self.database.close()
        self.temporary.cleanup()

    def test_rollback_discards_private_write(self) -> None:
        with self.database.session() as session:
            session.execute("BEGIN")
            session.execute("UPDATE counters SET value = 99 WHERE id = 1")
            self.assertEqual(session.execute("SELECT value FROM counters")[0].rows, [[99]])
            session.execute("ROLLBACK")
        self.assertEqual(self.database.execute("SELECT value FROM counters")[0].rows, [[10]])

    def test_read_committed_uses_statement_snapshots(self) -> None:
        with self.database.session() as first, self.database.session() as second:
            first.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
            self.assertEqual(first.execute("SELECT value FROM counters")[0].rows, [[10]])
            second.execute("UPDATE counters SET value = 20 WHERE id = 1")
            self.assertEqual(first.execute("SELECT value FROM counters")[0].rows, [[20]])
            first.execute("COMMIT")

    def test_repeatable_read_and_stale_write_rejection(self) -> None:
        with self.database.session() as first, self.database.session() as second:
            first.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
            self.assertEqual(first.execute("SELECT value FROM counters")[0].rows, [[10]])
            second.execute("UPDATE counters SET value = 20 WHERE id = 1")
            self.assertEqual(first.execute("SELECT value FROM counters")[0].rows, [[10]])
            with self.assertRaises(SerializationFailure):
                first.execute("UPDATE counters SET value = 11 WHERE id = 1")
            first.execute("ROLLBACK")

    def test_serializable_reader_blocks_ordinary_writer(self) -> None:
        reader = self.database.session()
        reader.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        reader.execute("SELECT value FROM counters")
        finished = threading.Event()

        def write() -> None:
            self.database.execute("UPDATE counters SET value = 30 WHERE id = 1")
            finished.set()

        thread = threading.Thread(target=write)
        thread.start()
        time.sleep(0.05)
        self.assertFalse(finished.is_set())
        reader.execute("COMMIT")
        reader.close()
        thread.join(timeout=1.0)
        self.assertTrue(finished.is_set())
        self.assertEqual(self.database.execute("SELECT value FROM counters")[0].rows, [[30]])

    def test_secondary_index_respects_historical_snapshot(self) -> None:
        self.database.execute("CREATE INDEX value_idx ON counters(value)")
        with self.database.session() as reader, self.database.session() as writer:
            reader.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
            self.assertEqual(
                reader.execute("SELECT id FROM counters WHERE value = 10")[0].rows,
                [[1]],
            )
            writer.execute("UPDATE counters SET value = 20 WHERE id = 1")
            self.assertEqual(
                reader.execute("SELECT id FROM counters WHERE value = 10")[0].rows,
                [[1]],
            )
            self.assertEqual(
                reader.execute("SELECT id FROM counters WHERE value = 20")[0].rows,
                [],
            )
            reader.execute("COMMIT")
        self.assertEqual(
            self.database.execute("SELECT id FROM counters WHERE value = 10")[0].rows,
            [],
        )
        self.assertEqual(
            self.database.execute("SELECT id FROM counters WHERE value = 20")[0].rows,
            [[1]],
        )

    def test_statement_error_aborts_explicit_transaction(self) -> None:
        with self.database.session() as session:
            session.execute("BEGIN")
            with self.assertRaises(ConstraintViolation):
                session.execute("INSERT INTO counters VALUES (1, 99)")
            self.assertEqual(session.transaction_state, "ABORTED")
            with self.assertRaises(TransactionError):
                session.execute("SELECT * FROM counters")
            session.execute("ROLLBACK")
            self.assertEqual(session.transaction_state, "IDLE")


class LockManagerTests(unittest.TestCase):
    def test_incompatible_lock_times_out_and_clears_waiter(self) -> None:
        manager = LockManager(default_timeout=0.01)
        manager.acquire(1, "row:1", LockMode.EXCLUSIVE)
        with self.assertRaises(LockTimeout):
            manager.acquire(2, "row:1", LockMode.SHARED)
        self.assertEqual(manager.snapshot()["waiting"], {})
        manager.release_all(1)
        manager.acquire(2, "row:1", LockMode.SHARED)
        manager.release_all(2)

    def test_deadlock_cycle_is_detected(self) -> None:
        manager = LockManager(default_timeout=1.0)
        manager.acquire(1, "a", LockMode.EXCLUSIVE)
        manager.acquire(2, "b", LockMode.EXCLUSIVE)
        acquired = threading.Event()

        def wait_for_b() -> None:
            manager.acquire(1, "b", LockMode.EXCLUSIVE)
            acquired.set()

        thread = threading.Thread(target=wait_for_b)
        thread.start()
        time.sleep(0.05)
        with self.assertRaises(DeadlockDetected):
            manager.acquire(2, "a", LockMode.EXCLUSIVE)
        manager.release_all(2)
        thread.join(timeout=1.0)
        self.assertTrue(acquired.is_set())
        manager.release_all(1)


if __name__ == "__main__":
    unittest.main()
