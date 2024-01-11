from __future__ import annotations

import tempfile
import unittest

from redoubtdb import Database
from redoubtdb.errors import BindError, ConstraintViolation, TransactionError


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Database(
            self.temporary.name,
            memtable_limit_bytes=2048,
            wal_segment_size=4096,
        )

    def tearDown(self) -> None:
        self.database.close()
        self.temporary.cleanup()

    def create_users(self) -> None:
        self.database.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER)"
        )

    def test_required_example_uses_index(self) -> None:
        self.create_users()
        self.database.execute(
            "INSERT INTO users VALUES (1, 'Ada', 37), (2, 'Linus', 24), (3, 'Grace', 30)"
        )
        self.database.execute("CREATE INDEX age_idx ON users(age)")
        result = self.database.execute(
            "SELECT name FROM users WHERE age > 25 ORDER BY name"
        )[0]
        self.assertEqual(result.rows, [["Ada"], ["Grace"]])
        plan = self.database.execute(
            "EXPLAIN SELECT name FROM users WHERE age > 25"
        )[0]
        self.assertTrue(any("IndexScan" in line for line in plan.plan))

    def test_primary_key_lookup_plan(self) -> None:
        self.create_users()
        self.database.execute("INSERT INTO users VALUES (1, 'Ada', 37)")
        plan = self.database.execute(
            "EXPLAIN SELECT name FROM users WHERE id = ?",
            [1],
        )[0]
        self.assertTrue(any("PrimaryKeyLookup" in line for line in plan.plan))
        self.assertEqual(
            self.database.execute("SELECT name FROM users WHERE id = ?", [1])[0].rows,
            [["Ada"]],
        )

    def test_update_delete_and_null_semantics(self) -> None:
        self.create_users()
        self.database.execute(
            "INSERT INTO users VALUES (1, 'Ada', 37), (2, 'Unknown', NULL)"
        )
        updated = self.database.execute(
            "UPDATE users SET age = age + 1, name = upper(name) WHERE id = 1"
        )[0]
        self.assertEqual(updated.row_count, 1)
        self.assertEqual(
            self.database.execute("SELECT name, age FROM users WHERE id = 1")[0].rows,
            [["ADA", 38]],
        )
        self.assertEqual(
            self.database.execute("SELECT id FROM users WHERE age = NULL")[0].rows,
            [],
        )
        self.assertEqual(
            self.database.execute("SELECT id FROM users WHERE age IS NULL")[0].rows,
            [[2]],
        )
        deleted = self.database.execute("DELETE FROM users WHERE id = 2")[0]
        self.assertEqual(deleted.row_count, 1)

    def test_scalar_aggregates(self) -> None:
        self.create_users()
        self.database.execute(
            "INSERT INTO users VALUES (1, 'Ada', 37), (2, 'Linus', 24), (3, 'Unknown', NULL)"
        )
        result = self.database.execute(
            "SELECT count(*) AS rows, count(age) AS ages, "
            "sum(age) AS total, avg(age) AS mean, min(age) AS low, max(age) AS high "
            "FROM users"
        )[0]
        self.assertEqual(result.columns, ["rows", "ages", "total", "mean", "low", "high"])
        self.assertEqual(result.rows, [[3, 2, 61, 30.5, 24, 37]])

    def test_hash_join_and_ambiguous_binding(self) -> None:
        self.database.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        self.database.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, total INTEGER)"
        )
        self.database.execute("INSERT INTO users VALUES (1, 'Ada'), (2, 'Grace')")
        self.database.execute(
            "INSERT INTO orders VALUES (10, 1, 50), (11, 1, 70), (12, 2, 40)"
        )
        sql = (
            "SELECT u.name, o.total FROM users u "
            "JOIN orders o ON u.id = o.user_id "
            "WHERE o.total > 45 ORDER BY o.total DESC"
        )
        self.assertEqual(
            self.database.execute(sql)[0].rows,
            [["Ada", 70], ["Ada", 50]],
        )
        plan = self.database.execute("EXPLAIN " + sql)[0]
        self.assertTrue(any("HashJoin" in line for line in plan.plan))
        with self.assertRaisesRegex(BindError, "ambiguous"):
            self.database.execute("SELECT id FROM users u JOIN orders o ON u.id=o.user_id")

    def test_unique_secondary_index(self) -> None:
        self.database.execute(
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, email TEXT NOT NULL)"
        )
        self.database.execute("CREATE UNIQUE INDEX email_uq ON accounts(email)")
        self.database.execute("INSERT INTO accounts VALUES (1, 'a@example.test')")
        with self.assertRaises(ConstraintViolation):
            self.database.execute("INSERT INTO accounts VALUES (2, 'a@example.test')")

    def test_analyze_show_describe_and_checkpoint(self) -> None:
        self.create_users()
        self.database.execute("INSERT INTO users VALUES (1, 'Ada', 37), (2, 'Linus', 24)")
        analyzed = self.database.execute("ANALYZE users")[0]
        self.assertEqual(analyzed.row_count, 2)
        shown = self.database.execute("SHOW TABLES")[0]
        self.assertEqual(shown.rows[0][3], 2)
        described = self.database.execute("DESCRIBE users")[0]
        self.assertEqual(described.rows[0][:2], ["id", "INTEGER"])
        checkpoint = self.database.execute("CHECKPOINT")[0]
        self.assertEqual(checkpoint.row_count, 1)

    def test_statistics_can_prefer_sequential_scan(self) -> None:
        self.database.execute(
            "CREATE TABLE measured (id INTEGER PRIMARY KEY, value INTEGER)"
        )
        values = ",".join(f"({number}, {number})" for number in range(100))
        self.database.execute(f"INSERT INTO measured VALUES {values}")
        self.database.execute("CREATE INDEX value_idx ON measured(value)")
        self.database.execute("ANALYZE measured")
        broad = self.database.execute(
            "EXPLAIN SELECT id FROM measured WHERE value >= 0"
        )[0]
        selective = self.database.execute(
            "EXPLAIN SELECT id FROM measured WHERE value = 50"
        )[0]
        self.assertTrue(any("SeqScan" in line for line in broad.plan))
        self.assertTrue(any("IndexScan" in line for line in selective.plan))

    def test_ddl_rejected_in_transaction(self) -> None:
        with self.database.session() as session:
            session.execute("BEGIN")
            with self.assertRaises(TransactionError):
                session.execute("CREATE TABLE bad (id INTEGER PRIMARY KEY)")
            session.execute("ROLLBACK")

    def test_constraints(self) -> None:
        self.create_users()
        with self.assertRaises(ConstraintViolation):
            self.database.execute("INSERT INTO users VALUES (NULL, 'Ada', 37)")
        with self.assertRaises(ConstraintViolation):
            self.database.execute("INSERT INTO users VALUES (1, NULL, 37)")


if __name__ == "__main__":
    unittest.main()
