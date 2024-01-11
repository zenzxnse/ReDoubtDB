from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from redoubtdb import Database


class RecoveryTests(unittest.TestCase):
    def test_committed_wal_survives_unclean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = """
import os
import sys
from redoubtdb import Database
database = Database(sys.argv[1], memtable_limit_bytes=2**60)
database.execute('CREATE TABLE rows (id INTEGER PRIMARY KEY, value TEXT)')
database.execute('CREATE INDEX value_idx ON rows(value)')
database.execute("INSERT INTO rows VALUES (1, 'alpha'), (2, 'beta'), (3, 'gamma')")
os._exit(0)
"""
            environment = os.environ.copy()
            subprocess.run(
                [sys.executable, "-c", source, str(path)],
                check=True,
                env=environment,
            )
            database = Database(path, memtable_limit_bytes=2**60)
            result = database.execute("SELECT id FROM rows WHERE value = 'beta'")[0]
            self.assertEqual(result.rows, [[2]])
            plan = database.execute(
                "EXPLAIN SELECT id FROM rows WHERE value = 'beta'"
            )[0]
            self.assertTrue(any("IndexScan" in line for line in plan.plan))
            database.close()
            reopened = Database(path)
            self.assertEqual(reopened.execute("SELECT id FROM rows ORDER BY id")[0].row_count, 3)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
