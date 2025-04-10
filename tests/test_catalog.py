from __future__ import annotations

import unittest

from redoubtdb.catalog import ColumnSchema, DataType, TableSchema
from redoubtdb.errors import CatalogError, ConstraintViolation


class CatalogSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = TableSchema(
            id=1,
            name="users",
            columns=[
                ColumnSchema("id", DataType.INTEGER, nullable=False, primary_key=True),
                ColumnSchema("name", DataType.TEXT, nullable=False),
                ColumnSchema("active", DataType.BOOLEAN),
            ],
        )

    def test_row_validation_normalizes_column_order(self) -> None:
        row = self.schema.validate_row({"active": True, "name": "Ada", "id": 1})
        self.assertEqual(list(row), ["id", "name", "active"])

    def test_boolean_is_not_accepted_as_an_integer(self) -> None:
        with self.assertRaisesRegex(ConstraintViolation, "expects INTEGER"):
            self.schema.validate_row({"id": True, "name": "Ada"})

    def test_unknown_and_missing_columns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ConstraintViolation, "unknown columns"):
            self.schema.validate_row({"id": 1, "name": "Ada", "extra": 2})
        with self.assertRaisesRegex(ConstraintViolation, "cannot be NULL"):
            self.schema.validate_row({"id": 1})

    def test_type_names_are_case_insensitive(self) -> None:
        self.assertIs(DataType.parse("integer"), DataType.INTEGER)
        with self.assertRaisesRegex(CatalogError, "unsupported type"):
            DataType.parse("decimal")


if __name__ == "__main__":
    unittest.main()
