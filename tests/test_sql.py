from __future__ import annotations

import unittest

from redoubtdb.errors import BindError, RedoubtError, SQLSyntaxError
from redoubtdb.execution.expressions import evaluate, predicate_matches
from redoubtdb.sql.ast import (
    BinaryOp,
    ColumnRef,
    CreateTable,
    Insert,
    Literal,
    Select,
)
from redoubtdb.sql.lexer import TokenKind, lex
from redoubtdb.sql.parser import parse_sql


class LexerTests(unittest.TestCase):
    def test_quotes_comments_and_parameters(self) -> None:
        tokens = lex(
            "SELECT \"odd name\", 'it''s', ? /* block */ FROM t -- tail\nWHERE id >= 3"
        )
        values = [token.value for token in tokens if token.kind is not TokenKind.EOF]
        self.assertEqual(
            values,
            [
                "SELECT",
                "odd name",
                ",",
                "it's",
                ",",
                "0",
                "FROM",
                "t",
                "WHERE",
                "id",
                ">=",
                "3",
            ],
        )

    def test_unterminated_string_has_location(self) -> None:
        with self.assertRaisesRegex(SQLSyntaxError, "line 1, column 8"):
            lex("SELECT 'broken")


class ParserTests(unittest.TestCase):
    def test_required_sql_subset(self) -> None:
        statements = parse_sql(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT,
                age INTEGER
            );
            CREATE INDEX age_idx ON users(age);
            SELECT name FROM users WHERE age > 25;
            """
        )
        self.assertEqual(len(statements), 3)
        self.assertIsInstance(statements[0], CreateTable)
        self.assertIsInstance(statements[2], Select)

    def test_table_level_primary_key(self) -> None:
        statement = parse_sql("CREATE TABLE t (id INTEGER, value TEXT, PRIMARY KEY(id))")[0]
        self.assertIsInstance(statement, CreateTable)
        self.assertTrue(statement.columns[0].primary_key)
        self.assertFalse(statement.columns[0].nullable)

    def test_insert_multiple_rows(self) -> None:
        statement = parse_sql("INSERT INTO t (id, value) VALUES (1, 'a'), (2, 'b')")[0]
        self.assertIsInstance(statement, Insert)
        self.assertEqual(len(statement.rows), 2)

    def test_expression_precedence(self) -> None:
        statement = parse_sql("SELECT 1 + 2 * 3 = 7 AND NOT FALSE")[0]
        self.assertIsInstance(statement, Select)
        expression = statement.items[0].expression
        self.assertIs(evaluate(expression, {}), True)

    def test_missing_separator_rejected(self) -> None:
        with self.assertRaises(SQLSyntaxError):
            parse_sql("SELECT 1 SELECT 2")


class ExpressionTests(unittest.TestCase):
    def test_three_valued_logic(self) -> None:
        self.assertIsNone(evaluate(BinaryOp(Literal(None), "=", Literal(1)), {}))
        self.assertFalse(
            predicate_matches(BinaryOp(Literal(None), "=", Literal(1)), {})
        )
        expression = parse_sql("SELECT NULL OR TRUE")[0].items[0].expression
        self.assertIs(evaluate(expression, {}), True)

    def test_ambiguous_unqualified_column(self) -> None:
        with self.assertRaisesRegex(BindError, "ambiguous"):
            evaluate(ColumnRef("id"), {"a.id": 1, "b.id": 2})

    def test_parameter_binding(self) -> None:
        expression = parse_sql("SELECT ? + 2")[0].items[0].expression
        self.assertEqual(evaluate(expression, {}, [5]), 7)
        with self.assertRaises(BindError):
            evaluate(expression, {}, [])

    def test_scalar_functions_and_null_propagation(self) -> None:
        statement = parse_sql(
            "SELECT coalesce(NULL, 'fallback'), upper('Ada'), length('λx'), abs(-7)"
        )[0]
        values = [evaluate(item.expression, {}) for item in statement.items]
        self.assertEqual(values, ["fallback", "ADA", 2, 7])
        null_expression = parse_sql("SELECT lower(NULL)")[0].items[0].expression
        self.assertIsNone(evaluate(null_expression, {}))

    def test_division_and_modulo_by_zero_are_rejected(self) -> None:
        for sql in ["SELECT 10 / 0", "SELECT 10 % 0"]:
            with self.subTest(sql=sql):
                expression = parse_sql(sql)[0].items[0].expression
                with self.assertRaisesRegex(RedoubtError, "division by zero"):
                    evaluate(expression, {})


if __name__ == "__main__":
    unittest.main()
