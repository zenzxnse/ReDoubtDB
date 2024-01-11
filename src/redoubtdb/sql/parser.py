"""Recursive-descent parser for the RedoubtDB SQL subset."""

from __future__ import annotations

from dataclasses import replace

from redoubtdb.errors import SQLSyntaxError
from redoubtdb.sql.ast import (
    Analyze,
    Begin,
    BinaryOp,
    Checkpoint,
    ColumnDefinition,
    ColumnRef,
    Commit,
    CreateIndex,
    CreateTable,
    Delete,
    Describe,
    Explain,
    Expression,
    FunctionCall,
    Insert,
    IsNull,
    JoinClause,
    Literal,
    OrderItem,
    Parameter,
    Rollback,
    Select,
    SelectItem,
    ShowTables,
    Star,
    Statement,
    TableRef,
    UnaryOp,
    Update,
)
from redoubtdb.sql.lexer import Token, TokenKind, lex


RESERVED = {
    "ANALYZE",
    "AND",
    "AS",
    "ASC",
    "BEGIN",
    "BY",
    "CHECKPOINT",
    "COMMIT",
    "CREATE",
    "DELETE",
    "DESC",
    "DESCRIBE",
    "EXPLAIN",
    "FALSE",
    "FROM",
    "INDEX",
    "INNER",
    "INSERT",
    "INTO",
    "IS",
    "ISOLATION",
    "JOIN",
    "LEVEL",
    "LIMIT",
    "NOT",
    "NULL",
    "ON",
    "OR",
    "ORDER",
    "PRIMARY",
    "READ",
    "REPEATABLE",
    "ROLLBACK",
    "SELECT",
    "SERIALIZABLE",
    "SET",
    "SHOW",
    "START",
    "TABLE",
    "TABLES",
    "TRANSACTION",
    "TRUE",
    "UNIQUE",
    "UPDATE",
    "VALUES",
    "WHERE",
}


class Parser:
    """Parse one token stream and report the token that broke the grammar."""

    def __init__(self, source: str) -> None:
        self.tokens = lex(source)
        self.position = 0

    @property
    def current(self) -> Token:
        return self.tokens[self.position]

    def _advance(self) -> Token:
        token = self.current
        if token.kind is not TokenKind.EOF:
            self.position += 1
        return token

    def _keyword(self, value: str) -> bool:
        return (
            self.current.kind is TokenKind.IDENTIFIER
            and self.current.value.upper() == value
        )

    def _match_keyword(self, value: str) -> bool:
        if self._keyword(value):
            self._advance()
            return True
        return False

    def _expect_keyword(self, value: str) -> None:
        if not self._match_keyword(value):
            self._error(f"expected {value}")

    def _match(self, value: str) -> bool:
        if self.current.value == value:
            self._advance()
            return True
        return False

    def _expect(self, value: str) -> None:
        if not self._match(value):
            self._error(f"expected {value!r}")

    def _error(self, message: str) -> None:
        token = self.current
        found = "end of input" if token.kind is TokenKind.EOF else repr(token.value)
        raise SQLSyntaxError(f"{message}, found {found} at {token.location()}")

    def _identifier(self) -> str:
        token = self.current
        if token.kind not in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENTIFIER}:
            self._error("expected an identifier")
        if token.kind is TokenKind.IDENTIFIER and token.value.upper() in RESERVED:
            self._error("expected an identifier")
        self._advance()
        return token.value.lower()

    def parse(self) -> list[Statement]:
        statements: list[Statement] = []
        while self.current.kind is not TokenKind.EOF:
            if self._match(";"):
                continue
            statements.append(self._statement())
            if self.current.kind is not TokenKind.EOF and not self._match(";"):
                self._error("expected ';' between statements")
        return statements

    def _statement(self) -> Statement:
        if self._match_keyword("CREATE"):
            return self._create()
        if self._match_keyword("INSERT"):
            return self._insert()
        if self._match_keyword("SELECT"):
            return self._select_after_keyword()
        if self._match_keyword("UPDATE"):
            return self._update()
        if self._match_keyword("DELETE"):
            return self._delete()
        if self._match_keyword("BEGIN"):
            return self._begin()
        if self._match_keyword("START"):
            self._expect_keyword("TRANSACTION")
            return self._begin(transaction_already_consumed=True)
        if self._match_keyword("COMMIT"):
            self._match_keyword("TRANSACTION")
            return Commit()
        if self._match_keyword("ROLLBACK"):
            self._match_keyword("TRANSACTION")
            return Rollback()
        if self._match_keyword("ANALYZE"):
            table = None
            if self.current.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENTIFIER}:
                table = self._identifier()
            return Analyze(table)
        if self._match_keyword("CHECKPOINT"):
            return Checkpoint()
        if self._match_keyword("EXPLAIN"):
            analyze = self._match_keyword("ANALYZE")
            return Explain(self._statement(), analyze)
        if self._match_keyword("SHOW"):
            self._expect_keyword("TABLES")
            return ShowTables()
        if self._match_keyword("DESCRIBE"):
            return Describe(self._identifier())
        self._error("expected a SQL statement")

    def _create(self) -> Statement:
        if self._match_keyword("TABLE"):
            return self._create_table()
        unique = self._match_keyword("UNIQUE")
        self._expect_keyword("INDEX")
        name = self._identifier()
        self._expect_keyword("ON")
        table = self._identifier()
        self._expect("(")
        column = self._identifier()
        self._expect(")")
        return CreateIndex(name, table, column, unique)

    def _create_table(self) -> CreateTable:
        name = self._identifier()
        self._expect("(")
        columns: list[ColumnDefinition] = []
        table_primary_key: str | None = None
        while True:
            if self._match_keyword("PRIMARY"):
                self._expect_keyword("KEY")
                self._expect("(")
                table_primary_key = self._identifier()
                self._expect(")")
            else:
                column_name = self._identifier()
                type_name = self._identifier().upper()
                nullable = True
                primary_key = False
                while True:
                    if self._match_keyword("PRIMARY"):
                        self._expect_keyword("KEY")
                        primary_key = True
                        nullable = False
                    elif self._match_keyword("NOT"):
                        self._expect_keyword("NULL")
                        nullable = False
                    elif self._match_keyword("NULL"):
                        nullable = True
                    else:
                        break
                columns.append(
                    ColumnDefinition(column_name, type_name, nullable, primary_key)
                )
            if not self._match(","):
                break
        self._expect(")")
        if table_primary_key is not None:
            found = False
            replaced: list[ColumnDefinition] = []
            for column in columns:
                if column.name == table_primary_key:
                    found = True
                    replaced.append(replace(column, primary_key=True, nullable=False))
                else:
                    replaced.append(column)
            if not found:
                self._error(f"primary key column {table_primary_key} is not defined")
            columns = replaced
        return CreateTable(name, tuple(columns))

    def _insert(self) -> Insert:
        self._expect_keyword("INTO")
        table = self._identifier()
        columns: tuple[str, ...] | None = None
        if self._match("("):
            names = [self._identifier()]
            while self._match(","):
                names.append(self._identifier())
            self._expect(")")
            columns = tuple(names)
        self._expect_keyword("VALUES")
        rows: list[tuple[Expression, ...]] = []
        while True:
            self._expect("(")
            values = [self._expression()]
            while self._match(","):
                values.append(self._expression())
            self._expect(")")
            rows.append(tuple(values))
            if not self._match(","):
                break
        return Insert(table, columns, tuple(rows))

    def _select_after_keyword(self) -> Select:
        items = [self._select_item()]
        while self._match(","):
            items.append(self._select_item())
        from_table: TableRef | None = None
        joins: list[JoinClause] = []
        if self._match_keyword("FROM"):
            from_table = self._table_ref()
            while self._keyword("JOIN") or self._keyword("INNER"):
                self._match_keyword("INNER")
                self._expect_keyword("JOIN")
                table = self._table_ref()
                self._expect_keyword("ON")
                joins.append(JoinClause(table, self._expression()))
        where = None
        if self._match_keyword("WHERE"):
            where = self._expression()
        order_by: list[OrderItem] = []
        if self._match_keyword("ORDER"):
            self._expect_keyword("BY")
            while True:
                expression = self._expression()
                descending = self._match_keyword("DESC")
                if not descending:
                    self._match_keyword("ASC")
                order_by.append(OrderItem(expression, descending))
                if not self._match(","):
                    break
        limit = None
        if self._match_keyword("LIMIT"):
            limit = self._expression()
        return Select(
            tuple(items),
            from_table,
            tuple(joins),
            where,
            tuple(order_by),
            limit,
        )

    def _select_item(self) -> SelectItem:
        expression = self._expression()
        alias = None
        if self._match_keyword("AS"):
            alias = self._identifier()
        elif (
            self.current.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENTIFIER}
            and self.current.value.upper() not in RESERVED
        ):
            alias = self._identifier()
        return SelectItem(expression, alias)

    def _table_ref(self) -> TableRef:
        name = self._identifier()
        alias = None
        if self._match_keyword("AS"):
            alias = self._identifier()
        elif (
            self.current.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENTIFIER}
            and self.current.value.upper() not in RESERVED
        ):
            alias = self._identifier()
        return TableRef(name, alias)

    def _update(self) -> Update:
        table = self._identifier()
        self._expect_keyword("SET")
        assignments: list[tuple[str, Expression]] = []
        while True:
            column = self._identifier()
            self._expect("=")
            assignments.append((column, self._expression()))
            if not self._match(","):
                break
        where = None
        if self._match_keyword("WHERE"):
            where = self._expression()
        return Update(table, tuple(assignments), where)

    def _delete(self) -> Delete:
        self._expect_keyword("FROM")
        table = self._identifier()
        where = None
        if self._match_keyword("WHERE"):
            where = self._expression()
        return Delete(table, where)

    def _begin(self, transaction_already_consumed: bool = False) -> Begin:
        if not transaction_already_consumed:
            self._match_keyword("TRANSACTION")
        isolation = None
        if self._match_keyword("ISOLATION"):
            self._expect_keyword("LEVEL")
            isolation = self._isolation_level()
        return Begin(isolation)

    def _isolation_level(self) -> str:
        if self._match_keyword("SERIALIZABLE"):
            return "SERIALIZABLE"
        if self._match_keyword("READ"):
            if self._match_keyword("COMMITTED"):
                return "READ COMMITTED"
            self._error("expected COMMITTED after READ")
        if self._match_keyword("REPEATABLE"):
            self._expect_keyword("READ")
            return "REPEATABLE READ"
        self._error("expected an isolation level")

    def _expression(self) -> Expression:
        return self._or()

    def _or(self) -> Expression:
        expression = self._and()
        while self._match_keyword("OR"):
            expression = BinaryOp(expression, "OR", self._and())
        return expression

    def _and(self) -> Expression:
        expression = self._not()
        while self._match_keyword("AND"):
            expression = BinaryOp(expression, "AND", self._not())
        return expression

    def _not(self) -> Expression:
        if self._match_keyword("NOT"):
            return UnaryOp("NOT", self._not())
        return self._comparison()

    def _comparison(self) -> Expression:
        expression = self._additive()
        if self.current.value in {"=", "!=", "<>", "<", "<=", ">", ">="}:
            operator = self._advance().value
            return BinaryOp(expression, "!=" if operator == "<>" else operator, self._additive())
        if self._match_keyword("IS"):
            negated = self._match_keyword("NOT")
            self._expect_keyword("NULL")
            return IsNull(expression, negated)
        return expression

    def _additive(self) -> Expression:
        expression = self._multiplicative()
        while self.current.value in {"+", "-", "||"}:
            operator = self._advance().value
            expression = BinaryOp(expression, operator, self._multiplicative())
        return expression

    def _multiplicative(self) -> Expression:
        expression = self._unary()
        while self.current.value in {"*", "/", "%"}:
            operator = self._advance().value
            expression = BinaryOp(expression, operator, self._unary())
        return expression

    def _unary(self) -> Expression:
        if self.current.value in {"+", "-"}:
            operator = self._advance().value
            return UnaryOp(operator, self._unary())
        return self._primary()

    def _primary(self) -> Expression:
        token = self.current
        if self._match("("):
            expression = self._expression()
            self._expect(")")
            return expression
        if token.kind is TokenKind.STRING:
            self._advance()
            return Literal(token.value)
        if token.kind is TokenKind.NUMBER:
            self._advance()
            value = float(token.value) if "." in token.value else int(token.value)
            return Literal(value)
        if token.kind is TokenKind.PARAMETER:
            self._advance()
            return Parameter(int(token.value))
        if self._match_keyword("NULL"):
            return Literal(None)
        if self._match_keyword("TRUE"):
            return Literal(True)
        if self._match_keyword("FALSE"):
            return Literal(False)
        if self._match("*"):
            return Star()
        if token.kind in {TokenKind.IDENTIFIER, TokenKind.QUOTED_IDENTIFIER}:
            name = self._identifier()
            if self._match("("):
                arguments: list[Expression] = []
                if not self._match(")"):
                    if self._match("*"):
                        arguments.append(Star())
                    else:
                        arguments.append(self._expression())
                        while self._match(","):
                            arguments.append(self._expression())
                    self._expect(")")
                return FunctionCall(name, tuple(arguments))
            if self._match("."):
                if self._match("*"):
                    return Star(name)
                column = self._identifier()
                return ColumnRef(column, name)
            return ColumnRef(name)
        self._error("expected an expression")


def parse_sql(source: str) -> list[Statement]:
    return Parser(source).parse()
