"""Location-aware SQL tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from redoubtdb.errors import SQLSyntaxError


class TokenKind(StrEnum):
    IDENTIFIER = "IDENTIFIER"
    QUOTED_IDENTIFIER = "QUOTED_IDENTIFIER"
    NUMBER = "NUMBER"
    STRING = "STRING"
    PARAMETER = "PARAMETER"
    OPERATOR = "OPERATOR"
    PUNCTUATION = "PUNCTUATION"
    EOF = "EOF"


@dataclass(frozen=True, slots=True)
class Token:
    kind: TokenKind
    value: str
    line: int
    column: int
    offset: int

    def location(self) -> str:
        return f"line {self.line}, column {self.column}"


class Lexer:
    """Convert SQL source into tokens without relying on parser libraries."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.position = 0
        self.line = 1
        self.column = 1
        self.parameter_count = 0

    def _peek(self, distance: int = 0) -> str:
        position = self.position + distance
        return self.source[position] if position < len(self.source) else ""

    def _advance(self) -> str:
        character = self._peek()
        if not character:
            return ""
        self.position += 1
        if character == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return character

    def _token(self, kind: TokenKind, value: str, line: int, column: int, offset: int) -> Token:
        return Token(kind, value, line, column, offset)

    def _skip_space_and_comments(self) -> None:
        while True:
            while self._peek().isspace():
                self._advance()
            if self._peek() == "-" and self._peek(1) == "-":
                while self._peek() and self._peek() != "\n":
                    self._advance()
                continue
            if self._peek() == "/" and self._peek(1) == "*":
                start_line, start_column = self.line, self.column
                self._advance()
                self._advance()
                while self._peek() and not (self._peek() == "*" and self._peek(1) == "/"):
                    self._advance()
                if not self._peek():
                    raise SQLSyntaxError(
                        f"unterminated block comment at line {start_line}, column {start_column}"
                    )
                self._advance()
                self._advance()
                continue
            return

    def _quoted(self, quote: str, kind: TokenKind) -> Token:
        line, column, offset = self.line, self.column, self.position
        self._advance()
        characters: list[str] = []
        while self._peek():
            character = self._advance()
            if character == quote:
                if self._peek() == quote:
                    self._advance()
                    characters.append(quote)
                    continue
                return self._token(kind, "".join(characters), line, column, offset)
            characters.append(character)
        label = "string" if quote == "'" else "identifier"
        raise SQLSyntaxError(f"unterminated quoted {label} at line {line}, column {column}")

    def tokens(self) -> list[Token]:
        result: list[Token] = []
        while True:
            self._skip_space_and_comments()
            line, column, offset = self.line, self.column, self.position
            character = self._peek()
            if not character:
                result.append(self._token(TokenKind.EOF, "", line, column, offset))
                return result
            if character.isalpha() or character == "_":
                characters = [self._advance()]
                while self._peek().isalnum() or self._peek() in {"_", "$"}:
                    characters.append(self._advance())
                result.append(
                    self._token(
                        TokenKind.IDENTIFIER,
                        "".join(characters),
                        line,
                        column,
                        offset,
                    )
                )
                continue
            if character.isdigit():
                characters = [self._advance()]
                while self._peek().isdigit():
                    characters.append(self._advance())
                if self._peek() == "." and self._peek(1).isdigit():
                    characters.append(self._advance())
                    while self._peek().isdigit():
                        characters.append(self._advance())
                result.append(
                    self._token(TokenKind.NUMBER, "".join(characters), line, column, offset)
                )
                continue
            if character == "'":
                result.append(self._quoted("'", TokenKind.STRING))
                continue
            if character == '"':
                result.append(self._quoted('"', TokenKind.QUOTED_IDENTIFIER))
                continue
            if character == "?":
                self._advance()
                position = self.parameter_count
                self.parameter_count += 1
                result.append(
                    self._token(TokenKind.PARAMETER, str(position), line, column, offset)
                )
                continue
            pair = character + self._peek(1)
            if pair in {"<=", ">=", "!=", "<>", "||"}:
                self._advance()
                self._advance()
                result.append(self._token(TokenKind.OPERATOR, pair, line, column, offset))
                continue
            if character in {"=", "<", ">", "+", "-", "*", "/", "%"}:
                self._advance()
                result.append(
                    self._token(TokenKind.OPERATOR, character, line, column, offset)
                )
                continue
            if character in {"(", ")", ",", ";", "."}:
                self._advance()
                result.append(
                    self._token(TokenKind.PUNCTUATION, character, line, column, offset)
                )
                continue
            raise SQLSyntaxError(
                f"unexpected character {character!r} at line {line}, column {column}"
            )


def lex(source: str) -> list[Token]:
    return Lexer(source).tokens()
