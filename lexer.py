"""Лексер: описание токенов и разбор по правилу maximal munch."""

from typing import NamedTuple

from dfa import determinize, minimize
from nfa import NFA

TOKENS = {
    "IDENTIFIER": r"[A-Za-z_][A-Za-z0-9_]*",
    "INTEGER": r"[0-9][0-9]*",
    "PLUS": r"\+",
    "MINUS": r"-",
    "STAR": r"\*",
    "SLASH": r"/",
    "EQUAL": r"==",
    "NOT_EQUAL": r"!=",
    "LPAREN": r"\(",
    "RPAREN": r"\)",
    "LBRACE": r"\{",
    "RBRACE": r"\}",
    "SEMICOLON": r";",
}
KEYWORDS = {"if": "IF", "while": "WHILE", "return": "RETURN"}


class Token(NamedTuple):
    kind: str
    lexeme: str
    line: int
    column: int


class LexerError(ValueError):
    def __init__(self, char, line, column):
        super().__init__(f"Неизвестный символ {char!r}: строка {line}, столбец {column}")
        self.char, self.line, self.column = char, line, column


class Lexer:
    def __init__(self):
        self.dfa = minimize(determinize(NFA(TOKENS)))

    def _longest_match(self, text, start):
        """Возвращает (токен, конец лексемы) или (None, start)."""
        state, best = 0, (None, start)
        for end in range(start, len(text)):
            state = self.dfa.delta[state].get(text[end])
            if state is None:  # символа нет в алфавите
                break
            if state in self.dfa.accept:
                best = self.dfa.accept[state], end + 1
            elif all(t == state for t in self.dfa.delta[state].values()):
                break  # ловушка
        return best

    def tokenize(self, text):
        tokens, pos = [], 0
        while pos < len(text):
            if text[pos] in " \t\r\n":
                pos += 1
                continue
            line = text.count("\n", 0, pos) + 1
            column = pos - text.rfind("\n", 0, pos)
            kind, end = self._longest_match(text, pos)
            if kind is None:
                raise LexerError(text[pos], line, column)
            lexeme = text[pos:end]
            if kind == "IDENTIFIER":
                kind = KEYWORDS.get(lexeme, kind)
            tokens.append(Token(kind, lexeme, line, column))
            pos = end
        return tokens
