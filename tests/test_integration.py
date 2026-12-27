
"""
Интеграционные тесты всего проекта.

Проверяют согласованность:
НКА -> ДКА -> минимизированный ДКА -> лексер.
"""

import unittest

from itertools import product

from src.token_spec import TOKEN_REGEXES

from src.thompson import build_combined_nfa

from src.determinize import determinize

from src.hopcroft import minimize_dfa

from src.lexer import Lexer, LexerError


class TestFullPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Создаём всю цепочку автоматов один раз."""

        cls.nfa = build_combined_nfa(TOKEN_REGEXES)

        cls.dfa = determinize(cls.nfa)

        cls.minimized_dfa = minimize_dfa(cls.dfa)

        cls.lexer = Lexer(cls.minimized_dfa)

    def test_exhaustive_short_words(self):
        """
        Сравниваем результаты всех трёх автоматов.

        Перебираем все слова длины от 0 до 3
        над выбранным набором характерных символов.

        Это дополнительная практическая проверка
        эквивалентности автоматов.
        """

        alphabet = (
            "aZ_09+-*/=!(){};@"
        )

        for length in range(4):

            for symbols in product(alphabet, repeat=length):

                text = "".join(symbols)

                nfa_result = self.nfa.match_token(text)

                dfa_result = self.dfa.match_token(text)

                minimized_result = (
                    self.minimized_dfa.match_token(text)
                )

                self.assertEqual(
                    nfa_result,
                    dfa_result,
                    msg=f"НКА и ДКА различаются на {text!r}"
                )

                self.assertEqual(
                    dfa_result,
                    minimized_result,
                    msg=(
                        "ДКА и минимальный ДКА различаются "
                        f"на {text!r}"
                    )
                )

    def test_source_without_spaces(self):
        """Проверка последовательности токенов без пробелов."""

        source = "if(x!=10){return x+5;}"

        tokens = self.lexer.tokenize(source)

        expected = [
            ("IF", "if"),
            ("LPAREN", "("),
            ("IDENTIFIER", "x"),
            ("NOT_EQUAL", "!="),
            ("INTEGER", "10"),
            ("RPAREN", ")"),
            ("LBRACE", "{"),
            ("RETURN", "return"),
            ("IDENTIFIER", "x"),
            ("PLUS", "+"),
            ("INTEGER", "5"),
            ("SEMICOLON", ";"),
            ("RBRACE", "}"),
        ]

        result = [
            (token.kind, token.lexeme)
            for token in tokens
        ]

        self.assertEqual(result, expected)

    def test_keyword_prefixes(self):
        """Проверка ключевых слов и похожих идентификаторов."""

        source = (
            "if ifelse while while_ return return2"
        )

        tokens = self.lexer.tokenize(source)

        expected = [
            "IF",
            "IDENTIFIER",
            "WHILE",
            "IDENTIFIER",
            "RETURN",
            "IDENTIFIER",
        ]

        self.assertEqual(
            [token.kind for token in tokens],
            expected
        )

    def test_crlf_and_tab_positions(self):
        """
        Проверяем координаты при использовании
        Windows-переноса строк CRLF и табуляции.

        Табуляция считается одним столбцом.
        """

        source = "if\r\n\treturn x;"

        tokens = self.lexer.tokenize(source)

        positions = [
            (
                token.kind,
                token.line,
                token.column,
                token.offset
            )
            for token in tokens
        ]

        expected = [
            ("IF", 1, 1, 0),
            ("RETURN", 2, 2, 5),
            ("IDENTIFIER", 2, 9, 12),
            ("SEMICOLON", 2, 10, 13),
        ]

        self.assertEqual(positions, expected)

    def test_unicode_character_error(self):
        """Проверка ошибки на кириллическом символе."""

        with self.assertRaises(LexerError) as context:

            self.lexer.tokenize("if\n  я")

        error = context.exception

        self.assertEqual(error.character, "я")
        self.assertEqual(error.line, 2)
        self.assertEqual(error.column, 3)
        self.assertEqual(error.offset, 5)

    def test_error_after_valid_token(self):
        """Проверка позиции ошибки после распознанного токена."""

        with self.assertRaises(LexerError) as context:

            self.lexer.tokenize("name @ 12")

        error = context.exception

        self.assertEqual(error.character, "@")
        self.assertEqual(error.line, 1)
        self.assertEqual(error.column, 6)
        self.assertEqual(error.offset, 5)

    def test_incomplete_operators(self):
        """Незавершённые операторы не должны приниматься."""

        for operator in ("=", "!"):

            with self.subTest(operator=operator):

                with self.assertRaises(LexerError):

                    self.lexer.tokenize(operator)

    def test_empty_and_whitespace_input(self):
        """Пустой текст и текст из пробелов не содержат токенов."""

        examples = [
            "",
            " ",
            "     ",
            "\t",
            "\n",
            "\r\n",
            " \t\r\n  ",
        ]

        for source in examples:

            with self.subTest(source=repr(source)):

                self.assertEqual(
                    self.lexer.tokenize(source),
                    []
                )

    def test_all_token_categories(self):
        """Проверка всех предусмотренных категорий токенов."""

        source = (
            "if while return name 123 "
            "+ - * / == != ( ) { } ;"
        )

        tokens = self.lexer.tokenize(source)

        expected = [
            "IF",
            "WHILE",
            "RETURN",
            "IDENTIFIER",
            "INTEGER",
            "PLUS",
            "MINUS",
            "STAR",
            "SLASH",
            "EQUAL",
            "NOT_EQUAL",
            "LPAREN",
            "RPAREN",
            "LBRACE",
            "RBRACE",
            "SEMICOLON",
        ]

        self.assertEqual(
            [token.kind for token in tokens],
            expected
        )


if __name__ == "__main__":
    unittest.main()
    