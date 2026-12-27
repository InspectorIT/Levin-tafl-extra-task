
import unittest

from src.regex_parser import parse_regex
from src.thompson import build_combined_nfa
from src.determinize import determinize
from src.hopcroft import minimize_dfa
from src.lexer import Lexer, LexerError, format_tokens

from src.token_spec import TOKEN_REGEXES


class TestLexer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Строим автомат один раз для всех тестов."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        cls.minimized_dfa = minimize_dfa(dfa)

        cls.lexer = Lexer(cls.minimized_dfa)

    def test_keywords(self):
        """Проверка всех ключевых слов."""

        tokens = self.lexer.tokenize(
            "if while return"
        )

        self.assertEqual(
            [token.kind for token in tokens],
            ["IF", "WHILE", "RETURN"]
        )

    def test_keyword_prefixes(self):
        """Ключевые слова внутри длинных идентификаторов."""

        tokens = self.lexer.tokenize(
            "ifelse while_ return2"
        )

        self.assertEqual(
            [token.kind for token in tokens],
            [
                "IDENTIFIER",
                "IDENTIFIER",
                "IDENTIFIER",
            ]
        )

    def test_identifier_variants(self):
        """Проверка различных идентификаторов."""

        tokens = self.lexer.tokenize(
            "name counter user_1 _temp"
        )

        self.assertEqual(
            [token.lexeme for token in tokens],
            ["name", "counter", "user_1", "_temp"]
        )

        self.assertTrue(
            all(
                token.kind == "IDENTIFIER"
                for token in tokens
            )
        )

    def test_integer(self):
        """Проверка целых чисел."""

        tokens = self.lexer.tokenize(
            "0 10 12345"
        )

        self.assertEqual(
            [token.kind for token in tokens],
            ["INTEGER", "INTEGER", "INTEGER"]
        )

        self.assertEqual(
            [token.lexeme for token in tokens],
            ["0", "10", "12345"]
        )

    def test_operators_maximal_munch(self):
        """Проверка операторов, состоящих из двух символов."""

        tokens = self.lexer.tokenize(
            "== != + - * /"
        )

        self.assertEqual(
            [token.kind for token in tokens],
            [
                "EQUAL",
                "NOT_EQUAL",
                "PLUS",
                "MINUS",
                "STAR",
                "SLASH",
            ]
        )

    def test_punctuation(self):
        """Проверка скобок и точки с запятой."""

        tokens = self.lexer.tokenize(
            "( ) { } ;"
        )

        self.assertEqual(
            [token.kind for token in tokens],
            [
                "LPAREN",
                "RPAREN",
                "LBRACE",
                "RBRACE",
                "SEMICOLON",
            ]
        )

    def test_longest_identifier_match(self):
        """Проверка maximal munch для идентификаторов."""

        tokens = self.lexer.tokenize(
            "ifelse counter123 user_name"
        )

        self.assertEqual(
            [token.lexeme for token in tokens],
            [
                "ifelse",
                "counter123",
                "user_name",
            ]
        )

        self.assertTrue(
            all(
                token.kind == "IDENTIFIER"
                for token in tokens
            )
        )

    def test_integer_followed_by_identifier(self):
        """Число и идентификатор распознаются отдельно."""

        tokens = self.lexer.tokenize("123abc")

        self.assertEqual(
            [(token.kind, token.lexeme) for token in tokens],
            [
                ("INTEGER", "123"),
                ("IDENTIFIER", "abc"),
            ]
        )

    def test_negative_integer(self):
        """Отрицательное число состоит из двух токенов."""

        tokens = self.lexer.tokenize("-10")

        self.assertEqual(
            [(token.kind, token.lexeme) for token in tokens],
            [
                ("MINUS", "-"),
                ("INTEGER", "10"),
            ]
        )

    def test_whitespace_is_ignored(self):
        """Проверка пропуска пробелов и переносов строк."""

        tokens = self.lexer.tokenize(
            " \t\r\n "
        )

        self.assertEqual(tokens, [])

    def test_token_positions(self):
        """Проверка строк и столбцов токенов."""

        tokens = self.lexer.tokenize(
            "if\n  return x;"
        )

        positions = [
            (token.kind, token.line, token.column)
            for token in tokens
        ]

        self.assertEqual(
            positions,
            [
                ("IF", 1, 1),
                ("RETURN", 2, 3),
                ("IDENTIFIER", 2, 10),
                ("SEMICOLON", 2, 11),
            ]
        )

    def test_empty_input(self):
        """Пустая строка не содержит токенов."""

        tokens = self.lexer.tokenize("")

        self.assertEqual(tokens, [])

    def test_unknown_character(self):
        """Неизвестный символ вызывает LexerError."""

        with self.assertRaises(LexerError) as context:
            self.lexer.tokenize("abc @ 123")

        error = context.exception

        self.assertEqual(error.character, "@")
        self.assertEqual(error.line, 1)
        self.assertEqual(error.column, 5)
        self.assertEqual(error.offset, 4)

    def test_incomplete_operators(self):
        """Неполные операторы == и != вызывают ошибку."""

        for text in ("=", "!"):

            with self.subTest(text=text):

                with self.assertRaises(LexerError):
                    self.lexer.tokenize(text)

    def test_sample_source(self):
        """Проверка полноценного фрагмента программы."""

        source = """
if (counter == 10) {
    return counter + 5;
}
"""

        tokens = self.lexer.tokenize(source)

        result = [
            (token.kind, token.lexeme)
            for token in tokens
        ]

        expected = [
            ("IF", "if"),
            ("LPAREN", "("),
            ("IDENTIFIER", "counter"),
            ("EQUAL", "=="),
            ("INTEGER", "10"),
            ("RPAREN", ")"),
            ("LBRACE", "{"),
            ("RETURN", "return"),
            ("IDENTIFIER", "counter"),
            ("PLUS", "+"),
            ("INTEGER", "5"),
            ("SEMICOLON", ";"),
            ("RBRACE", "}"),
        ]

        self.assertEqual(result, expected)

        # Дополнительно проверяем форматированный вывод.
        formatted = format_tokens(tokens)

        self.assertIn("IF           if", formatted)
        self.assertIn("IDENTIFIER   counter", formatted)
        self.assertIn("EQUAL        ==", formatted)


if __name__ == "__main__":
    unittest.main()
