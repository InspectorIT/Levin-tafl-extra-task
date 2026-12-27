
import unittest

from src.regex_parser import (
    CharSet,
    Concat,
    Alternative,
    Star,
    RegexSyntaxError,
    parse_regex,
)

from src.token_spec import TOKEN_REGEXES


class TestRegexParser(unittest.TestCase):

    def test_single_literal(self):
        """Проверка одного обычного символа."""

        result = parse_regex("a")

        expected = CharSet(frozenset({"a"}))

        self.assertEqual(result, expected)

    def test_concatenation(self):
        """Проверка последовательного соединения символов."""

        result = parse_regex("abc")

        expected = Concat((
            CharSet(frozenset({"a"})),
            CharSet(frozenset({"b"})),
            CharSet(frozenset({"c"})),
        ))

        self.assertEqual(result, expected)

    def test_alternative(self):
        """Проверка операции ИЛИ."""

        result = parse_regex("a|b")

        expected = Alternative((
            CharSet(frozenset({"a"})),
            CharSet(frozenset({"b"})),
        ))

        self.assertEqual(result, expected)

    def test_kleene_star(self):
        """Проверка операции ноль или более повторений."""

        result = parse_regex("a*")

        expected = Star(
            CharSet(frozenset({"a"}))
        )

        self.assertEqual(result, expected)

    def test_operator_precedence(self):
        """Проверка приоритета операций."""

        result = parse_regex("a|bc*")

        expected = Alternative((
            CharSet(frozenset({"a"})),
            Concat((
                CharSet(frozenset({"b"})),
                Star(
                    CharSet(frozenset({"c"}))
                ),
            )),
        ))

        self.assertEqual(result, expected)

    def test_character_class_and_ranges(self):
        """Проверка символьного класса и диапазонов."""

        result = parse_regex("[A-C0-2_]")

        expected = CharSet(
            frozenset({"A", "B", "C", "0", "1", "2", "_"})
        )

        self.assertEqual(result, expected)

    def test_escaped_special_characters(self):
        """Проверка экранирования специальных символов."""

        result = parse_regex(r"\+\*\(")

        expected = Concat((
            CharSet(frozenset({"+"})),
            CharSet(frozenset({"*"})),
            CharSet(frozenset({"("})),
        ))

        self.assertEqual(result, expected)

    def test_all_token_expressions_are_valid(self):
        """Проверка всех регулярных выражений токенов."""

        for token_name, pattern in TOKEN_REGEXES.items():
            with self.subTest(token=token_name):
                result = parse_regex(pattern)

                self.assertIsNotNone(result)

    def test_invalid_expressions(self):
        """Проверка некорректных регулярных выражений."""

        invalid_patterns = [
            "",
            "|a",
            "a|",
            "*a",
            "(ab",
            "ab)",
            "[a-z",
            "[]",
            "[z-a]",
            "\\",
        ]

        for pattern in invalid_patterns:
            with self.subTest(pattern=pattern):
                with self.assertRaises(RegexSyntaxError):
                    parse_regex(pattern)


if __name__ == "__main__":
    unittest.main()
