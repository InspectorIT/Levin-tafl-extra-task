
import unittest

from src.regex_parser import parse_regex
from src.thompson import (
    build_nfa,
    build_combined_nfa,
)

from src.token_spec import TOKEN_REGEXES


class TestThompson(unittest.TestCase):

    def test_single_character(self):
        """НКА для одного символа."""

        nfa = build_nfa(parse_regex("a"))

        self.assertTrue(nfa.accepts("a"))
        self.assertFalse(nfa.accepts("b"))
        self.assertFalse(nfa.accepts(""))

        self.assertEqual(len(nfa.states), 2)

    def test_concatenation(self):
        """НКА для конкатенации ab."""

        nfa = build_nfa(parse_regex("ab"))

        self.assertTrue(nfa.accepts("ab"))
        self.assertFalse(nfa.accepts("a"))
        self.assertFalse(nfa.accepts("b"))
        self.assertFalse(nfa.accepts("ba"))

    def test_alternative(self):
        """НКА для альтернативы a|b."""

        nfa = build_nfa(parse_regex("a|b"))

        self.assertTrue(nfa.accepts("a"))
        self.assertTrue(nfa.accepts("b"))

        self.assertFalse(nfa.accepts("c"))
        self.assertFalse(nfa.accepts("ab"))

    def test_kleene_star(self):
        """НКА для a*: ноль или более повторений."""

        nfa = build_nfa(parse_regex("a*"))

        self.assertTrue(nfa.accepts(""))
        self.assertTrue(nfa.accepts("a"))
        self.assertTrue(nfa.accepts("aa"))
        self.assertTrue(nfa.accepts("aaa"))

        self.assertFalse(nfa.accepts("b"))
        self.assertFalse(nfa.accepts("ab"))

    def test_character_class(self):
        """НКА для символьного класса [0-9]."""

        nfa = build_nfa(parse_regex("[0-9]"))

        self.assertTrue(nfa.accepts("0"))
        self.assertTrue(nfa.accepts("5"))
        self.assertTrue(nfa.accepts("9"))

        self.assertFalse(nfa.accepts("a"))
        self.assertFalse(nfa.accepts("10"))

    def test_escaped_symbols(self):
        """НКА для экранированных специальных символов."""

        nfa = build_nfa(parse_regex(r"\+\*"))

        self.assertTrue(nfa.accepts("+*"))
        self.assertFalse(nfa.accepts("+"))
        self.assertFalse(nfa.accepts("*"))
        self.assertFalse(nfa.accepts("++"))

    def test_complex_expression(self):
        """НКА для выражения a(b|c)*."""

        nfa = build_nfa(parse_regex("a(b|c)*"))

        self.assertTrue(nfa.accepts("a"))
        self.assertTrue(nfa.accepts("ab"))
        self.assertTrue(nfa.accepts("ac"))
        self.assertTrue(nfa.accepts("abc"))
        self.assertTrue(nfa.accepts("abcbcc"))

        self.assertFalse(nfa.accepts(""))
        self.assertFalse(nfa.accepts("b"))
        self.assertFalse(nfa.accepts("ba"))

    def test_epsilon_closure(self):
        """Проверка вычисления epsilon-замыкания."""

        nfa = build_nfa(parse_regex("a*"))

        closure = nfa.epsilon_closure(
            {nfa.start_state}
        )

        # Начальное состояние входит в замыкание.
        self.assertIn(nfa.start_state, closure)

        # Благодаря epsilon-переходам пустая строка принимается.
        self.assertTrue(nfa.accepts(""))

    def test_combined_nfa(self):
        """Построение одного НКА для всех токенов."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        self.assertEqual(
            nfa.match_token("counter123"),
            "IDENTIFIER"
        )

        self.assertEqual(
            nfa.match_token("user_name"),
            "IDENTIFIER"
        )

        self.assertEqual(
            nfa.match_token("12345"),
            "INTEGER"
        )

        self.assertEqual(
            nfa.match_token("=="),
            "EQUAL"
        )

        self.assertEqual(
            nfa.match_token("!="),
            "NOT_EQUAL"
        )

        self.assertEqual(
            nfa.match_token("+"),
            "PLUS"
        )

        self.assertIsNone(
            nfa.match_token("@")
        )

    def test_keyword_is_initially_identifier(self):
        """
        Ключевые слова пока распознаются как идентификаторы.

        Их специальная классификация будет реализована в lexer.py.
        """

        nfa = build_combined_nfa(TOKEN_REGEXES)

        self.assertEqual(
            nfa.match_token("if"),
            "IDENTIFIER"
        )

        self.assertEqual(
            nfa.match_token("while"),
            "IDENTIFIER"
        )

        self.assertEqual(
            nfa.match_token("return"),
            "IDENTIFIER"
        )

    def test_token_priority(self):
        """Проверка приоритета при совпадении двух токенов."""

        patterns = {
            "FIRST": "a",
            "SECOND": "a",
        }

        nfa = build_combined_nfa(patterns)

        # FIRST объявлен раньше, поэтому имеет больший приоритет.
        self.assertEqual(
            nfa.match_token("a"),
            "FIRST"
        )

    def test_empty_token_collection(self):
        """Пустой набор токенов недопустим."""

        with self.assertRaises(ValueError):
            build_combined_nfa({})


if __name__ == "__main__":
    unittest.main()
