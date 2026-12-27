
import unittest

from itertools import product

from src.regex_parser import parse_regex

from src.thompson import (
    build_nfa,
    build_combined_nfa,
)

from src.determinize import (
    DFA,
    determinize,
    format_state,
)

from src.token_spec import TOKEN_REGEXES


class TestDeterminization(unittest.TestCase):

    def test_single_character(self):
        """ДКА для одного символа a."""

        nfa = build_nfa(parse_regex("a"))
        dfa = determinize(nfa)

        self.assertTrue(dfa.accepts("a"))
        self.assertFalse(dfa.accepts("b"))
        self.assertFalse(dfa.accepts(""))

    def test_concatenation(self):
        """ДКА для выражения ab."""

        nfa = build_nfa(parse_regex("ab"))
        dfa = determinize(nfa)

        self.assertTrue(dfa.accepts("ab"))
        self.assertFalse(dfa.accepts("a"))
        self.assertFalse(dfa.accepts("b"))
        self.assertFalse(dfa.accepts("ba"))

    def test_alternative(self):
        """ДКА для выражения a|b."""

        nfa = build_nfa(parse_regex("a|b"))
        dfa = determinize(nfa)

        self.assertTrue(dfa.accepts("a"))
        self.assertTrue(dfa.accepts("b"))

        self.assertFalse(dfa.accepts("c"))
        self.assertFalse(dfa.accepts("ab"))

    def test_kleene_star(self):
        """ДКА для выражения a*."""

        nfa = build_nfa(parse_regex("a*"))
        dfa = determinize(nfa)

        self.assertTrue(dfa.accepts(""))
        self.assertTrue(dfa.accepts("a"))
        self.assertTrue(dfa.accepts("aa"))
        self.assertTrue(dfa.accepts("aaaa"))

        self.assertFalse(dfa.accepts("b"))

    def test_character_class(self):
        """ДКА для символьного класса [0-9]."""

        nfa = build_nfa(parse_regex("[0-9]"))
        dfa = determinize(nfa)

        self.assertTrue(dfa.accepts("0"))
        self.assertTrue(dfa.accepts("5"))
        self.assertTrue(dfa.accepts("9"))

        self.assertFalse(dfa.accepts("a"))
        self.assertFalse(dfa.accepts("10"))

    def test_all_token_expressions(self):
        """Проверка всех типов токенов."""

        nfa = build_combined_nfa(TOKEN_REGEXES)
        dfa = determinize(nfa)

        examples = {
            "IDENTIFIER": "counter123",
            "INTEGER": "12345",
            "PLUS": "+",
            "MINUS": "-",
            "STAR": "*",
            "SLASH": "/",
            "EQUAL": "==",
            "NOT_EQUAL": "!=",
            "LPAREN": "(",
            "RPAREN": ")",
            "LBRACE": "{",
            "RBRACE": "}",
            "SEMICOLON": ";",
        }

        for expected_token, text in examples.items():

            with self.subTest(token=expected_token):

                self.assertEqual(
                    dfa.match_token(text),
                    expected_token
                )

    def test_keywords_are_identifiers(self):
        """
        Ключевые слова на данном этапе
        всё ещё являются идентификаторами.
        """

        nfa = build_combined_nfa(TOKEN_REGEXES)
        dfa = determinize(nfa)

        self.assertEqual(
            dfa.match_token("if"),
            "IDENTIFIER"
        )

        self.assertEqual(
            dfa.match_token("while"),
            "IDENTIFIER"
        )

        self.assertEqual(
            dfa.match_token("return"),
            "IDENTIFIER"
        )

    def test_token_priority(self):
        """Проверка приоритета при нескольких совпадениях."""

        patterns = {
            "FIRST": "a",
            "SECOND": "a",
        }

        nfa = build_combined_nfa(patterns)
        dfa = determinize(nfa)

        self.assertEqual(
            dfa.match_token("a"),
            "FIRST"
        )

    def test_dfa_has_no_epsilon_transitions(self):
        """Проверка отсутствия epsilon-переходов."""

        nfa = build_nfa(parse_regex("a*"))
        dfa = determinize(nfa)

        for state in dfa.states:

            for symbol in dfa.transitions[state]:

                self.assertIsInstance(symbol, str)

    def test_dfa_is_complete(self):
        """Проверка полноты ДКА."""

        nfa = build_nfa(parse_regex("ab"))
        dfa = determinize(nfa)

        for state in dfa.states:

            # Для каждого символа алфавита
            # существует ровно один переход.
            self.assertEqual(
                set(dfa.transitions[state].keys()),
                set(dfa.alphabet)
            )

    def test_dead_state(self):
        """Проверка ловушки — пустого множества."""

        nfa = build_nfa(parse_regex("a"))
        dfa = determinize(nfa)

        dead_state = frozenset()

        self.assertIn(dead_state, dfa.states)

        for symbol in dfa.alphabet:

            self.assertEqual(
                dfa.transitions[dead_state][symbol],
                dead_state
            )

    def test_equivalence_between_nfa_and_dfa(self):
        """
        Проверка эквивалентности НКА и ДКА.

        Перебираем все строки над алфавитом abcx
        длины от нуля до четырех.
        """

        nfa = build_nfa(
            parse_regex("a(b|c)*")
        )

        dfa = determinize(nfa)

        alphabet = "abcx"

        for length in range(5):

            for symbols in product(
                alphabet,
                repeat=length
            ):

                text = "".join(symbols)

                with self.subTest(text=text):

                    self.assertEqual(
                        nfa.accepts(text),
                        dfa.accepts(text)
                    )

    def test_unknown_symbol(self):
        """Проверка символа, отсутствующего в алфавите."""

        nfa = build_nfa(parse_regex("a"))
        dfa = determinize(nfa)

        self.assertFalse(dfa.accepts("x"))
        self.assertFalse(dfa.accepts("abc"))

    def test_invalid_input_type(self):
        """Проверка некорректного типа входных данных."""

        nfa = build_nfa(parse_regex("a"))
        dfa = determinize(nfa)

        with self.assertRaises(TypeError):
            dfa.match_token(None)

    def test_format_state(self):
        """Проверка форматирования состояния ДКА."""

        self.assertEqual(
            format_state(frozenset({1, 2, 3})),
            "{1, 2, 3}"
        )

        self.assertEqual(
            format_state(frozenset()),
            "DEAD"
        )


if __name__ == "__main__":
    unittest.main()
