
import unittest

from itertools import product

from src.regex_parser import parse_regex

from src.thompson import (
    build_nfa,
    build_combined_nfa,
)

from src.determinize import determinize

from src.hopcroft import minimize_dfa

from src.token_spec import TOKEN_REGEXES


class TestHopcroft(unittest.TestCase):

    def test_simple_regex_equivalence(self):
        """Проверяем сохранение языка после минимизации."""

        nfa = build_nfa(
            parse_regex("a(b|c)*")
        )

        dfa = determinize(nfa)
        minimized = minimize_dfa(dfa)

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
                        minimized.accepts(text)
                    )

    def test_combined_automaton_minimization(self):
        """Проверяем ожидаемое количество состояний."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        self.assertEqual(len(nfa.states), 39)
        self.assertEqual(len(dfa.states), 19)
        self.assertEqual(len(minimized.states), 17)

    def test_all_token_types_are_preserved(self):
        """Проверяем сохранение типов токенов."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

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
                    minimized.match_token(text),
                    expected_token
                )

    def test_different_tokens_are_not_merged(self):
        """Разные типы допускающих состояний нельзя объединять."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        for block in minimized.states:

            labels = {
                dfa.accept_tokens[state]
                for state in block
                if state in dfa.accept_tokens
            }

            self.assertLessEqual(len(labels), 1)

    def test_partition_covers_all_states(self):
        """Проверяем, что все исходные состояния распределены."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        original_states = set(dfa.states)

        grouped_states = set()

        for block in minimized.states:

            # Группы должны быть непересекающимися.
            self.assertTrue(
                grouped_states.isdisjoint(block)
            )

            grouped_states.update(block)

        self.assertEqual(
            grouped_states,
            original_states
        )

    def test_minimized_dfa_is_complete(self):
        """Проверяем полноту минимизированного ДКА."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        for state in minimized.states:

            self.assertEqual(
                set(minimized.transitions[state]),
                set(minimized.alphabet)
            )

            for symbol in minimized.alphabet:

                target = minimized.transitions[state][symbol]

                self.assertIn(target, minimized.states)

    def test_all_token_strings_match_before_and_after(self):
        """Сравниваем классификацию строк до и после."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        examples = [
            "abc",
            "counter123",
            "user_name",
            "_temp",
            "123",
            "0",
            "+",
            "-",
            "*",
            "/",
            "==",
            "!=",
            "(",
            ")",
            "{",
            "}",
            ";",
            "if",
            "while",
            "return",
            "=",
            "!",
            "@",
            "123abc",
        ]

        for text in examples:

            with self.subTest(text=text):

                self.assertEqual(
                    dfa.match_token(text),
                    minimized.match_token(text)
                )

    def test_keyword_classification_is_preserved(self):
        """Ключевые слова пока классифицируются как IDENTIFIER."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        for keyword in ("if", "while", "return"):

            self.assertEqual(
                minimized.match_token(keyword),
                "IDENTIFIER"
            )

    def test_unknown_symbols_are_rejected(self):
        """Проверяем обработку неизвестных символов."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        minimized = minimize_dfa(dfa)

        self.assertIsNone(
            minimized.match_token("@")
        )

        self.assertIsNone(
            minimized.match_token("abc@123")
        )

    def test_original_dfa_is_not_modified(self):
        """Минимизация не должна менять исходный автомат."""

        nfa = build_combined_nfa(TOKEN_REGEXES)

        dfa = determinize(nfa)

        original_states = dfa.states

        original_transitions = {
            state: dict(row)
            for state, row in dfa.transitions.items()
        }

        minimize_dfa(dfa)

        self.assertEqual(dfa.states, original_states)

        self.assertEqual(
            dfa.transitions,
            original_transitions
        )


if __name__ == "__main__":
    unittest.main()
