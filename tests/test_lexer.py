import unittest
from itertools import product

from dfa import determinize, minimize
from lexer import TOKENS, Lexer, LexerError
from nfa import NFA


class TestAutomata(unittest.TestCase):
    def setUp(self):
        self.nfa = NFA(TOKENS)
        self.dfa = determinize(self.nfa)
        self.small = minimize(self.dfa)

    def test_sizes(self):
        sizes = len(self.nfa.edges), len(self.dfa.delta), len(self.small.delta)
        self.assertEqual(sizes, (39, 19, 17))

    def test_equivalence(self):
        for length in range(4):
            for word in map("".join, product("aZ_09+-*/=!(){};@", repeat=length)):
                expected = self.nfa.match(word)
                self.assertEqual(self.dfa.match(word), expected, word)
                self.assertEqual(self.small.match(word), expected, word)

    def test_union_and_group(self):
        nfa = NFA({"T": "a(b|c)*"})
        small = minimize(determinize(nfa))
        for word, ok in [("a", True), ("abcb", True), ("", False), ("ba", False)]:
            self.assertEqual(small.match(word) == "T", ok, word)


class TestLexer(unittest.TestCase):
    lexer = Lexer()

    def kinds(self, text):
        return [token.kind for token in self.lexer.tokenize(text)]

    def test_all_tokens(self):
        self.assertEqual(
            self.kinds("if while return x 1 + - * / == != ( ) { } ;"),
            "IF WHILE RETURN IDENTIFIER INTEGER PLUS MINUS STAR SLASH EQUAL "
            "NOT_EQUAL LPAREN RPAREN LBRACE RBRACE SEMICOLON".split())

    def test_maximal_munch(self):
        self.assertEqual(self.kinds("ifelse return2"), ["IDENTIFIER"] * 2)
        self.assertEqual(self.kinds("123abc"), ["INTEGER", "IDENTIFIER"])

    def test_positions(self):
        tokens = self.lexer.tokenize("if\r\n\treturn x")
        self.assertEqual([(t.line, t.column) for t in tokens], [(1, 1), (2, 2), (2, 9)])

    def test_empty(self):
        self.assertEqual(self.kinds(" \t\r\n"), [])

    def test_errors(self):
        for text, column in [("=", 1), ("!", 1), ("ab @", 4), ("я", 1)]:
            with self.assertRaises(LexerError) as caught:
                self.lexer.tokenize(text)
            self.assertEqual(caught.exception.column, column, text)


if __name__ == "__main__":
    unittest.main()
