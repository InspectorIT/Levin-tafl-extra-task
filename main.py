"""python main.py [файл]     - разобрать файл на токены
python main.py --tables   - показать размеры и таблицы автоматов
"""

import sys
from pathlib import Path

from dfa import determinize, minimize, print_table
from lexer import TOKENS, Lexer, LexerError
from nfa import NFA


def show_tables():
    nfa = NFA(TOKENS)
    dfa = determinize(nfa)
    small = minimize(dfa)
    print(f"Состояний: НКА {len(nfa.edges)}, ДКА {len(dfa.delta)}, "
          f"минимальный ДКА {len(small.delta)}")
    for title, automaton in (("ДКА", dfa), ("Минимальный ДКА", small)):
        print(f"\n{title}")
        print_table(automaton)


def main():
    if "--tables" in sys.argv:
        return show_tables()
    default = Path(__file__).parent / "examples" / "demo.src"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    try:
        for token in Lexer().tokenize(path.read_text(encoding="utf-8")):
            print(f"{token.kind:<12}{token.lexeme}")
    except LexerError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
