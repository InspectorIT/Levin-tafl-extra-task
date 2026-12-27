
from pathlib import Path

from src.token_spec import TOKEN_REGEXES

from src.thompson import build_combined_nfa

from src.determinize import determinize

from src.hopcroft import minimize_dfa

from src.lexer import Lexer, format_tokens


# 1. Построение НКА.
nfa = build_combined_nfa(TOKEN_REGEXES)

# 2. Детерминизация.
dfa = determinize(nfa)

# 3. Минимизация.
minimized_dfa = minimize_dfa(dfa)

# 4. Создание лексера.
lexer = Lexer(minimized_dfa)

# 5. Чтение демонстрационной программы.
demo_path = Path(__file__).parent / "demo.src"

source = demo_path.read_text(encoding="utf-8")

# 6. Выполнение лексического анализа.
tokens = lexer.tokenize(source)

# 7. Вывод результатов.
print("=" * 50)
print("ИСХОДНЫЙ ТЕКСТ")
print("=" * 50)

print(source)

print("\n" + "=" * 50)
print("РЕЗУЛЬТАТ ЛЕКСИЧЕСКОГО АНАЛИЗА")
print("=" * 50)

print(format_tokens(tokens))

print("\nКоличество найденных токенов:", len(tokens))
