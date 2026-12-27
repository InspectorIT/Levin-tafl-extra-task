from src.token_spec import TOKEN_REGEXES

from src.thompson import build_combined_nfa

from src.determinize import (
    determinize,
    print_dfa,
)

from src.hopcroft import (
    minimize_dfa,
    print_minimized_dfa,
)


# 1. Построение объединённого НКА.
nfa = build_combined_nfa(TOKEN_REGEXES)

# 2. Детерминизация.
dfa = determinize(nfa)

# 3. Минимизация.
minimized_dfa = minimize_dfa(dfa)


# 4. Вывод статистики.
print("=" * 60)
print("СТАТИСТИКА АВТОМАТОВ")
print("=" * 60)

print("Количество состояний НКА:", len(nfa.states))
print("Количество состояний ДКА:", len(dfa.states))
print(
    "Количество состояний минимального ДКА:",
    len(minimized_dfa.states)
)

print(
    "Сокращение количества состояний:",
    len(dfa.states) - len(minimized_dfa.states)
)


# 5. Вывод исходного ДКА.
print_dfa(dfa)

# 6. Вывод минимизированного ДКА.
print_minimized_dfa(minimized_dfa)
