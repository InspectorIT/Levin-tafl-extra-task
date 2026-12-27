
"""
Детерминизация НКА методом подмножеств.

Каждое состояние ДКА представляет собой множество состояний НКА.

Алгоритм:
1. Вычисляем epsilon-замыкание начального состояния НКА.
2. Добавляем полученное множество как начальное состояние ДКА.
3. Для каждого найденного множества и каждого символа алфавита:
   - вычисляем move;
   - вычисляем epsilon-замыкание результата;
   - создаём новое состояние ДКА, если оно ещё не найдено.
4. Продолжаем, пока не обработаем все состояния.

Пустое множество является ловушкой:
из него по любому символу выполняется переход в него же.
"""

from collections import deque
from dataclasses import dataclass

from src.thompson import NFA


# Состояние ДКА — неизменяемое множество состояний НКА.
DFAState = frozenset[int]


# ============================================================
# Представление детерминированного конечного автомата
# ============================================================

@dataclass
class DFA:
    """
    Детерминированный конечный автомат.

    start_state:
        Начальное состояние — множество состояний НКА.

    states:
        Все состояния ДКА.

    alphabet:
        Алфавит автомата.

    transitions:
        Таблица переходов:
        transitions[state][symbol] = target_state.

    accept_tokens:
        Соответствие допускающих состояний типам токенов.

    token_order:
        Приоритет токенов при совпадении.
    """

    start_state: DFAState
    states: frozenset[DFAState]
    alphabet: frozenset[str]

    transitions: dict[
        DFAState,
        dict[str, DFAState]
    ]

    accept_tokens: dict[DFAState, str]
    token_order: tuple[str, ...]

    # --------------------------------------------------------
    # Проверка принадлежности строки автомату
    # --------------------------------------------------------

    def match_token(self, text: str) -> str | None:
        """
        Проверяет, соответствует ли вся строка одному токену.

        Возвращает тип токена или None.

        На данном этапе проверяется вся строка целиком.
        Maximal munch будет реализован позже в lexer.py.
        """

        if not isinstance(text, str):
            raise TypeError(
                "Входной текст должен быть строкой."
            )

        current_state = self.start_state

        for symbol in text:

            # Символ не принадлежит алфавиту автомата.
            if symbol not in self.alphabet:
                return None

            current_state = self.transitions[
                current_state
            ][symbol]

        return self.accept_tokens.get(current_state)

    def accepts(self, text: str) -> bool:
        """Проверяет, принимает ли автомат всю строку."""

        return self.match_token(text) is not None


# ============================================================
# Детерминизация методом подмножеств
# ============================================================

def determinize(nfa: NFA) -> DFA:
    """
    Преобразует НКА в полный ДКА методом подмножеств.

    В результате:
    - отсутствуют epsilon-переходы;
    - каждый переход детерминирован;
    - каждое состояние имеет переход по каждому символу
      алфавита;
    - пустое множество становится ловушкой.

    Алфавит берётся из всех обычных переходов исходного НКА.
    """

    if not nfa.states:
        raise ValueError(
            "НКА должен содержать хотя бы одно состояние."
        )

    # --------------------------------------------------------
    # Шаг 1. Получаем алфавит НКА.
    #
    # None обозначает epsilon, поэтому его исключаем.
    # --------------------------------------------------------

    alphabet = frozenset(
        symbol
        for state_transitions in nfa.transitions.values()
        for symbol in state_transitions
        if symbol is not None
    )

    # --------------------------------------------------------
    # Шаг 2. Начальное состояние ДКА.
    #
    # Это epsilon-замыкание начального состояния НКА.
    # --------------------------------------------------------

    start_state = frozenset(
        nfa.epsilon_closure({nfa.start_state})
    )

    # Список состояний, которые ещё необходимо обработать.
    queue = deque([start_state])

    # Все уже найденные состояния ДКА.
    discovered = {start_state}

    # Таблица переходов нового автомата.
    transitions = {}

    # Допускающие состояния и соответствующие им токены.
    accept_tokens = {}

    # Сортируем алфавит для воспроизводимого результата.
    ordered_alphabet = sorted(alphabet)

    # --------------------------------------------------------
    # Шаг 3. Основной цикл алгоритма.
    # --------------------------------------------------------

    while queue:

        current_state = queue.popleft()

        # Создаём строку переходов для текущего состояния.
        transitions[current_state] = {}

        # ----------------------------------------------------
        # Определяем, является ли текущее состояние
        # допускающим.
        #
        # Оно допускающее, если множество содержит хотя бы
        # одно допускающее состояние исходного НКА.
        # ----------------------------------------------------

        accepting_token = nfa.accepting_token(
            current_state
        )

        if accepting_token is not None:
            accept_tokens[current_state] = accepting_token

        # ----------------------------------------------------
        # Шаг 4. Обрабатываем каждый символ алфавита.
        # ----------------------------------------------------

        for symbol in ordered_alphabet:

            # Выполняем один переход по символу.
            moved_states = nfa.move(
                current_state,
                symbol
            )

            # Вычисляем epsilon-замыкание результата.
            next_state = frozenset(
                nfa.epsilon_closure(moved_states)
            )

            # Сохраняем переход.
            transitions[current_state][symbol] = next_state

            # Если нашли новое состояние, добавляем
            # его в очередь для дальнейшей обработки.
            if next_state not in discovered:

                discovered.add(next_state)
                queue.append(next_state)

    # --------------------------------------------------------
    # Шаг 5. Возвращаем полный ДКА.
    # --------------------------------------------------------

    return DFA(
        start_state=start_state,
        states=frozenset(discovered),
        alphabet=alphabet,
        transitions=transitions,
        accept_tokens=accept_tokens,
        token_order=nfa.token_order
    )


# ============================================================
# Вспомогательная функция для печати ДКА
# ============================================================


def format_state(state: DFAState) -> str:
    """Преобразует множество состояний в удобную строку."""

    if not state:
        return "DEAD"

    values = sorted(state)

    return "{" + ", ".join(map(str, values)) + "}"


def _format_symbol_group(symbols: list[str]) -> str:
    """
    Компактно отображает группы символов.

    Например:
        ['0', '1', ..., '9'] -> '0'-'9'
        ['A', 'B', ..., 'Z'] -> 'A'-'Z'
    """

    ordered = sorted(symbols, key=ord)
    result = []

    i = 0

    while i < len(ordered):

        category = None
        char = ordered[i]

        if "0" <= char <= "9":
            category = "digit"
        elif "A" <= char <= "Z":
            category = "upper"
        elif "a" <= char <= "z":
            category = "lower"

        j = i

        # Объединяем последовательные цифры или буквы.
        if category is not None:

            while j + 1 < len(ordered):

                next_char = ordered[j + 1]

                if category == "digit":
                    same_category = "0" <= next_char <= "9"
                elif category == "upper":
                    same_category = "A" <= next_char <= "Z"
                else:
                    same_category = "a" <= next_char <= "z"

                if (
                    not same_category
                    or ord(next_char) != ord(ordered[j]) + 1
                ):
                    break

                j += 1

        # Если нашли диапазон минимум из трёх символов.
        if j - i >= 2:
            result.append(
                f"{ordered[i]!r}-{ordered[j]!r}"
            )

        else:
            for index in range(i, j + 1):
                result.append(repr(ordered[index]))

        i = j + 1

    return ", ".join(result)


def print_dfa(dfa: DFA) -> None:
    """
    Выводит ДКА в компактном и читаемом формате.

    Состояния обозначаются S0, S1, S2 и т.д.
    Переходы с одинаковым результатом группируются.

    Неуказанные символы алфавита ведут в DEAD.
    """

    # Начальное состояние выводим первым.
    ordered_states = [dfa.start_state]

    # Остальные состояния сортируем.
    remaining_states = sorted(
        (state for state in dfa.states
         if state != dfa.start_state),
        key=lambda state: (
            not bool(state),
            tuple(sorted(state))
        )
    )

    ordered_states.extend(remaining_states)

    # Присваиваем каждому состоянию короткое имя.
    state_names = {
        state: f"S{index}"
        for index, state in enumerate(ordered_states)
    }

    print("\nСОСТОЯНИЯ ДКА")
    print("=" * 60)

    print("Количество состояний:", len(dfa.states))
    print("Допускающих состояний:", len(dfa.accept_tokens))
    print("Размер алфавита:", len(dfa.alphabet))
    print("Начальное состояние:", state_names[dfa.start_state])

    for state in ordered_states:

        name = state_names[state]

        details = []

        if state == dfa.start_state:
            details.append("START")

        if state in dfa.accept_tokens:
            details.append(
                f"ACCEPT: {dfa.accept_tokens[state]}"
            )

        suffix = (
            " [" + ", ".join(details) + "]"
            if details else ""
        )

        print(
            f"{name} = {format_state(state)}{suffix}"
        )

    print("\nПЕРЕХОДЫ")
    print("=" * 60)

    for state in ordered_states:

        name = state_names[state]

        print(f"\n{name}:")

        # Для ловушки все переходы ведут обратно в неё.
        if not state:
            print("  Все символы алфавита -> DEAD")
            continue

        # Группируем символы по состоянию назначения.
        grouped_transitions = {}

        for symbol, target in dfa.transitions[state].items():

            # Переходы в пустое множество
            # будем отображать общей строкой DEAD.
            if not target:
                continue

            grouped_transitions.setdefault(
                target, []
            ).append(symbol)

        # Выводим сгруппированные переходы.
        for target, symbols in sorted(
            grouped_transitions.items(),
            key=lambda item: state_names[item[0]]
        ):

            symbol_group = _format_symbol_group(symbols)

            print(
                f"  {symbol_group} -> {state_names[target]}"
            )

        print("  Остальные символы алфавита -> DEAD")
