
"""
Минимизация детерминированного конечного автомата
алгоритмом Хопкрофта.

Особенность реализации:
ДКА имеет допускающие состояния с выходными метками токенов.

Поэтому состояния с разными типами токенов
не должны объединяться.

Начальное разбиение:
- недопускающие состояния;
- допускающие состояния IDENTIFIER;
- допускающие состояния INTEGER;
- допускающие состояния каждого другого токена.

После стабилизации разбиения строится минимальный ДКА.
"""

from collections import deque
from dataclasses import dataclass

from src.determinize import DFA, DFAState, format_state


# Одно состояние минимизированного ДКА —
# множество эквивалентных состояний исходного ДКА.
DFAGroup = frozenset[DFAState]


# ============================================================
# Представление минимизированного ДКА
# ============================================================

@dataclass
class MinimizedDFA:
    """
    Минимизированный детерминированный конечный автомат.

    start_state:
        Начальная группа исходных состояний.

    states:
        Все группы эквивалентных состояний.

    alphabet:
        Алфавит автомата.

    transitions:
        Таблица переходов:
        transitions[group][symbol] = next_group.

    accept_tokens:
        Тип токена для каждой допускающей группы.

    token_order:
        Приоритет токенов.
    """

    start_state: DFAGroup

    states: frozenset[DFAGroup]

    alphabet: frozenset[str]

    transitions: dict[
        DFAGroup,
        dict[str, DFAGroup]
    ]

    accept_tokens: dict[DFAGroup, str]

    token_order: tuple[str, ...]

    # --------------------------------------------------------
    # Проверка строки
    # --------------------------------------------------------

    def match_token(self, text: str) -> str | None:
        """
        Проверяет полное совпадение строки с токеном.

        Возвращает тип токена или None.
        """

        if not isinstance(text, str):
            raise TypeError(
                "Входной текст должен быть строкой."
            )

        current_state = self.start_state

        for symbol in text:

            if symbol not in self.alphabet:
                return None

            current_state = self.transitions[
                current_state
            ][symbol]

        return self.accept_tokens.get(current_state)

    def accepts(self, text: str) -> bool:
        """Проверяет принятие строки."""

        return self.match_token(text) is not None


# ============================================================
# Служебные функции
# ============================================================

def _block_key(block: DFAGroup) -> tuple:
    """
    Формирует ключ сортировки группы.

    Нужен для воспроизводимого порядка результатов.
    """

    return tuple(
        sorted(
            tuple(sorted(state))
            for state in block
        )
    )


def _validate_dfa(dfa: DFA) -> None:
    """
    Проверяет корректность исходного полного ДКА.

    Проверяем:
    - существование начального состояния;
    - наличие таблицы переходов для всех состояний;
    - наличие всех переходов по алфавиту;
    - принадлежность целевых состояний автомату.
    """

    if not dfa.states:
        raise ValueError(
            "ДКА должен содержать хотя бы одно состояние."
        )

    if dfa.start_state not in dfa.states:
        raise ValueError(
            "Начальное состояние отсутствует в ДКА."
        )

    for state in dfa.states:

        if state not in dfa.transitions:
            raise ValueError(
                f"Нет таблицы переходов для {state}."
            )

        row = dfa.transitions[state]

        if set(row) != set(dfa.alphabet):
            raise ValueError(
                f"Некорректная таблица переходов для {state}."
            )

        for symbol in dfa.alphabet:

            target = row[symbol]

            if target not in dfa.states:
                raise ValueError(
                    f"Переход по {symbol!r} ведёт "
                    f"в неизвестное состояние."
                )


# ============================================================
# Начальное разбиение
# ============================================================

def _initial_partition(dfa: DFA) -> set[DFAGroup]:
    """
    Создаёт начальное разбиение.

    Каждому типу токена соответствует отдельный блок.

    Все недопускающие состояния входят в один блок.
    """

    groups_by_token = {}

    for state in dfa.states:

        token = dfa.accept_tokens.get(state)

        groups_by_token.setdefault(
            token, set()
        ).add(state)

    partition = set()

    # Сначала добавляем недопускающие состояния.
    if None in groups_by_token:

        partition.add(
            frozenset(groups_by_token[None])
        )

    # Добавляем группы токенов в установленном порядке.
    for token in dfa.token_order:

        if token in groups_by_token:

            partition.add(
                frozenset(groups_by_token[token])
            )

    # На случай, если автомат содержит метки,
    # не перечисленные в token_order.
    extra_tokens = (
        set(groups_by_token)
        - {None}
        - set(dfa.token_order)
    )

    for token in sorted(extra_tokens):

        partition.add(
            frozenset(groups_by_token[token])
        )

    return partition


# ============================================================
# Основной алгоритм Хопкрофта
# ============================================================

def minimize_dfa(dfa: DFA) -> MinimizedDFA:
    """
    Выполняет минимизацию ДКА алгоритмом Хопкрофта.

    Используется уточнение разбиения состояний.

    Для каждой группы A и каждого символа c:

        X = {q | delta(q, c) принадлежит A}

    Каждая группа Y, пересекающаяся одновременно с X
    и его дополнением, разделяется на две части:

        Y1 = Y пересечение X
        Y2 = Y \ X

    Работа продолжается до стабилизации разбиения.
    """

    _validate_dfa(dfa)

    # --------------------------------------------------------
    # Шаг 1. Создаём начальное разбиение.
    # --------------------------------------------------------

    partition = _initial_partition(dfa)

    # Рабочая очередь содержит группы,
    # которые необходимо использовать как сплиттеры.
    worklist = deque(
        sorted(partition, key=_block_key)
    )

    # Дополнительное множество помогает быстро проверять,
    # находится ли группа в очереди.
    in_worklist = set(partition)

    ordered_alphabet = sorted(dfa.alphabet)

    # --------------------------------------------------------
    # Шаг 2. Уточняем разбиение.
    # --------------------------------------------------------

    while worklist:

        splitter = worklist.popleft()

        # Если группа ранее была разделена,
        # пропускаем устаревшую запись очереди.
        if splitter not in in_worklist:
            continue

        in_worklist.remove(splitter)

        # Рассматриваем каждый символ алфавита.
        for symbol in ordered_alphabet:

            # ------------------------------------------------
            # Вычисляем множество X:
            #
            # X = {q | delta(q, symbol) принадлежит splitter}
            # ------------------------------------------------

            predecessors = frozenset(
                state
                for state in dfa.states
                if dfa.transitions[state][symbol] in splitter
            )

            # Проверяем все текущие блоки.
            current_blocks = sorted(
                partition,
                key=_block_key
            )

            for block in current_blocks:

                # ------------------------------------------------
                # Разбиваем блок на две части.
                # ------------------------------------------------

                intersection = block & predecessors

                difference = block - predecessors

                # Если одна часть пуста, разделение не нужно.
                if not intersection or not difference:
                    continue

                # ------------------------------------------------
                # Шаг 3. Обновляем разбиение.
                # ------------------------------------------------

                partition.remove(block)

                partition.add(intersection)
                partition.add(difference)

                # ------------------------------------------------
                # Обновляем очередь сплиттеров.
                # ------------------------------------------------

                if block in in_worklist:

                    # Если старый блок находился в очереди,
                    # заменяем его обеими новыми частями.

                    in_worklist.remove(block)

                    for new_block in (
                        intersection,
                        difference
                    ):

                        if new_block not in in_worklist:

                            worklist.append(new_block)
                            in_worklist.add(new_block)

                else:

                    # Если старого блока в очереди не было,
                    # добавляем только меньшую часть.

                    if len(intersection) <= len(difference):
                        smaller_block = intersection
                    else:
                        smaller_block = difference

                    if smaller_block not in in_worklist:

                        worklist.append(smaller_block)
                        in_worklist.add(smaller_block)

    # --------------------------------------------------------
    # Шаг 4. Разбиение стабилизировано.
    #
    # Теперь строим новый минимизированный ДКА.
    # --------------------------------------------------------

    ordered_blocks = sorted(
        partition,
        key=_block_key
    )

    # Для каждого исходного состояния запоминаем,
    # в какую группу оно вошло.
    state_to_block = {}

    for block in ordered_blocks:

        for state in block:

            state_to_block[state] = block

    # Начальное состояние нового автомата —
    # группа, содержащая начальное состояние исходного ДКА.
    minimized_start = state_to_block[dfa.start_state]

    # --------------------------------------------------------
    # Шаг 5. Формируем допускающие состояния.
    # --------------------------------------------------------

    minimized_accept_tokens = {}

    for block in ordered_blocks:

        labels = {
            dfa.accept_tokens[state]
            for state in block
            if state in dfa.accept_tokens
        }

        # Разные типы токенов объединять запрещено.
        if len(labels) > 1:

            raise RuntimeError(
                "В одной группе оказались разные типы токенов."
            )

        if labels:

            minimized_accept_tokens[block] = next(
                iter(labels)
            )

    # --------------------------------------------------------
    # Шаг 6. Формируем таблицу переходов.
    # --------------------------------------------------------

    minimized_transitions = {}

    for block in ordered_blocks:

        minimized_transitions[block] = {}

        # Выбираем представителя группы.
        representative = min(
            block,
            key=lambda state: tuple(sorted(state))
        )

        for symbol in ordered_alphabet:

            # Переход представителя.
            target = dfa.transitions[
                representative
            ][symbol]

            # Находим группу, куда попадает переход.
            target_block = state_to_block[target]

            # Проверяем, что все состояния блока
            # ведут в одну и ту же группу.
            for state in block:

                other_target = dfa.transitions[
                    state
                ][symbol]

                if state_to_block[other_target] != target_block:

                    raise RuntimeError(
                        "Разбиение не стабилизировалось: "
                        "обнаружены разные переходы."
                    )

            minimized_transitions[block][symbol] = target_block

    # --------------------------------------------------------
    # Шаг 7. Возвращаем минимизированный ДКА.
    # --------------------------------------------------------

    return MinimizedDFA(
        start_state=minimized_start,
        states=frozenset(ordered_blocks),
        alphabet=dfa.alphabet,
        transitions=minimized_transitions,
        accept_tokens=minimized_accept_tokens,
        token_order=dfa.token_order
    )


# ============================================================
# Вывод минимизированного ДКА
# ============================================================

def print_minimized_dfa(dfa: MinimizedDFA) -> None:
    """
    Выводит состояния и таблицу переходов
    минимизированного ДКА.
    """

    ordered_blocks = [dfa.start_state]

    remaining = sorted(
        (
            block
            for block in dfa.states
            if block != dfa.start_state
        ),
        key=_block_key
    )

    ordered_blocks.extend(remaining)

    state_names = {
        block: f"M{index}"
        for index, block in enumerate(ordered_blocks)
    }

    print("\nМИНИМИЗИРОВАННЫЙ ДКА")
    print("=" * 60)

    print("Количество состояний:", len(dfa.states))
    print(
        "Допускающих состояний:",
        len(dfa.accept_tokens)
    )

    print(
        "Начальное состояние:",
        state_names[dfa.start_state]
    )

    print("\nСОСТОЯНИЯ")

    for block in ordered_blocks:

        name = state_names[block]

        members = ", ".join(
            format_state(state)
            for state in sorted(
                block,
                key=lambda state: tuple(sorted(state))
            )
        )

        details = []

        if block == dfa.start_state:
            details.append("START")

        if block in dfa.accept_tokens:
            details.append(
                f"ACCEPT: {dfa.accept_tokens[block]}"
            )

        suffix = (
            " [" + ", ".join(details) + "]"
            if details else ""
        )

        print(f"{name} = {{{members}}}{suffix}")

    print("\nПЕРЕХОДЫ")

    for block in ordered_blocks:

        print(f"\n{state_names[block]}:")

        grouped = {}

        for symbol, target in dfa.transitions[block].items():

            grouped.setdefault(
                target, []
            ).append(symbol)

        for target, symbols in sorted(
            grouped.items(),
            key=lambda item: state_names[item[0]]
        ):

            formatted_symbols = ", ".join(
                repr(symbol)
                for symbol in sorted(symbols)
            )

            print(
                f"  {formatted_symbols} "
                f"-> {state_names[target]}"
            )
