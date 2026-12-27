
"""
Построение недетерминированного конечного автомата
алгоритмом Томпсона.

Поддерживаемые операции:
- CharSet: переход по одному символу из множества;
- Concat: конкатенация;
- Alternative: альтернатива;
- Star: ноль или более повторений.

None используется для обозначения epsilon-перехода.
"""

from dataclasses import dataclass
from typing import Iterable, Mapping

from src.regex_parser import (
    RegexNode,
    CharSet,
    Concat,
    Alternative,
    Star,
    parse_regex,
)


# Специальное обозначение epsilon-перехода.
EPSILON = None


# ============================================================
# Представление недетерминированного конечного автомата
# ============================================================

@dataclass
class NFA:
    """
    Недетерминированный конечный автомат.

    start_state:
        Начальное состояние.

    states:
        Множество всех состояний.

    transitions:
        Таблица переходов:
        transitions[state][symbol] = множество состояний.

        Если symbol == None, это epsilon-переход.

    accept_tokens:
        Соответствие допускающих состояний типам токенов.

    token_order:
        Приоритет токенов при совпадении нескольких типов.
    """

    start_state: int
    states: frozenset[int]
    transitions: dict[int, dict[str | None, set[int]]]
    accept_tokens: dict[int, str]
    token_order: tuple[str, ...]

    # --------------------------------------------------------
    # Вычисление epsilon-замыкания
    # --------------------------------------------------------

    def epsilon_closure(self, initial_states: Iterable[int]) -> set[int]:
        """
        Возвращает все состояния, достижимые из initial_states
        исключительно по epsilon-переходам.

        Алгоритм использует стек для обхода графа.
        """

        closure = set(initial_states)

        unknown = closure - self.states

        if unknown:
            raise ValueError(
                f"Неизвестные состояния: {sorted(unknown)}"
            )

        stack = list(closure)

        while stack:
            state = stack.pop()

            epsilon_targets = self.transitions[state].get(
                EPSILON, set()
            )

            for target in epsilon_targets:
                if target not in closure:
                    closure.add(target)
                    stack.append(target)

        return closure

    # --------------------------------------------------------
    # Переход по одному символу
    # --------------------------------------------------------

    def move(
        self,
        current_states: Iterable[int],
        symbol: str
    ) -> set[int]:
        """
        Возвращает все состояния, достижимые из current_states
        по одному переходу с меткой symbol.

        Здесь epsilon-переходы не учитываются.
        """

        if not isinstance(symbol, str) or len(symbol) != 1:
            raise ValueError(
                "Символ перехода должен содержать ровно один символ."
            )

        states = set(current_states)

        unknown = states - self.states

        if unknown:
            raise ValueError(
                f"Неизвестные состояния: {sorted(unknown)}"
            )

        result = set()

        for state in states:
            targets = self.transitions[state].get(symbol, set())
            result.update(targets)

        return result

    # --------------------------------------------------------
    # Определение допускающего токена
    # --------------------------------------------------------

    def accepting_token(self, current_states: Iterable[int]) -> str | None:
        """
        Определяет тип токена, соответствующий текущему множеству
        состояний.

        Если допускается несколько токенов, используется их
        порядок при создании объединённого автомата.
        """

        matched_tokens = {
            self.accept_tokens[state]
            for state in current_states
            if state in self.accept_tokens
        }

        if not matched_tokens:
            return None

        priority = {
            token: index
            for index, token in enumerate(self.token_order)
        }

        return min(
            matched_tokens,
            key=lambda token: priority.get(
                token, len(priority)
            )
        )

    # --------------------------------------------------------
    # Проверка полного совпадения строки
    # --------------------------------------------------------

    def match_token(self, text: str) -> str | None:
        """
        Проверяет, соответствует ли вся строка одному токену.

        Возвращает название токена или None.
        Это пока не maximal munch: поиск самого длинного
        совпадения будет реализован в модуле lexer.py.
        """

        if not isinstance(text, str):
            raise TypeError("Входной текст должен быть строкой.")

        current_states = self.epsilon_closure(
            {self.start_state}
        )

        for symbol in text:
            moved = self.move(current_states, symbol)

            current_states = self.epsilon_closure(moved)

            if not current_states:
                return None

        return self.accepting_token(current_states)

    def accepts(self, text: str) -> bool:
        """Проверяет, принадлежит ли строка языку автомата."""

        return self.match_token(text) is not None


# ============================================================
# Построитель НКА алгоритмом Томпсона
# ============================================================

class ThompsonBuilder:

    def __init__(self):
        self._next_state = 0

        # transitions[state][symbol] = set(target_states)
        self._transitions: dict[
            int, dict[str | None, set[int]]
        ] = {}

    # --------------------------------------------------------
    # Создание нового состояния
    # --------------------------------------------------------

    def _new_state(self) -> int:
        """Создаёт состояние с уникальным числовым номером."""

        state = self._next_state
        self._next_state += 1

        self._transitions[state] = {}

        return state

    # --------------------------------------------------------
    # Добавление перехода
    # --------------------------------------------------------

    def _add_transition(
        self,
        source: int,
        symbol: str | None,
        target: int
    ) -> None:
        """Добавляет переход между двумя состояниями."""

        self._transitions[source].setdefault(
            symbol, set()
        ).add(target)

    # --------------------------------------------------------
    # Построение фрагмента по AST
    # --------------------------------------------------------

    def _build_fragment(self, node: RegexNode) -> tuple[int, int]:
        """
        Строит фрагмент НКА по узлу синтаксического дерева.

        Возвращает:
            (начальное состояние, конечное состояние).
        """

        # ----------------------------------------------------
        # Случай 1. Один символ или символьное множество
        # ----------------------------------------------------

        if isinstance(node, CharSet):

            if not node.chars:
                raise ValueError(
                    "Нельзя построить переход по пустому множеству."
                )

            start = self._new_state()
            end = self._new_state()

            for symbol in sorted(node.chars):
                self._add_transition(
                    start,
                    symbol,
                    end
                )

            return start, end

        # ----------------------------------------------------
        # Случай 2. Конкатенация
        # ----------------------------------------------------

        if isinstance(node, Concat):

            if not node.parts:
                raise ValueError(
                    "Конкатенация должна содержать выражения."
                )

            fragments = [
                self._build_fragment(part)
                for part in node.parts
            ]

            for index in range(len(fragments) - 1):

                current_end = fragments[index][1]
                next_start = fragments[index + 1][0]

                self._add_transition(
                    current_end,
                    EPSILON,
                    next_start
                )

            return (
                fragments[0][0],
                fragments[-1][1]
            )

        # ----------------------------------------------------
        # Случай 3. Альтернатива
        # ----------------------------------------------------

        if isinstance(node, Alternative):

            if not node.parts:
                raise ValueError(
                    "Альтернатива должна содержать выражения."
                )

            if len(node.parts) == 1:
                return self._build_fragment(node.parts[0])

            start = self._new_state()
            end = self._new_state()

            for part in node.parts:

                branch_start, branch_end = (
                    self._build_fragment(part)
                )

                # Переход от общего начала к ветви.
                self._add_transition(
                    start,
                    EPSILON,
                    branch_start
                )

                # Переход от конца ветви к общему концу.
                self._add_transition(
                    branch_end,
                    EPSILON,
                    end
                )

            return start, end

        # ----------------------------------------------------
        # Случай 4. Операция звёздочки Клини
        # ----------------------------------------------------

        if isinstance(node, Star):

            start = self._new_state()
            end = self._new_state()

            inner_start, inner_end = (
                self._build_fragment(node.expression)
            )

            # Возможность принять пустую строку.
            self._add_transition(
                start,
                EPSILON,
                end
            )

            # Вход во внутренний автомат.
            self._add_transition(
                start,
                EPSILON,
                inner_start
            )

            # Повторное выполнение внутреннего автомата.
            self._add_transition(
                inner_end,
                EPSILON,
                inner_start
            )

            # Выход из внутреннего автомата.
            self._add_transition(
                inner_end,
                EPSILON,
                end
            )

            return start, end

        raise TypeError(
            f"Неизвестный тип узла регулярного выражения: "
            f"{type(node).__name__}"
        )

    # --------------------------------------------------------
    # Формирование объекта NFA
    # --------------------------------------------------------

    def _create_nfa(
        self,
        start_state: int,
        accept_tokens: dict[int, str],
        token_order: tuple[str, ...]
    ) -> NFA:

        # Создаём копию таблицы переходов.
        transitions = {
            state: {
                symbol: set(targets)
                for symbol, targets in state_transitions.items()
            }
            for state, state_transitions in self._transitions.items()
        }

        return NFA(
            start_state=start_state,
            states=frozenset(self._transitions),
            transitions=transitions,
            accept_tokens=dict(accept_tokens),
            token_order=token_order
        )


# ============================================================
# Построение НКА для одного регулярного выражения
# ============================================================

def build_nfa(
    expression: RegexNode,
    token_name: str = "TOKEN"
) -> NFA:
    """
    Строит НКА для одного регулярного выражения.

    expression — результат parse_regex().
    token_name — название допускаемого токена.
    """

    if not token_name:
        raise ValueError("Название токена не может быть пустым.")

    builder = ThompsonBuilder()

    start, end = builder._build_fragment(expression)

    return builder._create_nfa(
        start_state=start,
        accept_tokens={end: token_name},
        token_order=(token_name,)
    )


# ============================================================
# Построение объединённого НКА для всех токенов
# ============================================================

def build_combined_nfa(
    token_regexes: Mapping[str, str]
) -> NFA:
    """
    Строит единый НКА для всех регулярных выражений токенов.

    Для каждого токена:
        1. Разбирает регулярное выражение.
        2. Строит соответствующий фрагмент НКА.
        3. Сохраняет его допускающее состояние.

    После этого добавляет новое начальное состояние,
    из которого идут epsilon-переходы к началам всех фрагментов.
    """

    if not token_regexes:
        raise ValueError(
            "Необходимо передать хотя бы одно регулярное выражение."
        )

    builder = ThompsonBuilder()

    fragments = []
    accept_tokens = {}

    # Строим отдельный фрагмент для каждого токена.
    for token_name, pattern in token_regexes.items():

        if not isinstance(token_name, str) or not token_name:
            raise ValueError(
                "Название токена должно быть непустой строкой."
            )

        ast = parse_regex(pattern)

        start, end = builder._build_fragment(ast)

        fragments.append((start, end))

        # Сохраняем тип токена для допускающего состояния.
        accept_tokens[end] = token_name

    # Создаём общее начальное состояние.
    combined_start = builder._new_state()

    # Соединяем его со всеми отдельными автоматами.
    for fragment_start, _ in fragments:

        builder._add_transition(
            combined_start,
            EPSILON,
            fragment_start
        )

    token_order = tuple(token_regexes.keys())

    return builder._create_nfa(
        start_state=combined_start,
        accept_tokens=accept_tokens,
        token_order=token_order
    )
