"""Регулярное выражение -> НКА (построение Томпсона).

Поддерживаются: конкатенация, |, *, скобки, классы [a-z0-9_] и экранирование \\.
Разбор и построение идут за один проход: каждая функция разбора
возвращает готовый фрагмент НКА в виде пары (вход, выход).
"""

EPS = None  # метка epsilon-перехода


class NFA:
    def __init__(self, token_regexes):
        self.edges = []   # edges[состояние] = {символ: {куда}}
        self.accept = {}  # допускающее состояние -> имя токена
        starts = []
        for token, pattern in token_regexes.items():
            self.rest = pattern  # ещё не разобранная часть
            start, end = self._union()
            if self.rest:
                raise ValueError(f"Ошибка в выражении {pattern!r}")
            starts.append(start)
            self.accept[end] = token
        # Общий старт с epsilon-переходами во все токены
        self.start = self._state()
        for start in starts:
            self._link(self.start, start)

    def _state(self):
        self.edges.append({})
        return len(self.edges) - 1

    def _link(self, source, target, symbol=EPS):
        self.edges[source].setdefault(symbol, set()).add(target)

    def _take(self):
        char, self.rest = self.rest[0], self.rest[1:]
        return char

    def _union(self):
        branches = [self._concat()]
        while self.rest.startswith("|"):
            self._take()
            branches.append(self._concat())
        if len(branches) == 1:
            return branches[0]
        start, end = self._state(), self._state()
        for first, last in branches:
            self._link(start, first)
            self._link(last, end)
        return start, end

    def _concat(self):
        start, end = self._repeat()
        while self.rest and self.rest[0] not in "|)":
            first, last = self._repeat()
            self._link(end, first)
            end = last
        return start, end

    def _repeat(self):
        if self.rest.startswith("("):
            self._take()
            start, end = self._union()
            if not self.rest or self._take() != ")":
                raise ValueError("Не закрыта скобка")
        else:
            chars = self._chars()
            start, end = self._state(), self._state()
            for char in chars:
                self._link(start, end, char)

        while self.rest.startswith("*"):
            self._take()
            outer_start, outer_end = self._state(), self._state()
            self._link(outer_start, start)  # войти
            self._link(outer_start, outer_end)  # пропустить
            self._link(end, start)  # повторить
            self._link(end, outer_end)  # выйти
            start, end = outer_start, outer_end
        return start, end

    def _chars(self):
        """Один символ, экранированный символ или класс [...]."""
        char = self._take()
        if char == "\\":
            return {self._take()}
        if char != "[":
            return {char}
        chars = set()
        while not self.rest.startswith("]"):
            low = high = self._take()
            if self.rest.startswith("-") and not self.rest.startswith("-]"):
                self._take()
                high = self._take()
            chars.update(map(chr, range(ord(low), ord(high) + 1)))
        self._take()  # закрывающая ]
        return chars

    def closure(self, states):
        """Всё, что достижимо из states по epsilon-переходам."""
        result, stack = set(states), list(states)
        while stack:
            for target in self.edges[stack.pop()].get(EPS, ()):
                if target not in result:
                    result.add(target)
                    stack.append(target)
        return frozenset(result)

    def step(self, states, char):
        return self.closure({t for s in states for t in self.edges[s].get(char, ())})

    def token_of(self, states):
        """Токен множества состояний. Приоритет у объявленного раньше."""
        # Выходы фрагментов пронумерованы в порядке объявления токенов
        return next((self.accept[s] for s in sorted(states) if s in self.accept), None)

    def match(self, text):
        states = self.closure({self.start})
        for char in text:
            states = self.step(states, char)
        return self.token_of(states)
