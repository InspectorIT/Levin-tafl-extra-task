"""ДКА: метод подмножеств и минимизация алгоритмом Хопкрофта."""

from dataclasses import dataclass
from itertools import groupby


@dataclass
class DFA:
    """Полный ДКА. Состояния - числа, начальное - 0."""
    delta: list   # delta[состояние][символ] = состояние
    accept: dict  # состояние -> имя токена

    @property
    def alphabet(self):
        return self.delta[0].keys()

    def match(self, text):
        state = 0
        for char in text:
            if char not in self.alphabet:
                return None
            state = self.delta[state][char]
        return self.accept.get(state)


def determinize(nfa):
    alphabet = sorted({c for row in nfa.edges for c in row if c is not None})
    subsets = [nfa.closure({nfa.start})]  # номер в списке = состояние ДКА
    numbers = {subsets[0]: 0}
    delta, accept = [], {}

    for number, subset in enumerate(subsets):  # список растёт по ходу обхода
        if token := nfa.token_of(subset):
            accept[number] = token
        row = {}
        for char in alphabet:
            target = nfa.step(subset, char)
            if target not in numbers:
                numbers[target] = len(subsets)
                subsets.append(target)
            row[char] = numbers[target]
        delta.append(row)

    return DFA(delta, accept)


def minimize(dfa):
    # Начальное разбиение: по типу токена (None - недопускающие),
    # чтобы не склеить состояния, распознающие разные токены
    groups = {}
    for state in range(len(dfa.delta)):
        groups.setdefault(dfa.accept.get(state), set()).add(state)
    blocks = {frozenset(group) for group in groups.values()}
    queue = set(blocks)  # сплиттеры

    while queue:
        splitter = queue.pop()
        for char in dfa.alphabet:
            sources = {s for s, row in enumerate(dfa.delta) if row[char] in splitter}
            for block in list(blocks):
                inside, outside = block & sources, block - sources
                if not inside or not outside:
                    continue
                blocks.remove(block)
                blocks |= {inside, outside}
                if block in queue:
                    queue.remove(block)
                    queue |= {inside, outside}
                else:
                    queue.add(min(inside, outside, key=len))

    # Блок с состоянием 0 окажется первым, то есть останется начальным
    blocks = sorted(blocks, key=min)
    number = {state: i for i, block in enumerate(blocks) for state in block}
    delta = [{c: number[t] for c, t in dfa.delta[min(b)].items()} for b in blocks]
    accept = {number[state]: token for state, token in dfa.accept.items()}
    return DFA(delta, accept)


def ranges(chars):
    """['a', 'b', 'c', '_'] -> '_ a-c'"""
    parts = []
    for _, group in groupby(enumerate(sorted(chars)), lambda p: ord(p[1]) - p[0]):
        run = [char for _, char in group]
        parts += [f"{run[0]}-{run[-1]}"] if len(run) > 2 else run
    return " ".join(parts)


def print_table(dfa):
    # Ловушку и переходы в неё не показываем, чтобы не загромождать вывод
    dead = {s for s, row in enumerate(dfa.delta)
            if s not in dfa.accept and set(row.values()) == {s}}
    for state, row in enumerate(dfa.delta):
        if state in dead:
            print(f"{state}: ловушка")
            continue
        print(f"{state}: {dfa.accept.get(state, '')}")
        targets = {}
        for char, target in row.items():
            if target not in dead:
                targets.setdefault(target, []).append(char)
        for target, chars in sorted(targets.items()):
            print(f"    {ranges(chars)} -> {target}")
