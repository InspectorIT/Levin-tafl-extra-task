
"""
Парсер регулярных выражений.

Поддерживаем:
- конкатенацию;
- альтернативу |;
- операцию Клини *;
- группировку ();
- символьные классы [];
- диапазоны символов, например A-Z;
- экранирование специальных символов через \\.

Результатом является абстрактное синтаксическое дерево (AST).
"""

from dataclasses import dataclass


# ============================================================
# Узлы абстрактного синтаксического дерева
# ============================================================

@dataclass(frozen=True)
class CharSet:
    """Один символ из заданного множества."""
    chars: frozenset[str]


@dataclass(frozen=True)
class Concat:
    """Конкатенация нескольких выражений."""
    parts: tuple["RegexNode", ...]


@dataclass(frozen=True)
class Alternative:
    """Объединение нескольких выражений (ИЛИ)."""
    parts: tuple["RegexNode", ...]


@dataclass(frozen=True)
class Star:
    """Ноль или более повторений выражения."""
    expression: "RegexNode"


RegexNode = CharSet | Concat | Alternative | Star


# ============================================================
# Исключение для синтаксических ошибок
# ============================================================

class RegexSyntaxError(ValueError):
    """Ошибка в синтаксисе регулярного выражения."""


# ============================================================
# Парсер
# ============================================================

class RegexParser:

    def __init__(self, pattern: str):
        if not isinstance(pattern, str):
            raise TypeError("Регулярное выражение должно быть строкой.")

        self.pattern = pattern
        self.position = 0

    def parse(self) -> RegexNode:
        """Разбирает регулярное выражение целиком."""

        if not self.pattern:
            raise RegexSyntaxError(
                "Регулярное выражение не может быть пустым."
            )

        result = self._parse_union()

        if self.position != len(self.pattern):
            raise RegexSyntaxError(
                f"Лишний символ '{self.pattern[self.position]}' "
                f"в позиции {self.position}."
            )

        return result

    # --------------------------------------------------------
    # Альтернатива: A|B
    # --------------------------------------------------------

    def _parse_union(self) -> RegexNode:
        parts = [self._parse_concat()]

        while self._peek() == "|":
            self.position += 1
            parts.append(self._parse_concat())

        if len(parts) == 1:
            return parts[0]

        return Alternative(tuple(parts))

    # --------------------------------------------------------
    # Конкатенация: AB
    # --------------------------------------------------------

    def _parse_concat(self) -> RegexNode:
        parts = []

        while (
            self.position < len(self.pattern)
            and self._peek() not in (")", "|")
        ):
            parts.append(self._parse_repeat())

        if not parts:
            raise RegexSyntaxError(
                f"Ожидалось выражение в позиции {self.position}."
            )

        if len(parts) == 1:
            return parts[0]

        return Concat(tuple(parts))

    # --------------------------------------------------------
    # Повторение: A*
    # --------------------------------------------------------

    def _parse_repeat(self) -> RegexNode:
        node = self._parse_atom()

        while self._peek() == "*":
            self.position += 1
            node = Star(node)

        return node

    # --------------------------------------------------------
    # Элементарное выражение
    # --------------------------------------------------------

    def _parse_atom(self) -> RegexNode:

        if self.position >= len(self.pattern):
            raise RegexSyntaxError(
                "Неожиданный конец регулярного выражения."
            )

        char = self._peek()

        # Группировка: (...)
        if char == "(":
            self.position += 1

            node = self._parse_union()

            if self._peek() != ")":
                raise RegexSyntaxError(
                    "Отсутствует закрывающая скобка ')'."
                )

            self.position += 1
            return node

        # Символьный класс: [...]
        if char == "[":
            return self._parse_character_class()

        # Экранированный символ
        if char == "\\":
            self.position += 1

            if self.position >= len(self.pattern):
                raise RegexSyntaxError(
                    "Экранирование без следующего символа."
                )

            escaped = self._peek()
            self.position += 1

            self._validate_ascii(escaped)

            return CharSet(frozenset({escaped}))

        # Символы, которые нельзя использовать отдельно
        if char in (")", "|", "*", "]"):
            raise RegexSyntaxError(
                f"Неожиданный специальный символ '{char}' "
                f"в позиции {self.position}."
            )

        # Обычный символ
        self.position += 1
        self._validate_ascii(char)

        return CharSet(frozenset({char}))

    # --------------------------------------------------------
    # Символьный класс: [A-Za-z0-9_]
    # --------------------------------------------------------

    def _parse_character_class(self) -> RegexNode:
        self.position += 1  # Пропускаем '['

        chars = set()

        while (
            self.position < len(self.pattern)
            and self._peek() != "]"
        ):
            start = self._read_class_character()

            # Проверяем наличие диапазона, например A-Z.
            if (
                self._peek() == "-"
                and self.position + 1 < len(self.pattern)
                and self.pattern[self.position + 1] != "]"
            ):
                self.position += 1  # Пропускаем '-'

                end = self._read_class_character()

                if ord(start) > ord(end):
                    raise RegexSyntaxError(
                        f"Некорректный диапазон {start}-{end}."
                    )

                for code in range(ord(start), ord(end) + 1):
                    chars.add(chr(code))

            else:
                chars.add(start)

        if self._peek() != "]":
            raise RegexSyntaxError(
                "Символьный класс не закрыт символом ']'."
            )

        self.position += 1  # Пропускаем ']'

        if not chars:
            raise RegexSyntaxError(
                "Символьный класс не может быть пустым."
            )

        return CharSet(frozenset(chars))

    # --------------------------------------------------------
    # Чтение одного символа внутри символьного класса
    # --------------------------------------------------------

    def _read_class_character(self) -> str:

        if self.position >= len(self.pattern):
            raise RegexSyntaxError(
                "Неожиданный конец символьного класса."
            )

        char = self._peek()

        if char == "\\":
            self.position += 1

            if self.position >= len(self.pattern):
                raise RegexSyntaxError(
                    "Экранирование внутри символьного класса "
                    "не завершено."
                )

            char = self._peek()

        self.position += 1
        self._validate_ascii(char)

        return char

    # --------------------------------------------------------
    # Вспомогательные методы
    # --------------------------------------------------------

    def _peek(self) -> str:
        """Возвращает текущий символ без изменения позиции."""

        if self.position >= len(self.pattern):
            return ""

        return self.pattern[self.position]

    @staticmethod
    def _validate_ascii(char: str) -> None:
        """Проверяет, что символ входит в ASCII."""

        if ord(char) > 127:
            raise RegexSyntaxError(
                f"Поддерживаются только ASCII-символы: {char!r}."
            )


# ============================================================
# Удобная функция для разбора регулярного выражения
# ============================================================

def parse_regex(pattern: str) -> RegexNode:
    return RegexParser(pattern).parse()
