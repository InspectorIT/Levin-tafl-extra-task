
"""
Лексический анализатор.

Использует минимизированный ДКА и правило maximal munch.

Основные возможности:
- поиск самого длинного совпадения;
- распознавание ключевых слов;
- пропуск пробелов и переводов строк;
- определение позиции каждого токена;
- обработка неизвестных символов.
"""

from dataclasses import dataclass

from src.hopcroft import MinimizedDFA
from src.token_spec import KEYWORDS


# ============================================================
# Представление токена
# ============================================================

@dataclass(frozen=True)
class Token:
    """
    Один распознанный токен.

    kind:
        Тип токена, например IDENTIFIER или INTEGER.

    lexeme:
        Фактическая последовательность символов.

    line:
        Номер строки, начиная с 1.

    column:
        Номер столбца, начиная с 1.

    offset:
        Позиция первого символа в исходной строке,
        начиная с 0.
    """

    kind: str
    lexeme: str
    line: int
    column: int
    offset: int


# ============================================================
# Ошибка лексического анализа
# ============================================================

class LexerError(ValueError):
    """Ошибка при распознавании входного текста."""

    def __init__(
        self,
        message: str,
        character: str,
        line: int,
        column: int,
        offset: int
    ):
        super().__init__(message)

        self.character = character
        self.line = line
        self.column = column
        self.offset = offset


# ============================================================
# Лексический анализатор
# ============================================================

class Lexer:

    def __init__(self, dfa: MinimizedDFA):
        """
        Создаёт лексер на основе минимизированного ДКА.

        dfa:
            Минимизированный автомат, построенный
            алгоритмом Хопкрофта.
        """

        self.dfa = dfa
        self.keywords = dict(KEYWORDS)

        # Находим состояния-ловушки.
        #
        # Состояние является ловушкой, если:
        # 1. Оно не допускающее.
        # 2. По любому символу алфавита ведёт само в себя.

        self._sink_states = {
            state
            for state in dfa.states
            if (
                state not in dfa.accept_tokens
                and all(
                    dfa.transitions[state][symbol] == state
                    for symbol in dfa.alphabet
                )
            )
        }

    # --------------------------------------------------------
    # Обновление позиции во входном тексте
    # --------------------------------------------------------

    @staticmethod
    def _advance_position(
        text: str,
        index: int,
        line: int,
        column: int
    ) -> tuple[int, int]:
        """
        Обновляет номер строки и столбца.

        LF:
            переход на следующую строку.

        CRLF:
            считается одним переводом строки.

        Одиночный CR:
            также считается переводом строки.

        Табуляция занимает один столбец.
        """

        char = text[index]

        if char == "\n":
            return line + 1, 1

        if char == "\r":

            # Если это CRLF, пока только передвигаемся
            # на один столбец. Следующий LF начнёт новую строку.
            if (
                index + 1 < len(text)
                and text[index + 1] == "\n"
            ):
                return line, column + 1

            return line + 1, 1

        return line, column + 1

    # --------------------------------------------------------
    # Пропуск пробелов и переводов строк
    # --------------------------------------------------------

    def _skip_whitespace(
        self,
        text: str,
        index: int,
        line: int,
        column: int
    ) -> tuple[int, int, int]:

        while index < len(text):

            char = text[index]

            if char not in " \t\r\n":
                break

            line, column = self._advance_position(
                text,
                index,
                line,
                column
            )

            index += 1

        return index, line, column

    # --------------------------------------------------------
    # Поиск самого длинного совпадения
    # --------------------------------------------------------

    def _find_longest_match(
        self,
        text: str,
        start: int
    ) -> tuple[str | None, int | None]:
        """
        Ищет самое длинное совпадение начиная с позиции start.

        Возвращает:
            (название токена, конечная позиция)

        Если совпадение отсутствует:
            (None, None)

        Алгоритм:
        1. Начинаем с начального состояния ДКА.
        2. Читаем символы по одному.
        3. Переходим между состояниями.
        4. Запоминаем последнее допускающее состояние.
        5. Останавливаемся при выходе из языка автомата.
        6. Возвращаем самое длинное найденное совпадение.
        """

        current_state = self.dfa.start_state

        last_token = None
        last_position = None

        position = start

        while position < len(text):

            symbol = text[position]

            # Символ отсутствует в алфавите ДКА.
            if symbol not in self.dfa.alphabet:
                break

            # Выполняем переход.
            next_state = self.dfa.transitions[
                current_state
            ][symbol]

            # Если попали в состояние-ловушку,
            # дальнейшее чтение не даст совпадения.
            #
            # Сам символ пока не поглощаем:
            # его ещё предстоит обработать заново.
            if next_state in self._sink_states:
                break

            current_state = next_state
            position += 1

            # Проверяем, является ли состояние допускающим.
            token_type = self.dfa.accept_tokens.get(
                current_state
            )

            if token_type is not None:

                # Запоминаем последнее допускающее состояние.
                last_token = token_type
                last_position = position

        return last_token, last_position

    # --------------------------------------------------------
    # Основной метод лексического анализа
    # --------------------------------------------------------

    def tokenize(self, text: str) -> list[Token]:
        """
        Преобразует исходный текст в список токенов.

        Пробелы и переводы строк пропускаются.

        Если обнаружен неизвестный символ, возбуждается
        LexerError с информацией о его местоположении.
        """

        if not isinstance(text, str):
            raise TypeError(
                "Входной текст должен быть строкой."
            )

        tokens = []

        index = 0
        line = 1
        column = 1

        # ----------------------------------------------------
        # Обрабатываем входной текст до конца.
        # ----------------------------------------------------

        while index < len(text):

            # Пропускаем пробелы.
            index, line, column = self._skip_whitespace(
                text,
                index,
                line,
                column
            )

            if index >= len(text):
                break

            # Запоминаем начальную позицию токена.
            token_start = index
            token_line = line
            token_column = column

            # ------------------------------------------------
            # Ищем самое длинное совпадение.
            # ------------------------------------------------

            token_type, token_end = (
                self._find_longest_match(
                    text,
                    token_start
                )
            )

            # ------------------------------------------------
            # Если совпадение не найдено, сообщаем об ошибке.
            # ------------------------------------------------

            if token_type is None or token_end is None:

                invalid_char = text[token_start]

                raise LexerError(
                    (
                        f"Неизвестный символ {invalid_char!r}: "
                        f"строка {token_line}, "
                        f"столбец {token_column}, "
                        f"позиция {token_start}."
                    ),
                    character=invalid_char,
                    line=token_line,
                    column=token_column,
                    offset=token_start
                )

            # Получаем фактическую лексему.
            lexeme = text[token_start:token_end]

            # ------------------------------------------------
            # Проверяем таблицу ключевых слов.
            # ------------------------------------------------

            if token_type == "IDENTIFIER":

                token_type = self.keywords.get(
                    lexeme,
                    token_type
                )

            # ------------------------------------------------
            # Создаём объект токена.
            # ------------------------------------------------

            tokens.append(
                Token(
                    kind=token_type,
                    lexeme=lexeme,
                    line=token_line,
                    column=token_column,
                    offset=token_start
                )
            )

            # ------------------------------------------------
            # Передвигаем позицию на конец распознанной лексемы.
            # ------------------------------------------------

            line_before = line
            column_before = column

            # Лексемы нашего языка не содержат пробелов
            # и переводов строк.
            consumed_length = token_end - token_start

            index = token_end
            column = column_before + consumed_length

        return tokens


# ============================================================
# Форматированный вывод токенов
# ============================================================

def format_tokens(tokens: list[Token]) -> str:
    """
    Формирует последовательность пар:
    ТИП_ТОКЕНА   ЛЕКСЕМА
    """

    if not tokens:
        return "(токены отсутствуют)"

    return "\n".join(
        f"{token.kind:<12} {token.lexeme}"
        for token in tokens
    )
