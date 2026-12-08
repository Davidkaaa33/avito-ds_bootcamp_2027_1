import csv
import io
import re
from pathlib import PurePosixPath


PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>")
NUMBER = re.compile(
    r"\d+(?:(?:[ \u00a0\u202f]*[.,:’'`/-][ \u00a0\u202f]*|"
    r"[ \u00a0\u202f](?=\d{3}(?!\d)))\d+)*"
)
SPLIT_NUMBER = re.compile(r"\d+")
WORD = re.compile(r"\b[а-яё]+\b", re.I)
SPACES = re.compile(r"[ \t\u00a0\u202f]+")
MONEY_WORD = re.compile(
    r"(?i)руб[а-яё]*|доллар[а-яё]*|млн|мил[лъь]?ион[а-яё]*|мильон[а-яё]*|лимо[а-яё]*|лям[а-яё]*|"
    r"тыс[а-яё]*|тыщ[а-яё]*|сотк[а-яё]*|полтинник[а-яё]*|"
    r"полмиллион[а-яё]*|десятк[ауеи]|двестиписят"
)
NUMBER_WORD = re.compile(
    r"(?i)од[иноу]{2,3}|дв[ае]|тр[еи]|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|[а-яё]+надцать|двадцать|тридцать|сорок|[а-яё]+десят|сто|двести|"
    r"триста|четыреста|[а-яё]+сот|полтора|полторы|пару|пол|цены|"
    r"единичку|пят[её]рку|[мт]\.?"
)


def load_split(archive, split):
    member = next(name for name in archive.namelist() if PurePosixPath(name).name == f"{split}.csv")
    with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def literal_pattern(value):
    return r"[ \t\u00a0\u202f]+".join(
        re.escape(part) for part in SPACES.split(value)
    )


class SpanCandidates:
    def __init__(self, targets):
        terminal_suffixes = set()
        start_prefixes = set()
        for target in targets:
            if target == "NONE":
                continue
            prefix = re.match(r"^(\D+)\d", target)
            suffix = re.search(r"\d(\D+)$", target)
            if prefix:
                start_prefixes.add(literal_pattern(prefix[1].casefold()))
            if suffix and suffix[1].strip():
                terminal_suffixes.add(literal_pattern(suffix[1].strip().casefold()))
        money_units = (
            r"[₽$€]",
            r"млн\.?|мл\.?|мил\.?|миллион(?:а|ов)?|лям(?:а|ов)?",
            r"тыс\.?|тыщ\.?|тысяч(?:а|и)?|т\.?[ \u00a0\u202f]*р\.?|т\.?|[кk]",
            r"р\.?|руб\.?|рубл(?:ь|я|ей)",
            r"(?:тыс\.?|тысяч(?:а|и)?|млн\.?|миллион(?:а|ов)?)[ \u00a0\u202f]*"
            r"(?:рублей|руб\.?|р\.?|₽)",
            r"руб(?:лей)?/?мес(?:яц)?|\+[ \u00a0\u202f]*ку|мр|тиш|ть",
        )
        self.prefixes = [
            re.compile(f"(?:{pattern})$", re.I) for pattern in start_prefixes
        ]
        self.suffixes = [
            re.compile(f"(?:{pattern})", re.I)
            for pattern in sorted(terminal_suffixes.union(money_units))
        ]
        self.suffix_start = re.compile(r"[ \t\u00a0\u202f]*")
        self.long_suffix = re.compile(
            r"(?i)[ .\t\u00a0\u202f]*(?:миллион[а-яё]*|млн\.?|мл\.?|мил\.?|"
            r"лям[а-яё]*|[млкk]|тысяч[а-яё]*|тыс\.?|[₽$€]|\+)[ .\t\u00a0\u202f]*"
        )

    def __call__(self, text):
        masked = PLACEHOLDER.sub(lambda match: " " * len(match[0]), text)
        candidates = set()
        for number in NUMBER.finditer(masked):
            units = list(SPLIT_NUMBER.finditer(number[0]))
            # Digit groups are occasionally unrelated or shown as alternatives.
            for i, unit in enumerate(units):
                start = number.start() + unit.start()
                for last in units[i:]:
                    end = number.start() + last.end()
                    candidates.update(self._number(masked, start, end))
        words = list(WORD.finditer(masked))
        for i, first in enumerate(words):
            if not self._price_word(first[0]):
                continue
            candidates.add(first.span())
            preceding = first
            for last in words[i + 1:i + 5]:
                if not self._price_word(last[0]) or len(masked[first.start():last.end()]) > 45:
                    break
                between = masked[preceding.end():last.start()]
                if not between.isspace():
                    break
                candidates.add((first.start(), last.end()))
                preceding = last
        return candidates

    @staticmethod
    def _price_word(word):
        return MONEY_WORD.fullmatch(word) or NUMBER_WORD.fullmatch(word)

    def _number(self, text, start, end):
        starts = {start}
        ends = {end}
        preceding = text[max(0, start - 38):start]
        for prefix in self.prefixes:
            match = prefix.search(preceding)
            if match:
                starts.add(start - len(match[0]))
        for amount_end in [end, *self._additional_amounts(text, end)]:
            ends.add(amount_end)
            suffix_start = self.suffix_start.match(text, amount_end).end()
            for suffix in self.suffixes:
                match = suffix.match(text, suffix_start)
                if match is None:
                    continue
                suffix_end = match.end()
                if (
                    suffix_end < len(text)
                    and text[suffix_end - 1].isalnum()
                    and text[suffix_end].isalnum()
                ):
                    continue
                ends.add(suffix_end)
        return {(st, en) for st in starts for en in ends}

    def _additional_amounts(self, text, end):
        connector = self.long_suffix.match(text, end)
        if connector is not None:
            second = NUMBER.match(text, connector.end())
            if second:
                yield second.end()

