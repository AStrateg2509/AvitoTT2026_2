import math
import re
from collections import Counter

from src.common import V
from src.data.base import MASK

HARD = re.compile(
    r"скид|скин|достав|обмен|доплат|размер|шт\b|штук|см\b|кг\b|\d+[./]\d+[./]\d+|колич|дн[ея]", re.I
)
RANGE = re.compile(r"(\d[\d\s.,]*)(?:тыс\w*|к|млн)?\s*(?:[-–—]|до)\s*(\d[\d\s.,]*)", re.I)
SUFFIX = (
    r"(?:[ \xa0]*(?:кк|к|тыс(?:яч(?:и|у|а)?)?\.?|млн\.?|миллион\w*|т\.?\s*р\.?))?"
    r"(?:[ \xa0]*(?:₽|руб(?:л(?:ей|я|ь))?\.?|р\.?|\$|€))?(?![а-яё])"
)
# Preserve the original M4 matcher for exact replay.
PRICE = re.compile(r"\d+(?:[ \xa0]\d{3})*(?:[.,]\d+)?" + SUFFIX, re.I)
NUMBER = r"\d+(?:[ .,\xa0\u202f]\d{3}(?!\d))*(?:[.,]\d+)?"
PRICE_MENTION = re.compile(NUMBER + SUFFIX, re.I)


WORDS = dict(
    zip(
        (
            "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать "
            "тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"
        ).split(),
        range(20),
    )
)
WORDS.update(
    zip(
        "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
        range(20, 100, 10),
    )
)
WORDS.update(
    zip(
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
        range(100, 1000, 100),
    )
)
WORDS.update(одна=1, одну=1, две=2, полтора=1.5, полторы=1.5, пару=2)

TOKENS = re.compile(NUMBER + r"|[а-яё]+")


def numeric(token, compact=False):
    """Treat groups of three as thousands unless a single fraction precedes a scale."""
    parts = re.split(r"[ .,]", token)
    fractional = len(parts) > 1 and (
        len(parts[-1]) != 3 or (compact and len(parts) == 2 and " " not in token)
    )
    if fractional:
        return float("".join(parts[:-1]) + "." + parts[-1])
    return float("".join(parts))


def amount(text):
    s = re.sub(r"[\xa0\u202f]", " ", text.lower())
    currency = next(
        (
            i
            for i, p in enumerate(
                [r"руб|₽|(?<![а-яё])р\b", r"\$|долл", r"€|евро", r"тенге|₸", "дирхам"], 1
            )
            if re.search(p, s)
        ),
        0,
    )
    unit = next(
        (
            i
            for i, p in enumerate(
                [
                    r"шт|единиц",
                    r"кв\.?\s*м|квадрат|м2|м²",
                    r"\bчас",
                    r"месяц",
                    r"сутк|день",
                    r"кг",
                    r"\bвс[её]\b|итого|цел[ио]ком",
                    r"метр|/м\b",
                ],
                1,
            )
            if re.search(p, s)
        ),
        0,
    )
    total = part = scale = 0
    known = False
    for match in TOKENS.finditer(s):
        word = match[0]
        if word in WORDS:
            part += WORDS[word]
            known = True
        elif word[0].isdigit():
            part += numeric(word, re.match(r"\s*(?:млн|миллион|лям|кк)", s[match.end() :]))
            known = True
        elif word.startswith(("тыс", "тыщ", "миллион", "лям", "сот")) or word in (
            "млн",
            "кк",
            "к",
            "т",
        ):
            if word in ("к", "т") and not known:
                continue
            scale = (
                100
                if word.startswith("сот")
                else (1000000 if word.startswith(("млн", "миллион", "лям", "кк")) else 1000)
            )
            total += (part if known else 1) * scale
            part = 0
            known = True
    return (total + part if known and math.isfinite(total + part) else -1, scale, currency, unit)


def contextual_amounts(r, cs):
    amounts = []
    for c in cs:
        i, a, b = c["pos"]
        text = r.messages[i]["text"]
        value, scale, currency, unit = amount(c["text"])
        context = text[max(0, a - 12) : a] + " " + text[b : b + 15]
        _, _, cc, cu = amount(context)
        amounts.append((value, scale, currency or cc, unit or cu))
    return amounts


def features(r, cs, extra):
    amounts = contextual_amounts(r, cs) if extra else []
    for j, c in enumerate(cs):
        i, a, b = c["pos"]
        t = c["text"]
        s = r.messages[i]["text"]
        ctx = s[max(0, a - 40) : b + 40].lower()
        f = [
            c["score"],
            c["margin"],
            len(cs),
            c["repeat"],
            len(t),
            a / max(1, len(s)),
            i / len(r.messages),
            c["windows"],
            *map(int, [r.v == v for v in V]),
            int(t.isdigit()),
            sum(x.isdigit() for x in t),
            int("," in t),
            int("." in t),
            int(" " in t or "\xa0" in t),
            int("?" in ctx),
            int(bool(HARD.search(ctx))),
            *[
                int(x in ctx)
                for x in ("за ", "забер", "готов", "бюджет", "макс", "предлож", "торг", "отдад")
            ],
            *[
                int(r.messages[k]["side"]) if 0 <= k < len(r.messages) else -1
                for k in (i - 1, i + 1)
            ],
        ]
        if "answer" in c:
            f.append(c["answer"])
        if extra:
            val, scale, cur, unit = amounts[j]
            # Сравниваем только явно совместимые суммы.
            same = [
                z
                for z, sc, cc, u in amounts
                if z >= 0 and val >= 0 and cur == cc and unit == u and scale == sc
            ]
            ranges = list(RANGE.finditer(s))
            f.extend(
                [
                    math.log1p(val) if val >= 0 else -1,
                    scale,
                    cur,
                    unit,
                    int(bool(ranges)),
                    int(any(m.start(2) <= a < m.end(2) for m in ranges)),
                    len(same),
                    sum(x < val for x in same),
                    sum(x > val for x in same),
                ]
            )
        yield f


CONTEXT = [
    re.compile(x, re.IGNORECASE)
    for x in (
        r"бюджет|рассчитыва|не больше|в пределах|улож|край",
        r"беру|куплю|возьму|заберу|готов|давайте|приеду",
        r"дорого|не готов|не буду|откаж|не интерес|мало|дешевле",
        r"скид|скин|уступ|торг|доплат",
        r"достав|вывоз|привез",
        r"обмен|меняю",
        r"наш[её]л|предлагали|прос[яи]т|други[ех]|сказали|предложили",
        r"\d\s*(?:см|мм|кг|шт|м²|кв\.?|гб|gb|мгц|х\d|x\d|метр)",
        r"за\s*(?:один|1\b|час|кв|шт)|/(?:час|шт|м)|за вс[её]",
    )
]
SERVICE = [
    re.compile(x, re.IGNORECASE)
    for x in (
        r"материал|ткан|запчаст|расходник",
        r"работ|мастер|монтаж|ремонт|услуг",
        r"площад|метраж|размер|сколько|колич",
        r"дн[ея]|недел|месяц|завтра|\d:\d",
        r"по ч[её]м|стоит|обойд[её]тся|цен[ау]|сколько будет",
        r"за час|за метр|за квадрат|с человека",
        r"продам|выкуп|оцените|забер[её]те|отдам",
        r"соглас|договор|могу предложить",
    )
]
PARAMS = {
    "iterations": 200,
    "depth": 5,
    "random_seed": 42,
    "thread_count": 6,
    "allow_writing_files": False,
    "verbose": False,
    "task_type": "CPU",
}


def enriched(r, cs, service=False):
    amounts = contextual_amounts(r, cs)
    mentions = [Counter(), Counter()]
    offers = []
    for i, m in enumerate(r.messages):
        text = MASK.sub(lambda m: " " * len(m[0]), m["text"])
        for match in PRICE_MENTION.finditer(text):
            x = amount(match[0])
            mentions[int(m["side"])][x] += 1
            if not m["side"]:
                offers.append((i, match.start()))
    for j, (c, f) in enumerate(zip(cs, features(r, cs, True))):
        i, a, b = c["pos"]
        s = r.messages[i]["text"]
        ctx = s[max(0, a - 55) : b + 55]
        x = amounts[j]
        flags = [int(bool(p.search(ctx))) for p in CONTEXT]
        f.extend(
            [
                j,
                *[c["score"] - cs[k]["score"] if k < len(cs) else -100 for k in range(3)],
                sum(pos < (i, a) for pos in offers) / max(len(offers), 1),
                int(any(pos >= (i, b) for pos in offers)),
                int(x[0] >= 0 and mentions[1][x] > 0),
                int(x[0] >= 0 and mentions[0][x] > 1),
                int(x[0] >= 0 and amounts.count(x) > 1),
                int(c.get("alternative", False)),
                *flags,
            ]
        )
        if service:
            f.extend([int(r.v == "Services" and bool(p.search(ctx))) for p in SERVICE])
        yield f


class Data:
    def __init__(self, rows, pool, service=False, vectors=None):
        self.rows = rows
        self.pool = pool
        self.x = (
            vectors
            if vectors is not None
            else {r.id: list(enriched(r, pool[r.id], service)) for r in rows}
        )

    def items(self, k=None):
        for r in self.rows:
            yield r, self.pool[r.id][:k], self.x[r.id][:k]
