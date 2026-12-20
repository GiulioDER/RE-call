"""Word tokens and corpus terms for calibration queries and probes."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence


#: Word pattern for vocabulary statistics. Underscores are kept inside words because identifiers
#: (`signal_filter`, `close_all`) are exactly the kind of token this study is about.
_WORD = re.compile(r"\w+", re.UNICODE)


def word_tokens(texts: Iterable[str]) -> list[str]:
    """Every lowercased word occurrence in `texts`, in order.

    Case-folded because the embedders under study are uncased, so `RiskBook` and `riskbook` are
    one vocabulary item to the model and must be one item here too.
    """
    return [m.group(0).lower() for text in texts for m in _WORD.finditer(text)]


#: Questions asked of a real chunk. Kept short and varied so the shared template words are a small
#: fraction of each query; a long shared stem would make every answerable query resemble every
#: other one more than it resembles its own chunk.
ANSWERABLE_TEMPLATES = (
    "what does this project say about {terms}",
    "how is {terms} handled here",
    "why was {terms} decided this way",
    "what is the behaviour of {terms}",
    "where is {terms} described",
)

#: Words too common in technical prose to identify a chunk. Deliberately short: the distinctive
#: term selection below is a document-frequency test, which already removes anything that appears
#: across the corpus, so this only has to catch words frequent WITHIN one chunk.
STOPWORDS = frozenset(
    """
    the a an and or but if then than that this these those is are was were be been being
    it its as at by for from in into of on to with without within over under after before
    do does did done can could should would may might must will shall not no yes any all
    each every some such only also more most less least other another same very much many
    when where which who whom whose what how why while during about against between both
    """.split()
)

_MIN_TERM_LENGTH = 4
#: Longer than this reads as a run-together identifier rather than a word anybody would say.
_MAX_TERM_LENGTH = 24

#: A markdown ATX heading. Setext headings are not matched: `chunk_text` splits on blank lines, so
#: an underlined heading and its rule usually survive together, and the rule alone is not a topic.
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")

#: Inline code inside a heading (`recall_search`) is a symbol, not prose, and is dropped before
#: the heading's words are taken.
_CODE_SPAN = re.compile(r"`[^`]*`")


def document_frequency(chunks: Sequence[str]) -> Counter[str]:
    df: Counter[str] = Counter()
    for chunk in chunks:
        df.update(set(word_tokens([chunk])))
    return df


def heading_of(chunk: str) -> str:
    """The first markdown heading in `chunk`, cleaned, or "".

    A heading is the one place a document states its own topic, so it beats anything inferred from
    word statistics. Without it the generator produced questions like "why was doubly
    sources_not_found fell decided this way": grammatical scaffolding wrapped around a bag of rare
    tokens, which is not what anybody would ask and does not describe the chunk.
    """
    for line in chunk.splitlines():
        match = _HEADING.match(line)
        if match:
            text = _CODE_SPAN.sub(" ", match.group(1))
            words = [w for w in word_tokens([text]) if w not in STOPWORDS and is_prose(w)]
            if words:
                return " ".join(words[:6])
    return ""


def is_prose(word: str) -> bool:
    """Whether `word` reads as prose rather than as a symbol a reader would never say aloud.

    Rare-token ranking surfaced `_tenant_isolation`, `test_parity_reports_a_missing_shadow…`,
    `promo_`, `uuid8` and `id_rsa` — all genuinely rare, none of them a topic. A question built
    from identifiers retrieves the one chunk that happens to contain that symbol, which looks like
    excellent separability while measuring string matching rather than meaning.
    """
    if len(word) < _MIN_TERM_LENGTH or len(word) > _MAX_TERM_LENGTH:
        return False
    if "_" in word or any(ch.isdigit() for ch in word):
        return False
    return word.isalpha()


def distinctive_terms(chunk: str, df: Counter[str], total: int, count: int) -> list[str]:
    """The words that best identify `chunk`, most distinctive first.

    Ranked by `tf * log(total / df)`, not by document frequency alone. Pure rarity ranked a word
    occurring ONCE in one chunk above a word occurring five times in that chunk and twice
    elsewhere, and the second is far more likely to be what the chunk is about. Term frequency is
    what distinguishes a topic from a passing mention or a typo.
    """
    from math import log

    counts = Counter(w for w in word_tokens([chunk]) if w not in STOPWORDS and is_prose(w))
    if not counts:
        return []
    scored = sorted(
        counts.items(),
        key=lambda item: (-(item[1] * log(total / max(1, df.get(item[0], 1)))), item[0]),
    )
    return [word for word, _ in scored[:count]]
