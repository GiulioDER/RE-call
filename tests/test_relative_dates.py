"""A relative date phrase is dated from the day its memo was said, or left alone.

Red proofs: `red_proofs.toml#relative-dates-another-weekday`,
`red_proofs.toml#relative-dates-name`,
`red_proofs.toml#relative-dates-other-message`,
`red_proofs.toml#relative-dates-utc-day`,
`red_proofs.toml#relative-dates-two-readings`.
"""

from __future__ import annotations

import logging
import time
from datetime import date

import pytest

from recall.chunking import chunk_text
from recall.document import parse_document
from recall.relative_dates import (
    SAID_AT_KEY,
    admit_said_at,
    find_relative_dates,
    said_at_by_piece,
    said_day,
    served_dates,
    with_brackets,
)

#: A Wednesday.
SAID = date(2023, 5, 10)


def _found(text: str, said: date = SAID) -> list[tuple[str, str, str, bool]]:
    return [
        (item.words, item.first.isoformat(), item.last.isoformat(), item.approximate)
        for item in find_relative_dates(text, said)
    ]


@pytest.mark.parametrize(
    ("phrase", "first", "last", "approximate"),
    [
        ("yesterday", "2023-05-09", "2023-05-09", False),
        ("last night", "2023-05-09", "2023-05-09", False),
        ("the day before yesterday", "2023-05-08", "2023-05-08", False),
        ("tomorrow", "2023-05-11", "2023-05-11", False),
        ("the day after tomorrow", "2023-05-12", "2023-05-12", False),
        ("three days ago", "2023-05-07", "2023-05-07", True),
        ("10 days ago", "2023-04-30", "2023-04-30", True),
        ("last week", "2023-05-01", "2023-05-07", False),
        ("last weekend", "2023-05-06", "2023-05-07", False),
        ("last month", "2023-04-01", "2023-04-30", False),
        ("last year", "2022-01-01", "2022-12-31", False),
        ("a week ago", "2023-05-03", "2023-05-03", True),
        ("two weeks ago", "2023-04-26", "2023-04-26", True),
        ("two months ago", "2023-03-01", "2023-03-31", True),
        ("six months ago", "2022-11-01", "2022-11-30", True),
        ("3 years ago", "2020-01-01", "2020-12-31", True),
        ("last Friday", "2023-05-05", "2023-05-05", False),
    ],
)
def test_a_phrase_is_dated_from_the_day_it_was_said(
    phrase: str, first: str, last: str, approximate: bool
) -> None:
    """`red_proofs.toml#relative-dates-count-of-days`, for "three days ago" and "10 days ago"."""
    assert _found(f"We met {phrase}, and it went well.") == [(phrase, first, last, approximate)]


@pytest.mark.parametrize(
    ("said", "phrase", "first", "last"),
    [
        pytest.param(date(2024, 3, 1), "yesterday", "2024-02-29", "2024-02-29", id="leap-day"),
        pytest.param(date(2024, 1, 1), "last month", "2023-12-01", "2023-12-31", id="year-start"),
        pytest.param(date(2023, 5, 13), "last weekend", "2023-05-06", "2023-05-07", id="said-on-saturday"),
        pytest.param(date(2023, 5, 8), "last weekend", "2023-05-06", "2023-05-07", id="said-on-monday"),
    ],
)
def test_calendar_edges(said: date, phrase: str, first: str, last: str) -> None:
    assert [item[1:3] for item in _found(f"It rained {phrase}.", said)] == [(first, last)]


@pytest.mark.parametrize(
    ("said", "text"),
    [
        pytest.param(date(2023, 5, 14), "It rained last week.", id="last-week-said-on-sunday"),
        pytest.param(date(2023, 5, 11), "I saw her last Monday.", id="weekday-earlier-this-week"),
        pytest.param(date(2023, 5, 14), "I saw her last Friday.", id="weekday-said-on-the-weekend"),
    ],
)
def test_a_phrase_people_read_two_ways_is_left_alone(said: date, text: str) -> None:
    assert _found(text, said) == []


@pytest.mark.parametrize(
    "text",
    [
        "I am busy today and this week, and next Friday too.",
        "See you Friday.",
        "It was a few weeks ago, or the other day.",
        "A couple of days ago it broke.",
        "I was ill for the last week.",
        "It happened in the last year of school.",
        "My last night in Rome was warm.",
        "In John's last year at college he moved.",
        "It was last week of June.",
        "It broke last week or the week before.",
        "Two or three days ago it broke.",
        "It was 2-3 weeks ago.",
        "It was 1.5 years ago.",
        "Twenty two years ago we moved.",
        "I left over two years ago.",
        "I left almost a year ago.",
        "I left more than 3 months ago.",
        "Half a year ago I left.",
        "It was a year and two months ago.",
        "We married a year ago today.",
        "I started two weeks ago Monday.",
        "We leave a week from tomorrow.",
        "It feels like it was yesterday.",
        "It feels like yesterday.",
        "I wasn't born yesterday.",
        "They danced like there was no tomorrow.",
        "We work for a better tomorrow.",
        "Teach the leaders of tomorrow.",
        "I will do it today or tomorrow.",
        "We moved a hundred and two years ago.",
        "Our food will last month after month.",
        "It closed last weekend but one.",
        "It took last week and a half.",
    ],
)
def test_a_phrase_that_names_no_one_date_is_left_alone(text: str) -> None:
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We had one last night out with the team.", id="one"),
        pytest.param("On the very last night we danced.", id="very"),
        pytest.param("They gave us a last night in the old house.", id="a"),
        pytest.param("We had one\n  last night out with the team.", id="wrapped"),
        pytest.param("# Log\nWe had one\nlast night out.", id="wrapped-under-a-heading"),
        pytest.param("# Log\nWe had one last night out.", id="right-under-a-heading"),
        pytest.param("We had one last night out.\n\n# Next", id="over-a-heading"),
        pytest.param("#family we had one\nlast night out.", id="hashtag"),
        pytest.param("####### we had one\nlast night out.", id="too-many-hashes"),
        pytest.param("It feels like last night.", id="feels-like"),
        pytest.param("It seems like last night we were children.", id="seems-like"),
    ],
)
def test_a_last_night_that_is_not_the_night_before_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-last-night`, for every case but the two with "like",
    `red_proofs.toml#relative-dates-heading-line`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    ("text", "words"),
    [
        pytest.param("We danced last night.", "last night", id="ends"),
        pytest.param("Last night we danced.", "Last night", id="opens"),
        pytest.param("# Phase one\nLast night we shipped the parser.", "Last night", id="under-a-heading"),
        pytest.param("We picked this one yesterday.", "yesterday", id="one-before-yesterday"),
    ],
)
def test_the_night_and_the_day_before_are_dated(text: str, words: str) -> None:
    assert _found(text) == [(words, "2023-05-09", "2023-05-09", False)]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("# phase one\nlast night we met.", id="line-break"),
        pytest.param("# phase one\r\nlast night we met.", id="crlf"),
        pytest.param("  ## phase one\nlast night we met.", id="indented"),
        pytest.param("# phase one\n\nlast night we met.\n\n# next", id="between-headings"),
        pytest.param("We met.\n\n## v1. Plan a\nlast night we met.", id="sentence-end-inside"),
        pytest.param("- Log\n\t######\tphase one\n  last night we met.", id="deepest-in-a-list"),
    ],
)
def test_a_heading_does_not_change_the_last_night_under_it(text: str) -> None:
    """`red_proofs.toml#relative-dates-heading-above`."""
    assert [item[0] for item in _found(text)] == ["last night"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Phase one\nLast night we met.", id="title"),
        pytest.param("- Phase one\n  Last night we met.", id="list-item"),
    ],
)
def test_a_capital_last_night_opens_its_sentence(text: str) -> None:
    """`red_proofs.toml#relative-dates-last-night-capital`."""
    assert [item[0] for item in _found(text)] == ["Last night"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("The first working day after tomorrow is free.", id="working"),
        pytest.param("The shop closed on the business day before yesterday.", id="business"),
        pytest.param("Any day after tomorrow works for me.", id="any"),
        pytest.param("Every day after tomorrow is booked.", id="every"),
        pytest.param("- Paint on some day after tomorrow.", id="in-a-list"),
        pytest.param("Any\nday after tomorrow works for me.", id="wrapped"),
        pytest.param("# Log\nAny day after tomorrow works.", id="right-under-a-heading"),
        pytest.param("# Log\nPaint on any\nday after tomorrow.", id="wrapped-under-a-heading"),
        pytest.param("(Any) day after tomorrow works.", id="bracketed"),
        pytest.param("The *business* day before yesterday was calm.", id="emphasis"),
        pytest.param("We paint 1 day after tomorrow.", id="count"),
        pytest.param("1 day after tomorrow we paint.", id="count-opens"),
        pytest.param("We go the *working* day after tomorrow.", id="working-in-italics"),
        pytest.param("We bathe day after tomorrow.", id="ends-in-the"),
        pytest.param("Note_the day after tomorrow.", id="the-inside-a-word"),
        pytest.param("The [...] day after tomorrow is free.", id="word-left-out"),
        pytest.param("The... day after tomorrow is free.", id="dots-after-the"),
        pytest.param("The ___ day after tomorrow is free.", id="blank-to-fill"),
        pytest.param("X day after tomorrow works.", id="letter-opens"),
        pytest.param("[A] day after tomorrow works.", id="boxed-letter"),
        pytest.param("1) Any day after tomorrow works.", id="numbered"),
        pytest.param("10. 5. day after tomorrow we paint.", id="two-numbers"),
        pytest.param("Plan: day after tomorrow we paint.", id="after-a-colon"),
    ],
)
def test_a_day_with_a_word_before_it_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-qualified-day`, `red_proofs.toml#relative-dates-day-left-out`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    ("text", "words", "day"),
    [
        pytest.param("We met the day before yesterday.", "the day before yesterday", "2023-05-08", id="the-before"),
        pytest.param("We paint the day after tomorrow.", "the day after tomorrow", "2023-05-12", id="the-after"),
        pytest.param("_The day after tomorrow we paint._", "day after tomorrow", "2023-05-12", id="the-in-italics"),
        pytest.param("We rest\nand go _the\n  day after tomorrow, at the pier_.", "day after tomorrow", "2023-05-12", id="the-in-italics-wrapped"),
        pytest.param("**The** day after tomorrow we paint.", "day after tomorrow", "2023-05-12", id="the-in-bold"),
        pytest.param("We met __the__ day before yesterday.", "day before yesterday", "2023-05-08", id="the-in-underscores"),
        pytest.param("We paint (the) day after tomorrow.", "day after tomorrow", "2023-05-12", id="the-in-brackets"),
        pytest.param("We paint [the] day after tomorrow.", "day after tomorrow", "2023-05-12", id="the-in-square-brackets"),
        pytest.param("We moved the (day after tomorrow) meeting.", "day after tomorrow", "2023-05-12", id="bracket-after-the"),
        pytest.param("Day after tomorrow we paint.", "Day after tomorrow", "2023-05-12", id="opens"),
        pytest.param("We rest. Day before yesterday we ran.", "Day before yesterday", "2023-05-08", id="second"),
        pytest.param("We met Bo. Day after tomorrow we paint.", "Day after tomorrow", "2023-05-12", id="after-a-name"),
        pytest.param("(We met Bo.) Day after tomorrow we paint.", "Day after tomorrow", "2023-05-12", id="after-a-bracket"),
        pytest.param("Bo: Day after tomorrow I fly home.", "Day after tomorrow", "2023-05-12", id="after-a-speaker"),
        pytest.param("**Bo:** Day before yesterday was calm.", "Day before yesterday", "2023-05-08", id="after-a-bold-speaker"),
        pytest.param("- Day after tomorrow we paint.", "Day after tomorrow", "2023-05-12", id="item"),
        pytest.param("- [ ] day after tomorrow we paint", "day after tomorrow", "2023-05-12", id="task"),
        pytest.param("- [x] day before yesterday we ran", "day before yesterday", "2023-05-08", id="ticked-task"),
        pytest.param("- [X] day before yesterday we ran", "day before yesterday", "2023-05-08", id="capital-tick"),
        pytest.param("10. day after tomorrow we paint", "day after tomorrow", "2023-05-12", id="numbered-item"),
        pytest.param("1) [_] day after tomorrow we paint", "day after tomorrow", "2023-05-12", id="numbered-task"),
        pytest.param("(1) day after tomorrow we paint", "day after tomorrow", "2023-05-12", id="bracketed-number"),
        pytest.param("___\nday after tomorrow we paint", "day after tomorrow", "2023-05-12", id="break"),
        pytest.param("# Plan\nday after tomorrow we paint", "day after tomorrow", "2023-05-12", id="heading"),
        pytest.param("# Plan\nDay after tomorrow we paint", "Day after tomorrow", "2023-05-12", id="heading-capital"),
        pytest.param("# Plan\n\nday after tomorrow we paint", "day after tomorrow", "2023-05-12", id="blank-line"),
        pytest.param("# Plan\n\nDay after tomorrow we paint", "Day after tomorrow", "2023-05-12", id="blank-capital"),
        pytest.param("Bo\nTo do\nDay after tomorrow we paint", "Day after tomorrow", "2023-05-12", id="title"),
        pytest.param("- To do\n  Day after tomorrow we paint", "Day after tomorrow", "2023-05-12", id="under-an-item"),
    ],
)
def test_the_day_or_a_day_that_opens_its_sentence_is_dated(text: str, words: str, day: str) -> None:
    """`red_proofs.toml#relative-dates-day-opens`, `red_proofs.toml#relative-dates-day-capital`."""
    assert _found(text) == [(words, day, day, False)]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We watched the film Yesterday together.", id="film"),
        pytest.param("I saw Last Night in Soho.", id="two-words"),
        pytest.param("They play Last Week by Ann here.", id="show"),
        pytest.param("Tomorrow Labs raised money.", id="company"),
        pytest.param("LAST WEEK WAS HARD", id="heading"),
    ],
)
def test_a_name_is_not_a_date(text: str) -> None:
    assert _found(text) == []


def test_a_capital_that_only_opens_a_sentence_is_still_a_date() -> None:
    assert [item[0] for item in _found("Yesterday I ran. Last week was calm.\n- Tomorrow we rest")] == [
        "Yesterday", "Last week", "Tomorrow",
    ]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We met yesterday, May 9.", id="month-and-day"),
        pytest.param("We met yesterday (2023-05-09).", id="iso"),
        pytest.param("I graduated last year, 2022.", id="year"),
        pytest.param("We met last Friday, 5 May.", id="day-and-month"),
        pytest.param("We met last month (April).", id="month"),
        pytest.param("She got engaged last month on May 15th.", id="on-month-and-day"),
        pytest.param("They started yesterday morning, which was May 9.", id="which-was"),
        pytest.param("Tue, May 9, 3:04\u202fPM (2 days ago)", id="mail-header-narrow-space"),
        pytest.param("Tue, May 9, 3:04 PM (2 days ago)", id="mail-header"),
    ],
)
def test_a_phrase_with_its_date_beside_it_is_left_alone(text: str) -> None:
    assert _found(text) == []


def test_a_day_the_passage_gives_another_weekday_is_left_alone() -> None:
    assert _found("I will hike tomorrow. Will it be busy, since it's a Saturday?") == []
    assert _found("We hiked three days ago. I think it was a Friday.") == []
    assert [item[0] for item in _found("I will hike tomorrow. I hope it's a Thursday.")] == ["tomorrow"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('She wrote "I arrived yesterday by train" on the card.', id="straight"),
        pytest.param("She wrote \u201cI arrived yesterday by train\u201d on the card.", id="curly"),
        pytest.param("He said 'yesterday' twice.", id="single"),
        pytest.param("> I arrived yesterday\n", id="quoted-line"),
        pytest.param('and I came yesterday by train" she said, "so there', id="opened-earlier"),
        pytest.param('A quote that never closes: "I arrived yesterday', id="never-closed"),
    ],
)
def test_quoted_words_are_left_alone(text: str) -> None:
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("I left a year ago yesterday.", id="two-phrases"),
        pytest.param("I left a year ago just yesterday.", id="joining-word"),
        pytest.param("It shipped 48 hours ago tomorrow.", id="hours"),
        pytest.param("We moved ten days ago just Friday.", id="count-and-weekday"),
        pytest.param("The day before  yesterday we met.", id="two-spaces"),
        pytest.param("- We finished the day before\n  yesterday, in the rain.", id="wrapped"),
        pytest.param("We met yesterday, on a cold Friday.", id="weekday"),
        pytest.param("We met yesterday (Fri).", id="short-weekday"),
        pytest.param("Because it was the 12th, we met yesterday.", id="ordinal"),
        pytest.param("It was the 5th for Dr. Lee yesterday.", id="title"),
        pytest.param("On _Monday_ Ann said that she left yesterday.", id="weekday-in-italics"),
        pytest.param("On __3 May__ Ann said that she left yesterday.", id="day-in-bold"),
    ],
)
def test_a_sentence_with_another_time_in_it_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-time-in-sentence`, `red_proofs.toml#relative-dates-emphasis`,
    `red_proofs.toml#relative-dates-emphasis-end`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("On Monday at 3 p.m. Anna said that he had left yesterday.", id="afternoon"),
        pytest.param("On Monday the owner, i.e. Bo, said that he had left yesterday.", id="that-is"),
        pytest.param("On Monday at 3 P.m. Anna said that he had left yesterday.", id="capital"),
        pytest.param("On Monday at 3p.m. Anna said that he had left yesterday.", id="no-blank"),
        pytest.param("On Monday at 3\u00bdp.m. Anna said that he had left yesterday.", id="after-a-fraction"),
        pytest.param("On Monday the owner, _i.e._ Bo, said that he had left yesterday.", id="in-italics"),
    ],
)
def test_letters_with_stops_do_not_end_a_sentence(text: str) -> None:
    """`red_proofs.toml#relative-dates-letters-with-stops`,
    `red_proofs.toml#relative-dates-letters-with-stops-capital`, for "capital",
    `red_proofs.toml#relative-dates-letters-with-stops-after-a-number`, for "no-blank" and "after-a-fraction",
    `red_proofs.toml#relative-dates-letters-with-stops-after-an-underscore`, for "in-italics"."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("On Monday we chose plan b. We left yesterday.", id="letter"),
        pytest.param("On Monday we fixed main.c. We left yesterday.", id="file-name"),
    ],
)
def test_a_single_letter_can_end_a_sentence(text: str) -> None:
    """`red_proofs.toml#relative-dates-letter-ends-a-sentence`, for "letter",
    `red_proofs.toml#relative-dates-letters-with-stops-in-a-name`, for "file-name"."""
    assert [item[0] for item in _found(text)] == ["yesterday"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Monday 8 May:\n\nThe demo is now on 10 May at 3 p.m. Open points:\n\nAnn called yesterday.", id="own-day"),
        pytest.param("Call on 10 May at 3 p.m. Notes from last Wednesday:\n\nBo left yesterday.", id="own-weekday"),
        pytest.param("Open tasks, e.g. March:\n\nEve called yesterday.", id="month"),
    ],
)
def test_a_title_is_cut_after_letters_with_stops(text: str) -> None:
    """`red_proofs.toml#relative-dates-letters-with-stops-in-a-title`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("It broke 5\u20136 days ago.", id="range"),
        pytest.param("It broke two, maybe three days ago.", id="alternative"),
        pytest.param("The crane broke fifteen or twelve days ago.", id="fifteen-or-twelve"),
        pytest.param("The mill closed in the nineties or ten years ago.", id="or-after-a-decade"),
        pytest.param("It broke on the fifteenth or twelve days ago.", id="or-after-an-ordinal"),
        pytest.param("It broke tens or\n  twelve days ago.", id="or-wrapped"),
        pytest.param("It closed in the nineties. Or ten years ago.", id="or-capital"),
        pytest.param("It closed in the nineties or\u00a0 ten years ago.", id="or-special-blank"),
        pytest.param("The mill closed ten years ago, or in the nineties.", id="then-or-after-a-comma"),
        pytest.param("The mill closed ten years ago (Or in the nineties?).", id="then-or-in-brackets"),
        pytest.param("The mill closed ten years ago, _or in the nineties_.", id="then-or-in-italics"),
        pytest.param("The mill closed ten years ago, _or_ in the nineties.", id="then-or-alone-in-italics"),
        pytest.param("I left about two years ago.", id="about"),
        pytest.param("I left _about_ two years ago.", id="hedge-between-underscores"),
        pytest.param("I left at least a year ago.", id="at-least"),
        pytest.param("I left a year ago in the spring.", id="season"),
    ],
)
def test_a_count_with_another_number_or_a_hedge_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-or-before-a-count`, for the cases whose id starts with "or",
    `red_proofs.toml#relative-dates-or-special-blank`, for "or-special-blank",
    `red_proofs.toml#relative-dates-or-after-a-count`, for the cases whose id starts with "then",
    `red_proofs.toml#relative-dates-or-after-capital`, for "then-or-in-brackets",
    `red_proofs.toml#relative-dates-or-after-underscore`, for the two cases whose id ends in "in-italics",
    `red_proofs.toml#relative-dates-or-after-underscore-behind`, for "then-or-alone-in-italics",
    `red_proofs.toml#relative-dates-emphasis` and `red_proofs.toml#relative-dates-emphasis-end`, for
    "hedge-between-underscores",
    `red_proofs.toml#relative-dates-count-in-sentence`, for the others but "fifteen-or-twelve", which both rules
    leave alone."""
    assert _found(text) == []


@pytest.mark.parametrize(
    ("text", "words"),
    [
        pytest.param("A man in his fifties called two days ago.", "two days ago", id="fifties"),
        pytest.param("It is slow compared to ten years ago.", "ten years ago", id="to"),
        pytest.param("Ann or Bob called two days ago.", "two days ago", id="or-earlier"),
        pytest.param("The floor two days ago was wet.", "two days ago", id="ends-in-or"),
        pytest.param("She was taken to the OR two days ago.", "two days ago", id="operating-room"),
        pytest.param("I met the se\u00f1or two days ago.", "two days ago", id="senor"),
        pytest.param("Either way or\n\nTen years ago we met.", "Ten years ago", id="or-ends-the-paragraph"),
        pytest.param("# This or\nTen years ago we met.", "Ten years ago", id="or-ends-the-heading"),
    ],
)
def test_a_count_with_no_alternative_before_it_is_dated(text: str, words: str) -> None:
    """`red_proofs.toml#relative-dates-or-capitals`, for "operating-room",
    `red_proofs.toml#relative-dates-or-in-a-word`, for "senor",
    `red_proofs.toml#relative-dates-or-in-another-sentence`, for the two cases whose id starts with "or-ends".
    The others are controls."""
    assert [item[0] for item in _found(text)] == [words]


@pytest.mark.parametrize(
    ("text", "words"),
    [
        pytest.param("It broke two days ago. Or did it?", "two days ago", id="next-sentence"),
        pytest.param("It broke two days ago, orders stopped.", "two days ago", id="starts-with-or"),
        pytest.param("He came out two days ago, OR staff said.", "two days ago", id="operating-room"),
        pytest.param("It broke two days ago and Ann or Bob fixed it.", "two days ago", id="or-later"),
        pytest.param("We left yesterday, or so I think.", "yesterday", id="no-count"),
    ],
)
def test_a_phrase_with_no_alternative_after_it_is_dated(text: str, words: str) -> None:
    """`red_proofs.toml#relative-dates-or-after-next-sentence`, for "next-sentence",
    `red_proofs.toml#relative-dates-or-after-in-a-word`, for "starts-with-or",
    `red_proofs.toml#relative-dates-or-after-capitals`, for "operating-room",
    `red_proofs.toml#relative-dates-or-after-later`, for "or-later",
    `red_proofs.toml#relative-dates-or-after-counts-only`, for "no-count"."""
    assert [item[0] for item in _found(text)] == [words]


@pytest.mark.parametrize("name", ["day_count", "may__run", "test_last", "sync__today", "week_2_plan"])
def test_a_name_with_underscores_is_no_sign_of_time(name: str) -> None:
    """`red_proofs.toml#relative-dates-emphasis-in-a-name`, `red_proofs.toml#relative-dates-emphasis-end-in-a-name`."""
    assert [item[0] for item in _found(f"We renamed {name} yesterday.")] == ["yesterday"]


def test_the_rule_on_or_reaches_counts_only() -> None:
    """`red_proofs.toml#relative-dates-or-counts-only`."""
    assert _found("Pay now or\u00a0 tomorrow we close the account.") == [
        ("tomorrow", "2023-05-11", "2023-05-11", False)
    ]


@pytest.mark.parametrize(
    "number",
    [
        "thirteen", "fourteen", "Fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "a dozen", "dozens", "a hundred", "hundreds", "a thousand", "thousands", "a million", "billions", "a trillion",
    ],
)
def test_a_count_beside_a_number_in_words_is_left_alone(number: str) -> None:
    """`red_proofs.toml#relative-dates-number-words`, for thirteen to nineteen, the plurals and the words in "illion"."""
    assert _found(f"It broke {number}, no, twelve days ago.") == []


@pytest.mark.parametrize(
    "count", ["twenty-five", "twenty five", "a hundred and one", "fifteen hundred and two", "a million and one"]
)
def test_a_count_of_several_number_words_is_left_alone(count: str) -> None:
    """`red_proofs.toml#relative-dates-number-words`, for the count with "million"."""
    assert _found(f"It broke {count} days ago.") == []


@pytest.mark.parametrize(
    "words",
    [
        "party", "city", "canteen", "teen club", "weighty file",
        "shop for Ann", "sixteenth floor", "lion house", "millionaire club",
    ],
)
def test_a_word_that_only_looks_like_a_number_does_not_matter(words: str) -> None:
    """`red_proofs.toml#relative-dates-number-stems`, for the five cases with "teen" or "ty"."""
    assert [item[0] for item in _found(f"The {words} closed twelve days ago.")] == ["twelve days ago"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We won in 2021. We met yesterday. It was cold in May.", id="sentences"),
        pytest.param("Plans for Friday\n\nWe met yesterday\n\nNext week we rest", id="paragraphs"),
        pytest.param("- plans for Friday\n- we met yesterday\n- next week we rest", id="list-items"),
    ],
)
def test_a_time_in_another_sentence_does_not_matter(text: str) -> None:
    """`red_proofs.toml#relative-dates-other-sentence`, for "sentences" and "list-items"."""
    assert [item[0] for item in _found(text)] == ["yesterday"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Notes from Friday's standup:\n- Ann shipped the parser yesterday\n- Bo is out", id="weekday"),
        pytest.param("Standup on 3 May:\n- Ann shipped the parser yesterday", id="date"),
        pytest.param("Notes from Friday's standup:\n\n- Ann shipped the parser yesterday", id="blank-line"),
        pytest.param("Standup on 3 May:\n\n\n\n- Ann shipped the parser yesterday", id="blank-lines"),
        pytest.param("Standup on 3 May:\n1. Bo is out\n2. Ann shipped the parser yesterday", id="second-item"),
        pytest.param("Standup on 3 May:\n\n9) Bo is out\n\n10) Ann shipped it yesterday", id="numbers-in-brackets"),
        pytest.param("Standup on 3 May:\n* Ann shipped the parser yesterday", id="star"),
        pytest.param("Standup on 3 May:\n+ Ann shipped the parser yesterday", id="plus"),
        pytest.param("Standup on 3 May:\n- [x] Ann shipped the parser yesterday", id="ticked-box"),
        pytest.param("Standup on 3 May:\n- Ann shipped the parser\n  yesterday", id="wrapped-item"),
        pytest.param("Standup on 3 May:\n- Bo is out. Ann shipped the parser yesterday.", id="second-sentence"),
        pytest.param("Standup on 3 May:\n- Parser\n  - Ann shipped it yesterday", id="nested-item"),
        pytest.param("Standup on 3 May:\n- Parser\n  - Bo is out\n- Ann shipped it yesterday", id="after-a-nested-item"),
        pytest.param("Standup on 3 May:\n  - Bo is out\n- Ann shipped it yesterday", id="less-indented-item"),
        pytest.param("Standup on 3 May:\n\n- Bo is out\n\n- Ann shipped the parser yesterday", id="blank-between-items"),
        pytest.param("Standup on 3 May:\n\n- Bo is out\n\n  Ann shipped the parser yesterday", id="paragraph-in-an-item"),
        pytest.param("Standup on 3 May:\n\n-\n\n- Ann shipped the parser yesterday", id="empty-item"),
        pytest.param("Standup on 3 May:\n\n- Bo is out\nAnn shipped the parser yesterday", id="right-under-the-list"),
        pytest.param("Standup on 3 May:\n- Bo is out on\n#5 street\n- Ann shipped it yesterday", id="hash-in-an-item"),
        pytest.param(
            "Standup on 3 May:\n\n- Run this:\n\n```\na\n\nb\n``` \n\n- Ann shipped the parser yesterday",
            id="code-in-the-list",
        ),
        pytest.param("Deploy on 3 May:\n\n```\na\n```\n\n- Ann restarted it yesterday", id="code-between"),
        pytest.param("Release 1.2:\n\n    make all\n\tmake it\n\n- Ann restarted it yesterday", id="indented-code-between"),
        pytest.param("- Deploy on 3 May:\n\n      make all\n\n  - Ann restarted it yesterday", id="indented-code-in-an-item"),
        pytest.param("Release 1.2:\n\n    3.12:\n      image: a\n\n- Ann restarted it yesterday", id="time-in-the-code"),
        pytest.param("## Release 1.2:\n    make all\n\n- Ann restarted it yesterday", id="code-under-a-heading"),
        pytest.param("## Release 1.2:\n\tmake all\n\tmake it\n\n- Ann restarted it yesterday", id="tabbed-code-under-a-heading"),
        pytest.param("- ## Release 1.2:\n      make all\n\n  - Ann restarted it yesterday", id="code-under-a-heading-in-an-item"),
        pytest.param("- Friday:\n  - Ann shipped the parser yesterday", id="item-opens-a-list"),
        pytest.param("Notes for May:\n- Friday:\n  - Ann shipped the parser yesterday", id="item-opens-a-list-in-a-list"),
        pytest.param("  - Friday:\n\t- Ann shipped the parser yesterday", id="item-opens-a-list-tab"),
        pytest.param("1. Friday:\n\n   - Ann shipped the parser yesterday", id="numbered-item-opens-a-list"),
        pytest.param("1. Friday:\n- Ann shipped the parser yesterday", id="bullet-under-a-number"),
        pytest.param("2) Friday:\n\n* Bo is out\n\n* Ann shipped it yesterday", id="bullets-under-a-number-blank-lines"),
        pytest.param("1. Friday:\n+ Ann shipped the parser yesterday", id="plus-under-a-number"),
        pytest.param("Standup on 3 May:\n1. Bo is out\n- Ann shipped the parser yesterday", id="number-then-bullet"),
        pytest.param("Standup on 3 May:\n- Bo is out\n1. Ann shipped the parser yesterday", id="bullet-then-number"),
        pytest.param("- Friday:\n  - Bo is out\n\n  Ann shipped the parser yesterday", id="paragraph-after-a-nested-list"),
        pytest.param(
            "- Friday:\n  - Bo is out\n\n  The parser:\n\n  - Ann shipped it yesterday", id="second-list-in-an-item"
        ),
        pytest.param("- Bo is out\n\n  On 3 May:\n\n  - Ann shipped the parser yesterday", id="paragraph-opens-a-list"),
        pytest.param("The parser:\n- Bo is out\nStandup on 3 May:\n- Ann shipped it yesterday", id="right-under-an-item"),
        pytest.param("- Crew:\n  - Bo is out\n  On 3 May:\n  - Ann shipped it yesterday", id="right-under-a-nested-item"),
        pytest.param("Standup on 3 May:\n- Bo is out\nThe parser:\n- Ann shipped it yesterday", id="second-line-with-a-colon"),
        pytest.param("  Standup on 3 May:\n- Bo is out\n- Ann shipped the parser yesterday", id="indented-line"),
        pytest.param("  Standup on 3 May:\n- Bo is out\n1. Ann shipped it yesterday", id="indented-line-bullet-then-number"),
        pytest.param("- Bo is out\n\nWe ate.\n\n  On 3 May:\n- Ann shipped it yesterday", id="indented-line-after-a-list"),
        pytest.param("  Standup on 3 May:\n  - Bo is out\n- Ann shipped it yesterday", id="indented-line-and-item"),
        pytest.param("    Standup on 3 May:\n\n- Ann shipped it yesterday", id="line-indented-like-code"),
        pytest.param("- Bo is out\n\n On 3 May:\n\n- Ann shipped it yesterday", id="one-blank-after-a-list"),
        pytest.param("  - Bo is out\n\n  On 3 May:\n\n- Ann shipped it yesterday", id="same-indent-as-the-list-before"),
        pytest.param("1. Bo is out\n\n  On 3 May:\n\n1. Ann shipped it yesterday", id="paragraph-left-of-a-number"),
        pytest.param("10. Bo is out\n\n   On 3 May:\n\n11. Ann shipped it yesterday", id="paragraph-left-of-two-digits"),
        pytest.param("-   Bo is out\n\n  On 3 May:\n\n-   Ann shipped it yesterday", id="paragraph-left-of-a-wide-item"),
        pytest.param("- Crew\n  - Bo\n    - Cy ate\n\n   On 3 May:\n\n  - Ann shipped it yesterday", id="paragraph-left-of-a-nested-item"),
        pytest.param("# Log\nNotes from Friday's\n    standup:\n- Ann shipped it yesterday", id="deep-wrapped-line-under-a-heading"),
        pytest.param("- Bo is out\n~~~\na\n~~~\n On 3 May:\n\n- Ann shipped it yesterday", id="right-under-code"),
        pytest.param("- Friday was calm,\n    in short:\n  - Ann shipped it yesterday", id="deep-wrapped-item"),
        pytest.param("\u00a0Standup on 3 May:\n- Ann shipped the parser yesterday", id="fixed-blank-before-the-line"),
        pytest.param("1. Standup notes from\n   3 May:\n- Ann shipped it yesterday", id="wrapped-item-opens-a-list"),
        pytest.param("- [ ] Notes from Friday's\n      standup, in short:\n    - Ann shipped it yesterday", id="wrapped-task-opens-a-list"),
        pytest.param("1. Standup\n\n   On Friday:\n- Ann shipped it yesterday", id="paragraph-under-a-number"),
        pytest.param("- Bo is out\n\n    On 3 May:\n\n  - Ann shipped it yesterday", id="paragraph-deeper-than-the-list"),
        pytest.param("- Bo is out\nStandup on 3 May:\n1. Ann shipped it yesterday", id="numbers-right-under-an-item"),
        pytest.param("Standup on 3 May:\n\n    - Bo is\nout\n\n- Ann shipped the parser yesterday", id="lazy-line-in-a-deep-item"),
        pytest.param("## Release 1.2:\n- Ann shipped the parser yesterday", id="heading"),
        pytest.param("## Release 1.2: ##\n- Ann shipped the parser yesterday", id="closed-heading"),
        pytest.param("Release 1.2:\n===\n- Ann shipped the parser yesterday", id="underlined-heading"),
        pytest.param("Release 1.2:\n---\n- Ann shipped the parser yesterday", id="dash-underlined-heading"),
        pytest.param("**Standup on 3 May:**\n- Ann shipped the parser yesterday", id="bold"),
        pytest.param("_Standup on 3 May:_\n- Ann shipped the parser yesterday", id="underscore"),
        pytest.param("_Friday:_\n- Ann shipped the parser yesterday", id="only-a-day-in-italics"),
        pytest.param("__3 May__:\n- Ann shipped the parser yesterday", id="only-a-day-in-bold-before-the-colon"),
        pytest.param("Standup on 3 May: \t\n- Ann shipped the parser yesterday", id="blanks-after-the-colon"),
        pytest.param("Standup on 3 May:\u00a0\n- Ann shipped the parser yesterday", id="fixed-blank-after-the-colon"),
        pytest.param("Standup on 3 May:\u2009\n- Ann shipped the parser yesterday", id="thin-blank-after-the-colon"),
        pytest.param("**Release 1.2:\u3000** \n- Ann shipped the parser yesterday", id="wide-blank-after-the-colon"),
        pytest.param("Friday was calm. The parser:\n- Ann shipped it yesterday", id="sentence-before-in-the-line"),
        pytest.param("Notes from Friday's\nstandup, in short:\n- Ann shipped the parser yesterday", id="wrapped-line"),
        pytest.param("The \"standup\" on 3 May:\n\n- Ann shipped the parser yesterday", id="quotation-in-the-line"),
        pytest.param("Release 1.2:\n\u2022 Bo is out.\n\u2022 Ann shipped the parser yesterday.", id="dots"),
        pytest.param("Release 1.2:\n\u2022Bo is out.\n\u2022Ann shipped the parser yesterday.", id="dots-without-a-blank"),
        pytest.param("Release 1.2:\n\n\u2705 Ann shipped the parser yesterday", id="tick-after-a-blank-line"),
        pytest.param("- Friday:\n  - Bo is out\n\n  \U0001f389 Ann shipped it yesterday", id="emoji-paragraph-of-the-item"),
        pytest.param("Release 1.2:\n- Bo is out\n\n\u2013 Ann shipped it yesterday", id="short-dash-after-a-blank-line"),
        pytest.param("Friday:\n\u2705 Bo is out\n\n\U0001f41b Ann shipped it yesterday", id="emojis-with-a-blank-line-between"),
        pytest.param("Friday:\n\u2014 Bo is out\n\n\u2014 Ann shipped it yesterday", id="dashes-with-a-blank-line-between"),
        pytest.param("Friday:\n... Bo is out\n\n\u2026 Ann shipped it yesterday", id="dots-with-a-blank-line-between"),
        pytest.param("Friday:\n\u23f3 Docs are open\n\n\u2705 Ann shipped it yesterday", id="tick-after-an-hourglass"),
        pytest.param("Friday:\n**\u23f3** Docs are open\n\n**\u2705** Ann shipped it yesterday", id="bold-tick-after-a-bold-hourglass"),
        pytest.param("Friday:\n**\u2705 Docs are open**\n\n\u2705 Ann shipped it yesterday", id="tick-after-a-bold-item"),
        pytest.param("Friday:\n\u25aa Bo is out\n\n\u25aa Ann shipped it yesterday", id="squares-with-a-blank-line-between"),
        pytest.param("Friday:\n1. Parser\n\n\u25aa Ann shipped it yesterday", id="square-under-a-number-of-the-list"),
        pytest.param("Release 1.2:\n\n\u26a0\ufe0f Bo is out\n\n\u2705 Ann shipped it yesterday", id="two-signs"),
        pytest.param("Release 1.2:\n\n1\ufe0f\u20e3 Ann shipped the parser yesterday", id="number-sign"),
        pytest.param("Standup on 3 May:\n\n-> Ann shipped the parser yesterday", id="arrow"),
        pytest.param("Release 1.2:\n\n[x] Ann shipped the parser yesterday", id="box-without-a-bullet"),
        pytest.param("Release 1.2:\n\na) Bo is out\n\nb) Ann shipped the parser yesterday", id="letters-in-brackets"),
        pytest.param("Release 1.2:\n\nA. Bo is out.\nB. Ann shipped the parser yesterday.", id="capital-letters"),
        pytest.param("Release 1.2:\n\n(1) Bo is out\n\n(12) Ann shipped it yesterday", id="numbers-in-two-brackets"),
        pytest.param("- Friday:\n  \u2022 Bo is out.\n  \u2022 Ann shipped the parser yesterday.", id="dots-in-an-item"),
        pytest.param("\u2705 Friday:\n- Ann shipped the parser yesterday", id="bullet-under-a-tick"),
        pytest.param("\u2705 Friday:\n1. Ann shipped the parser yesterday", id="number-under-a-tick"),
        pytest.param("\u2705 Friday:\n\u2022 Bo is out.\n\u2022 Ann shipped the parser yesterday.", id="dots-under-a-tick"),
        pytest.param("1. Friday:\n\u2022 Bo is out.\n\u2022 Ann shipped the parser yesterday.", id="dots-under-a-number"),
        pytest.param("- Friday:\n1. Ann shipped the parser yesterday", id="number-under-a-bullet"),
        pytest.param("* Friday:\n- Ann shipped the parser yesterday", id="bullet-under-a-star"),
        pytest.param("A. Friday:\na. Ann shipped the parser yesterday", id="letter-under-a-capital"),
        pytest.param("  \u2022 Friday:\n- Ann shipped the parser yesterday", id="bullet-left-of-a-dot"),
        pytest.param("\u2705 Friday:\n- Ann shipped the parser yesterday\n\u2705 Bo is out", id="before-the-next-tick"),
        pytest.param("Standup on 3 May,\n\u2013 all of it:\n- Ann shipped the parser yesterday", id="wrapped-at-a-dash"),
        pytest.param("Deploy on 3 May:\n\n    } else {\n\n- Ann restarted it yesterday", id="bracket-in-the-code"),
        pytest.param("Standup on 3 May:\n-Bo is out.\n-Ann shipped the parser yesterday.", id="bullets-without-a-blank"),
        pytest.param("Standup on 3 May:\n*Bo is out.\n*Ann shipped the parser yesterday.", id="stars-without-a-blank"),
        pytest.param("Standup on 3 May:\n\n1.Bo is out\n\n2.Ann shipped the parser yesterday", id="numbers-without-a-blank"),
        pytest.param("Standup on 3 May:\n\n9)Bo is out\n\n10)Ann shipped it yesterday", id="numbers-in-brackets-without-a-blank"),
        pytest.param("Standup on 3 May:\n\n- Bo is out\n\n\u2022 Ann shipped the parser yesterday", id="dot-after-a-bullet"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\u2705 Ann shipped the parser yesterday", id="tick-right-under-a-bullet"),
        pytest.param("- On 3 May, after the\n  standup:\n  - Ann shipped the parser yesterday", id="day-in-the-first-line-of-an-item"),
        pytest.param("Standup on 3 May,\n\u2014 all of it:\n- Ann shipped the parser yesterday", id="wrapped-at-a-long-dash"),
        pytest.param("Release 1.2:\n:warning: Bo is out.\n:tada: Ann shipped the parser yesterday.", id="emoji-names"),
        pytest.param("Standup on 3 May:\n**1.** Bo is out.\n**2.** Ann shipped the parser yesterday.", id="bold-numbers"),
        pytest.param("- Bo is out\nNotes from Friday's\nstandup, in short:\n- Ann shipped it yesterday", id="wrapped-line-right-under-an-item"),
        pytest.param("- Friday:\n\U0001f41b Bo is out.\n- 3 May:\n\U0001f680 Cy ate.\n\U0001f41b Ann shipped it yesterday.", id="emojis-under-two-bullets"),
        pytest.param("Standup on 3 May:\n\n1. Bo is out\n\n- Ann shipped the parser yesterday", id="bullet-under-a-number-of-the-list"),
        pytest.param("Release 1.2:\n\n    make 3.12\n\n- Ann restarted it yesterday", id="number-in-the-code"),
        pytest.param("Standup on 3 May:\n\n\u26a0\ufe0fAnn shipped the parser yesterday", id="sign-without-a-blank"),
        pytest.param("Standup on 3 May:\n\n1.\n\n2. Ann shipped the parser yesterday", id="empty-number"),
        pytest.param("Friday was calm. The parser:\n\u2022 Ann shipped it yesterday", id="dot-in-the-sentence-of-the-line"),
        pytest.param("1. Friday:\n1) Ann shipped the parser yesterday", id="number-with-another-sign"),
        pytest.param("- Bo is out\n1. Friday:\n- Ann shipped the parser yesterday", id="bullet-under-a-number-after-a-bullet"),
        pytest.param("- Notes from\n  3 May:\n  - Bo is out\n\n  Ann shipped it yesterday", id="paragraph-of-a-wrapped-item"),
        pytest.param(
            "Notes:\nStandup on 3 May,\n\u2013 all of it:\n- Ann shipped it yesterday", id="wrapped-at-a-dash-after-a-colon"
        ),
    ],
)
def test_a_list_under_a_line_that_gives_its_day_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-list-line`, `red_proofs.toml#relative-dates-list-indented-line`,
    `red_proofs.toml#relative-dates-list-under-a-number`, `red_proofs.toml#relative-dates-list-code-between`,
    `red_proofs.toml#relative-dates-list-marks`, `red_proofs.toml#relative-dates-list-emoji-list`,
    `red_proofs.toml#relative-dates-list-emoji-bold`, `red_proofs.toml#relative-dates-list-emoji-class`,
    `red_proofs.toml#relative-dates-list-en-dash`, `red_proofs.toml#relative-dates-list-item-paragraph`,
    `red_proofs.toml#relative-dates-emphasis`, `red_proofs.toml#relative-dates-emphasis-end`."""
    assert _found(text) == []
    assert _found(text.replace("\n", "\r\n")) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Notes from the standup:\n- Ann shipped the parser yesterday", id="line-without-a-time"),
        pytest.param("Three things to fix:\n- The parser broke yesterday", id="line-with-a-number"),
        pytest.param("Notes from Friday's standup\n- Ann shipped the parser yesterday", id="line-without-a-colon"),
        pytest.param("Bo:\n- I shipped the parser yesterday", id="speaker"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nWe met yesterday.", id="text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n\nWe met yesterday.", id="text-after-blank-lines"),
        pytest.param("We met yesterday. Standup on 3 May:\n- Bo is out", id="text-before"),
        pytest.param("Our plan for May:\n\nWe met yesterday.", id="no-list"),
        pytest.param("Our plan for May:\n\nWe ate.\n\n- We met yesterday.", id="text-between"),
        pytest.param("Our plan for May:\n\n---\n\n- We met yesterday.", id="break-between"),
        pytest.param("Our plan for May:\n\n- Bo is out\n\n---\n\n- We met yesterday.", id="break-after"),
        pytest.param("Deploy:\n\n    make all\n\n- We met yesterday.", id="indented-code-under-a-plain-line"),
        pytest.param("Release 1.2:\n\n   Bo ate.\n\n- We met yesterday.", id="indented-text-between"),
        pytest.param("## Deploy\n    make all\n\n- We met yesterday.", id="code-under-a-plain-heading"),
        pytest.param("## Release 1.2:\n   Bo ate.\n\n- We met yesterday.", id="text-under-a-heading"),
        pytest.param("Release 1.2:\n\n    make all\n\nBo ate.\n\n- We met yesterday.", id="text-after-indented-code"),
        pytest.param("Bo came on Friday\n\nThe parser:\n- Ann shipped it yesterday", id="time-in-another-paragraph"),
        pytest.param("We ate. Bo came on Friday.\nHe left. The parser:\n- Ann shipped it yesterday", id="time-in-another-line"),
        pytest.param("- Friday:\n- Ann shipped the parser yesterday", id="sibling-with-a-colon"),
        pytest.param("1. Friday:\n2. Ann shipped the parser yesterday", id="numbered-sibling-with-a-colon"),
        pytest.param("1. Friday:\n- Bo is out\n2. The parser:\n- Ann shipped it yesterday", id="next-number"),
        pytest.param("1. Friday:\n\n- Bo is out\n\n2. The parser:\n\n- Ann shipped it yesterday", id="next-number-blank-lines"),
        pytest.param("- Bo spoke on\n  3 May:\n- Ann shipped the parser yesterday", id="wrapped-sibling-with-a-colon"),
        pytest.param("- Bo\n\n  On 3 May:\n- Ann shipped the parser yesterday", id="sibling-paragraph-with-a-colon"),
        pytest.param("- Bo\n\n  On 3 May:\n\n  - Cy ate\n- Ann shipped it yesterday", id="after-a-list-under-a-paragraph"),
        pytest.param("1. Bo spoke on\n   3 May:\n2. Ann shipped the parser yesterday", id="numbered-wrapped-sibling"),
        pytest.param("- Bo\n  - Cy\n\n  On 3 May:\n- Ann shipped the parser yesterday", id="sibling-after-an-inner-paragraph"),
        pytest.param("  - Bo\n- Cy\n\n  On 3 May:\n- Ann shipped the parser yesterday", id="sibling-after-a-less-indented-item"),
        pytest.param("1. Bo\n\n   On 3 May:\n\n2. Ann shipped the parser yesterday", id="paragraph-in-a-number"),
        pytest.param("10. Bo\n\n    On 3 May:\n\n11. Ann shipped the parser yesterday", id="paragraph-in-two-digits"),
        pytest.param(" -\tBo\n\n    On 3 May:\n\n -\tAnn shipped the parser yesterday", id="paragraph-in-a-tabbed-item"),
        pytest.param("- Crew\n  - Bo\n\n    On 3 May:\n\n  - Ann shipped it yesterday", id="paragraph-in-a-nested-item"),
        pytest.param("- Friday:\n  - Bo is out\n- Ann shipped the parser yesterday", id="after-a-nested-list"),
        pytest.param("- Friday:\n  - Bo is out\n- Cy ate\n- Ann shipped the parser yesterday", id="second-item-after-a-nested-list"),
        pytest.param("- Friday:\n  - Bo is out\n\nAnn shipped the parser yesterday", id="text-after-a-nested-list"),
        pytest.param("Standup on 3 May:\n- Bo is out\n## Parser\n- Ann shipped it yesterday", id="heading-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nThe parser:\n- Ann shipped it yesterday", id="second-list"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n`Parser`:\n\n- Ann shipped it yesterday", id="second-list-code"),
        pytest.param("The parser:\n\n\u2705 Ann shipped it yesterday", id="tick-under-a-plain-line"),
        pytest.param("\u2705 Friday:\n\n\u2705 Ann shipped the parser yesterday", id="sibling-tick"),
        pytest.param("a) Friday:\n\nb) Ann shipped the parser yesterday", id="sibling-letter"),
        pytest.param("\u2705 Friday:\n- Bo is out.\n\u2705 Ann shipped the parser yesterday", id="next-tick"),
        pytest.param("\u2022 Friday:\n\u2022 The parser:\n- Ann shipped it yesterday", id="list-under-the-next-dot"),
        pytest.param("1. Crew\n  - Friday:\n    - Bo is out\n2. Ann shipped it yesterday", id="next-number-after-a-shallow-list"),
        pytest.param("Standup on 3 May:\n\u2022 Bo is out.\n\nWe met yesterday.", id="text-after-dots"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nI\u2019m late. We met yesterday.", id="apostrophe"),
        pytest.param("Our plan for May:\n\n\u2014\u2014\u2014\n\n- We met yesterday.", id="line-of-dashes"),
        pytest.param("9. Friday:\n\n10. Ann shipped the parser yesterday", id="sibling-two-digits"),
        pytest.param("Done yesterday:\n\u2022 Bo fixed the parser", id="phrase-in-the-line-over-dots"),
        pytest.param("- Done yesterday:\n  \u2705 Bo fixed the parser\n  \u2705 Cy ate", id="phrase-in-an-item-over-ticks"),
        pytest.param("Decisions:\n- Ship on Monday\nActions:\n- Ann shipped it yesterday", id="label-right-under-a-list"),
        pytest.param("**Bo:**\n- out until Friday\n**Ann:**\n- shipped the parser yesterday", id="bold-label-right-under-a-list"),
        pytest.param("\u2705 Parser:\n- Bo is out until Friday\n\u2705 Docs:\n- Ann wrote them yesterday", id="tick-label-after-a-list"),
        pytest.param("a) Parser:\n   - Bo is out until Friday\nb) Docs:\n   - Ann wrote them yesterday", id="letter-label-after-a-list"),
        pytest.param("We met on Friday\n\u2705 Parser:\n- Ann shipped it yesterday", id="tick-label-right-under-text"),
        pytest.param("\u2705 Friday:\n- Bo is out\n\u2705 Ann shipped the parser yesterday", id="next-tick-without-a-stop"),
        pytest.param("1. Crew\n- Friday:\n  - Bo is out\n2. Ann shipped the parser yesterday", id="next-number-after-a-bullet"),
        pytest.param("- Crew\n  1. Friday:\n  - Bo is out\n- Ann shipped the parser yesterday", id="next-bullet-after-an-inner-number"),
        pytest.param("- Friday:\n  - Bo is out\n\u2705 Ann shipped the parser yesterday", id="other-mark-left-of-the-list"),
        pytest.param("1. Crew\n  - Friday:\n2. Ann shipped the parser yesterday", id="next-number-after-a-shallow-bullet"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nyesterday we met", id="phrase-opens-the-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n\U0001f389 We shipped it yesterday", id="emoji-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n:tada: We shipped it yesterday", id="emoji-name-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n:100: We shipped it yesterday", id="emoji-number-name-text-after"),
        pytest.param("Friday:\n- Bo is out\n\n\u23f0 We met yesterday", id="clock-text-after"),
        pytest.param("Friday:\n1. Bo is out\n\n\u25b6\ufe0f Ann shipped it yesterday", id="play-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n**\U0001f389 We shipped it yesterday!**", id="bold-emoji-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n\u2014 Ann shipped it yesterday", id="dash-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n... and Ann shipped it yesterday", id="dots-text-after"),
        pytest.param("Friday:\n\u2705 Bo is out\n\n\u2014 Ann left yesterday.", id="dash-text-after-ticks"),
        pytest.param("Friday:\n\u2705 Bo is out\n\n... and Bo left yesterday.", id="dots-text-after-ticks"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n\u2026 and Ann shipped it yesterday", id="ellipsis-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nGood. We met yesterday.", id="short-sentence-after"),
        pytest.param("  Standup on 3 May:\n  - Bo is out\n\n  We met yesterday.", id="text-after-in-an-indented-note"),
        pytest.param("Bo came on Friday\n\n\u2013 The parser:\n- Ann shipped it yesterday", id="dash-label-after-text"),
        pytest.param("\u2013 Bo is out until Friday\n\u2013 The parser:\n- Ann shipped it yesterday", id="dash-label-after-a-dash"),
        pytest.param("A. Friday:\n\nB. Ann shipped the parser yesterday", id="sibling-capital-letter"),
        pytest.param("\U0001f4c5 Friday:\n- Bo is out\n\n\U0001f680 Launch:\n- Ann shipped it yesterday", id="emoji-label-after-a-blank-line"),
        pytest.param(
            "\u2705 Done on Friday:\n- Parser\n\n\u23f3 Pending:\n- Bo asked for the key yesterday", id="hourglass-label-after-a-blank-line"
        ),
        pytest.param(
            "**\U0001f4c5 Friday:**\n- Bo is out\n\n**\U0001f680 Launch:**\n- Ann shipped it yesterday", id="bold-emoji-label-after-a-blank-line"
        ),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n*Ann* shipped it yesterday.", id="italic-text-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n\u20ac500 came in yesterday.", id="money-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n100% of tests passed yesterday.", id="percent-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n-5 degrees were measured yesterday.", id="minus-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n3.x broke yesterday.", id="version-after"),
        pytest.param("- Friday:\n-  Ann shipped the parser yesterday", id="sibling-with-two-blanks"),
        pytest.param("- Crew\n  - Friday:\n    - Bo is out\n\n  Ann shipped it yesterday", id="text-after-a-list-in-an-item"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\nAnn: we met yesterday.", id="speaker-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n(Cy is in.)\n- We met yesterday.", id="brackets-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n= Crew =\n- We met yesterday.", id="equals-signs-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n| Crew |\n- We met yesterday.", id="table-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n<!-- crew -->\n\n- We met yesterday.", id="comment-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n> Cy ate\n\n- We met yesterday.", id="quotation-after"),
        pytest.param("Standup on 3 May:\n- Bo is out\n\n<code>a</code> ran\n\n- We met yesterday.", id="code-after"),
        pytest.param("Release 1.2:\n#1 is done\n-5 degrees\n3.5 km\nWe met.\n\nWe met yesterday.", id="no-items"),
    ],
)
def test_a_list_under_another_line_and_the_text_around_a_list_are_dated(text: str) -> None:
    """`red_proofs.toml#relative-dates-list-end`, `red_proofs.toml#relative-dates-list-siblings`,
    `red_proofs.toml#relative-dates-list-label`, `red_proofs.toml#relative-dates-list-next-item`,
    `red_proofs.toml#relative-dates-list-emoji-text`, `red_proofs.toml#relative-dates-list-emoji-bold`,
    `red_proofs.toml#relative-dates-list-emoji-class`."""
    for form in (text, text.replace("\n", "\r\n")):
        assert [form[item.start:item.end] for item in find_relative_dates(form, SAID)] == ["yesterday"]


@pytest.mark.parametrize(
    "title",
    [
        pytest.param("## 3 May", id="heading"),
        pytest.param("## 3 May ##", id="closed-heading"),
        pytest.param("3 May\n-----", id="underlined"),
        pytest.param("Crew log, 3 May\n===", id="underlined-first-level"),
        pytest.param("3 May:", id="colon"),
        pytest.param("3 May", id="only-a-day"),
        pytest.param("Monday - 3 May", id="only-a-day-with-a-dash"),
        pytest.param("**Crew, 3 May**", id="bold"),
        pytest.param("__Crew, 3 May__:", id="bold-colon"),
        pytest.param("We met Bo. On Monday we agreed:", id="last-sentence"),
        pytest.param("## Plan for 19 May", id="plan"),
        pytest.param("## May 3rd", id="month-first"),
        pytest.param("## Apr. 28", id="month-with-a-stop"),
        pytest.param("## 28-Apr-2023", id="month-between-dashes"),
        pytest.param("## 3 of May", id="of"),
        pytest.param("# 2023-05-03", id="iso"),
        pytest.param("# 2023-05-03T09:30", id="iso-with-a-time"),
        pytest.param("## 03.05.2023", id="dots"),
        pytest.param("## 03.05.23", id="short-year"),
        pytest.param("## Standup 5/3", id="slash"),
        pytest.param("## 24/7", id="day-before-month"),
        pytest.param("## Monday", id="weekday"),
        pytest.param("## Fri", id="short-weekday"),
        pytest.param("## Week 18", id="week"),
        pytest.param("## May 2023", id="month-and-year"),
        pytest.param("## April, 2023", id="month-comma-year"),
        pytest.param("## 2023-04", id="year-and-month"),
        pytest.param("## 04/2023", id="month-slash-year"),
        pytest.param("## April", id="month"),
        pytest.param("**April**", id="bold-month"),
        pytest.param("April:", id="month-colon"),
        pytest.param("## Wednesday", id="own-weekday-alone"),
        pytest.param("## Tuesday, 10 May", id="own-day-with-another-weekday"),
        pytest.param("## 10 May 2022", id="own-day-of-another-year"),
        pytest.param("## 10 May, notes for Friday", id="own-day-and-another"),
        pytest.param("## 8-10 May", id="own-day-ends-a-range"),
        pytest.param("## 8 - 10 May", id="own-day-ends-a-spaced-range"),
        pytest.param("## May 10-12", id="own-day-opens-a-range"),
        pytest.param("## 9 and 10 May", id="own-day-of-two"),
        pytest.param("## 3 May, 10:30", id="own-number-in-a-clock-time"),
        pytest.param("## 3rd May 10 a.m.", id="own-number-after-an-ordinal"),
        pytest.param("## 3 of May 10:30", id="own-number-after-of"),
        pytest.param("**3rd of May, 10 May**", id="own-day-after-another"),
        pytest.param("## 2022 May 10", id="own-day-after-another-year"),
        pytest.param("## Standup:03 May, 10:30", id="own-number-after-a-day-behind-a-colon"),
        pytest.param("## 10:10 May 3", id="own-number-in-the-minutes"),
    ],
)
def test_text_under_a_title_that_names_another_day_is_left_alone(title: str) -> None:
    """`red_proofs.toml#relative-dates-title-another-year`, `red_proofs.toml#relative-dates-title-bold-underscores`,
    `red_proofs.toml#relative-dates-title-dash`, `red_proofs.toml#relative-dates-title-day`,
    `red_proofs.toml#relative-dates-title-day-before-month`, `red_proofs.toml#relative-dates-title-line`,
    `red_proofs.toml#relative-dates-title-month`, `red_proofs.toml#relative-dates-title-number-before`,
    `red_proofs.toml#relative-dates-title-clock-hour`, `red_proofs.toml#relative-dates-title-clock-minutes`,
    `red_proofs.toml#relative-dates-title-own-range`,
    `red_proofs.toml#relative-dates-title-own-spaced-range`, `red_proofs.toml#relative-dates-title-underlined`,
    `red_proofs.toml#relative-dates-title-weekday-alone`."""
    text = f"{title}\n\nBo left.\n\nAnn shipped it yesterday."
    assert _found(text) == []
    assert _found(text.replace("\n", "\r\n")) == []


@pytest.mark.parametrize(
    "title",
    [
        pytest.param("## 10 May", id="own-day"),
        pytest.param("# Log 2023-05-10", id="own-iso"),
        pytest.param("# 2023-05-10T09:30", id="own-iso-with-a-time"),
        pytest.param("## 10.05.2023", id="own-dots"),
        pytest.param("## Wednesday, 10 May 2023", id="own-weekday"),
        pytest.param("## Wed May 10th", id="own-short-weekday"),
        pytest.param("## 2023-05-10 (10 May)", id="own-day-twice"),
        pytest.param("## 10 May, 10:30", id="own-day-with-a-clock-time"),
        pytest.param("## May 10, 10:30", id="own-month-first-with-a-clock-time"),
        pytest.param("## Minutes of May 10", id="own-day-after-of"),
        pytest.param("## 10:30 May 10", id="own-day-after-a-clock-time"),
        pytest.param("## 9am May 10", id="own-day-after-an-hour"),
        pytest.param("## Next steps", id="next"),
        pytest.param("## Release 1.2", id="version"),
        pytest.param("## Tests 14/20", id="count"),
        pytest.param("## May release", id="may-in-a-title"),
        pytest.param("## April's review", id="name"),
        pytest.param("May I ask:", id="verb"),
        pytest.param("For the hike tomorrow, remember:", id="counted-from-the-memo"),
        pytest.param("We met on Monday. I would check these:", id="day-in-an-earlier-sentence"),
        pytest.param("We met on 3 May.", id="sentence"),
        pytest.param("We agreed on the plan for\nFriday.", id="wrapped-sentence"),
        pytest.param("- 3 May:", id="item"),
        pytest.param("**Friday:** Bo left.", id="text-after-the-label"),
    ],
)
def test_text_under_another_title_is_dated(title: str) -> None:
    """`red_proofs.toml#relative-dates-title-count`, `red_proofs.toml#relative-dates-title-item`,
    `red_proofs.toml#relative-dates-title-last-sentence`, `red_proofs.toml#relative-dates-title-of`,
    `red_proofs.toml#relative-dates-title-clock-before`, `red_proofs.toml#relative-dates-title-ordinal-before`,
    `red_proofs.toml#relative-dates-title-own-day`, `red_proofs.toml#relative-dates-title-own-numbers`,
    `red_proofs.toml#relative-dates-title-own-weekday`,
    `red_proofs.toml#relative-dates-title-wrapped-sentence`. The cases that no row names are controls."""
    text = f"{title}\n\nAnn shipped it yesterday."
    assert _found(text)[-1:] == [("yesterday", "2023-05-09", "2023-05-09", False)]
    assert _found(text.replace("\n", "\r\n")) == _found(text)


@pytest.mark.parametrize(
    ("title", "said"), [pytest.param("## Tues 9 May", 9, id="tues"), pytest.param("## Thurs 11 May", 11, id="thurs")]
)
def test_the_memos_own_day_is_known_beside_a_longer_short_weekday(title: str, said: int) -> None:
    """`red_proofs.toml#relative-dates-title-own-day`, `red_proofs.toml#relative-dates-title-own-long-weekday`,
    `red_proofs.toml#relative-dates-title-own-weekday`."""
    assert len(_found(f"{title}\n\nAnn shipped it yesterday.", date(2023, 5, said))) == 1


@pytest.mark.parametrize(
    ("text", "dates"),
    [
        pytest.param("## 3 May\n\n### Parser\n\nAnn shipped it yesterday.", 0, id="lower-heading"),
        pytest.param("## 3 May\n\n### 10 May\n\nAnn shipped it yesterday.", 0, id="own-day-below"),
        pytest.param("# May 2023\n\n## 3 May\n\nAnn shipped it yesterday.", 0, id="day-in-the-section-of-a-month"),
        pytest.param("3 May\n===\n\nParser\n---\n\nAnn shipped it yesterday.", 0, id="second-level-with-a-line-under-it"),
        pytest.param("## 3 May\n\nParser:\n\nAnn shipped it yesterday.", 0, id="label"),
        pytest.param("## 3 May\n\nBo left.\n\n## Parser\n\nAnn shipped it yesterday.", 1, id="same-level"),
        pytest.param("### 3 May\n\nBo left.\n\n## Parser\n\nAnn shipped it yesterday.", 1, id="higher-heading"),
        pytest.param("3 May:\n\nBo left.\n\nParser:\n\nAnn shipped it yesterday.", 0, id="label-after-a-label"),
        pytest.param("3 May:\n\nBo left.\n\n10 May:\n\nAnn shipped it yesterday.", 1, id="own-day-after-a-label"),
        pytest.param("3 May:\n\nBo left.\n\n## Parser\n\nAnn shipped it yesterday.", 1, id="heading-after-a-label"),
        pytest.param("## 3 May\n\nBo left.\n\n## 10 May\n\nAnn shipped it yesterday.", 1, id="own-day-after"),
        pytest.param("3 May:\n\nBo left.\n\n10 May:\n- Cy is out\n\nAnn shipped it yesterday.", 1, id="own-day-over-a-list"),
        pytest.param("## 3 May\n\nBo left.\n---\n\nAnn shipped it yesterday.", 0, id="sentence-over-a-rule"),
        pytest.param("3 May:\n\nWe met on Monday. I would check these:\n\nAnn shipped it yesterday.", 0, id="day-in-an-earlier-sentence"),
        pytest.param("## 3 May\n\nRun this:\n\n    # install\n    make all\n\nAnn shipped it yesterday.", 0, id="comment-in-indented-code"),
        pytest.param("## 3 May\n- Ann shipped it yesterday", 0, id="list-under-a-heading"),
        pytest.param("**3 May**\n- Ann shipped it yesterday", 0, id="list-under-bold"),
        pytest.param("We met yesterday.\n\n## 3 May\n\nBo left.", 1, id="text-before"),
        pytest.param("## 3 May\n- Bo is out\n\nAnn shipped it yesterday.", 0, id="text-after-a-list"),
        pytest.param("Friday:\n- Bo is out\n\nAnn shipped it yesterday.", 1, id="text-after-a-labelled-list"),
        pytest.param("```\n## 3 May\n```\n\nAnn shipped it yesterday.", 1, id="heading-in-code"),
    ],
)
def test_how_far_a_title_reaches(text: str, dates: int) -> None:
    """`red_proofs.toml#relative-dates-title-code`, `red_proofs.toml#relative-dates-title-day`,
    `red_proofs.toml#relative-dates-title-indented`, `red_proofs.toml#relative-dates-title-label`,
    `red_proofs.toml#relative-dates-title-line`, `red_proofs.toml#relative-dates-title-lower-heading`,
    `red_proofs.toml#relative-dates-title-over-a-list`, `red_proofs.toml#relative-dates-title-over-a-rule`,
    `red_proofs.toml#relative-dates-title-own-day`, `red_proofs.toml#relative-dates-title-own-label`,
    `red_proofs.toml#relative-dates-title-same-level`, `red_proofs.toml#relative-dates-title-in-a-section`,
    `red_proofs.toml#relative-dates-title-underline-level`. The cases that no row names are controls."""
    assert len(_found(text)) == len(_found(text.replace("\n", "\r\n"))) == dates


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("She wrote 'I arrived yesterday by train' on the card.", id="straight"),
        pytest.param("She wrote \u2018I arrived yesterday by train\u2019 on the card.", id="curly"),
        pytest.param("She wrote 'The pilots' flight arrived yesterday by noon' on the card.", id="possessive"),
        pytest.param("She said 'I arrived yesterday and told 'em to wait' on the recording.", id="elision"),
        pytest.param('She said "hello". I arrived yesterday.', id="beside-a-quotation"),
        pytest.param("> She wrote:\nI arrived yesterday.", id="quoted-line-goes-on"),
    ],
)
def test_a_paragraph_with_a_quotation_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-quotation`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('She wrote "Dear Bo.\n\nI arrived yesterday.\n\nYours, Ann" on a card.', id="straight"),
        pytest.param("She wrote \u201cDear Bo.\n\nI arrived yesterday.\n\nYours, Ann\u201d.", id="curly"),
    ],
)
def test_a_quotation_goes_on_into_the_next_paragraph(text: str) -> None:
    """`red_proofs.toml#relative-dates-long-quotation`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("~~~~\n~~~\n\nrun yesterday\n\n~~~~", id="shorter-inner-marker"),
        pytest.param("````\n```\n\nrun yesterday\n\n````", id="shorter-inner-backticks"),
        pytest.param("~~~\n```\n\nrun yesterday\n\n~~~", id="other-inner-marker"),
        pytest.param("```\na ``` b\n\nrun yesterday\n\n```", id="marker-inside-a-line"),
        pytest.param("```\na\n\nrun yesterday\n\nb\n```", id="blank-lines"),
        pytest.param("Run this: ```\na\n\nrun yesterday\n\nb\n```", id="opened-after-words"),
        pytest.param("~~~\r\na\r\n\r\nrun yesterday\r\n~~~", id="crlf"),
        pytest.param("~~~\na\n\nrun yesterday", id="unclosed"),
        pytest.param("<blockquote>\n\nI arrived yesterday.\n\n</blockquote>", id="html"),
        pytest.param("```\na\n``````\n\nrun yesterday\n\n```", id="rest-of-a-longer-marker"),
        pytest.param("```\n- ```\n\nrun yesterday\n\n```", id="marker-in-a-list"),
        pytest.param("~~~\n``` ~~~\n\nrun yesterday\n\n~~~", id="marker-after-another"),
        pytest.param("~~~\r\n``` ~~~\r\n\r\nrun yesterday\r\n\r\n~~~", id="marker-after-another-crlf"),
        pytest.param("<pre>\n\nrun yesterday\n\n</pre>", id="pre"),
        pytest.param("<code>\n\nrun yesterday\n\n</code>", id="code"),
        pytest.param("<q>\n\nrun yesterday\n\n</q>", id="q"),
        pytest.param('<pre class="x">\n\nrun yesterday\n\n</pre>', id="html-attribute"),
        pytest.param("<PRE>\n\nrun yesterday\n\n</PRE>", id="html-capitals"),
        pytest.param("<pre>\n\nrun yesterday", id="html-unclosed"),
        pytest.param("<pre></prefix>\n\nrun yesterday\n\n</pre>", id="html-other-end"),
        pytest.param("<pre></code>\n\nrun yesterday\n\n</pre>", id="html-other-tag"),
        pytest.param(
            "<blockquote>\n\n<blockquote>\n\nI arrived yesterday.\n\n</blockquote>\n\n</blockquote>", id="html-nested"
        ),
        pytest.param(
            "<blockquote>\n<blockquote>\na\n</blockquote>\n\nI arrived yesterday.\n\n</blockquote>",
            id="html-after-an-inner-one",
        ),
        pytest.param('<q>a <q cite="x">b</q>\n\nrun yesterday\n\n</q>', id="html-after-inner-attribute"),
        pytest.param("<q>a <Q>b</q>\n\nrun yesterday\n\n</q>", id="html-after-inner-capitals"),
        pytest.param("Use the <q> tag.\n\n<q>a</q>\n\nrun yesterday", id="html-named-before"),
    ],
)
def test_a_block_of_code_or_quoted_html_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-code-block`,
    `red_proofs.toml#relative-dates-fence-character`,
    `red_proofs.toml#relative-dates-fence-inside-line`,
    `red_proofs.toml#relative-dates-fence-rest`,
    `red_proofs.toml#relative-dates-fence-shorter`,
    `red_proofs.toml#relative-dates-html-depth`,
    `red_proofs.toml#relative-dates-html-depth-attribute`,
    `red_proofs.toml#relative-dates-html-depth-capitals`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("See ```a``` here.\n\nWe met yesterday.", id="on-one-line"),
        pytest.param("```\na\n````\n\nWe met yesterday.", id="longer-marker"),
        pytest.param("> ```\n> a\n> ```\n\nWe met yesterday.", id="quoted-marker"),
        pytest.param("> > > ```\n> > > a\n> > > ```\n\nWe met yesterday.", id="deeply-quoted-marker"),
        pytest.param("- ```\n\ta\n\t```\n\nWe met yesterday.", id="marker-after-a-tab"),
        pytest.param("- a\n\n    ```\n    a\n    ```\n\nWe met yesterday", id="marker-after-four-spaces"),
        pytest.param("````\na\n````\n\nWe met yesterday.", id="four-backticks"),
        pytest.param("```\na\n`````\n\nWe met yesterday.", id="two-marks-longer"),
        pytest.param("~~~\na\n~~~\n\nWe met yesterday.", id="three-tildes"),
        pytest.param("~~~~\na\n~~~~\n\nWe met yesterday.", id="four-tildes"),
        pytest.param(f"{'`' * 130}\na\n{'`' * 130}\n\nWe met yesterday.", id="long-backticks"),
        pytest.param(f"{'~' * 130}\na\n{'~' * 130}\n\nWe ran.\n\nyesterday we met.", id="long-tildes"),
        pytest.param("<pre>a</pre>\n\nWe met yesterday.", id="html"),
        pytest.param("<q>a <q>b</q></q>\n\nWe met yesterday.", id="html-nested"),
        pytest.param("<q>a</q> <q>b</q>\n\nWe met yesterday.", id="html-twice"),
        pytest.param("<pre><code>a</code></pre>\n\nWe met yesterday.", id="html-around-another-kind"),
    ],
)
def test_text_after_a_closed_block_is_dated(text: str) -> None:
    """`red_proofs.toml#relative-dates-fence-first-line`,
    `red_proofs.toml#relative-dates-fence-longer`,
    `red_proofs.toml#relative-dates-fence-quoted`,
    `red_proofs.toml#relative-dates-fence-tab`,
    `red_proofs.toml#relative-dates-fence-three`,
    `red_proofs.toml#relative-dates-fence-tildes`,
    `red_proofs.toml#relative-dates-html-end`,
    `red_proofs.toml#relative-dates-html-other-kind`."""
    assert [item[0] for item in _found(text)] == ["yesterday"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("``\n\nWe met yesterday.", id="two-backticks"),
        pytest.param("~~\n\nWe met yesterday.", id="two-tildes"),
        pytest.param("<quote>\n\nWe met yesterday.", id="longer-tag"),
        pytest.param("I read the code.\n\nWe met yesterday.", id="word"),
    ],
)
def test_text_after_what_opens_no_block_is_dated(text: str) -> None:
    """`red_proofs.toml#relative-dates-opening-short`,
    `red_proofs.toml#relative-dates-opening-word`."""
    assert [item[0] for item in _found(text)] == ["yesterday"]


@pytest.mark.parametrize("mark", [pytest.param("`", id="backticks"), pytest.param("~", id="tildes")])
def test_a_long_fence_holds_its_blank_lines(mark: str) -> None:
    """`red_proofs.toml#relative-dates-fence-length`."""
    fence = mark * 130
    assert _found(f"{fence}\n\nWe met yesterday.\n\n{fence}") == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("An example:\n\n    run yesterday\n", id="spaces"),
        pytest.param("An example:\n\n \trun yesterday\n", id="tab"),
        pytest.param("An example:\n\n\n    run yesterday\n", id="two-blank-lines"),
        pytest.param("An example:\n\n\n\n    run yesterday\n", id="three-blank-lines"),
        pytest.param("An example:\n\n\n\n\n    run yesterday\n", id="four-blank-lines"),
        pytest.param("An example:\r\n\r\n\r\n    run yesterday\r\n", id="two-blank-lines-crlf"),
        pytest.param("An example:\n  \n \n    run yesterday\n", id="blank-lines-with-spaces"),
        pytest.param("An example:\n\t\n    run yesterday\n", id="blank-line-with-a-tab"),
        pytest.param("    run yesterday\n", id="first-line"),
        pytest.param("\n    run yesterday\n", id="after-an-empty-first-line"),
        pytest.param(" \r\n    run yesterday\r\n", id="after-a-blank-first-line-crlf"),
    ],
)
def test_indented_code_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-indented-code`, `red_proofs.toml#relative-dates-code-under-heading`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("# Job", id="heading"),
        pytest.param("   ###### Job", id="deepest-heading"),
        pytest.param("#\tJob", id="heading-tab"),
        pytest.param("##", id="empty-heading"),
        pytest.param("Job\n===", id="underline"),
        pytest.param("Job\n   = ", id="shortest-underline"),
        pytest.param("Job\n--\t", id="dash-underline"),
        pytest.param("Job\n-", id="one-dash-underline"),
        pytest.param("***", id="break"),
        pytest.param("   ___ ", id="break-underscores"),
        pytest.param("- - -", id="break-spaces"),
        pytest.param("We met.\n*\t *\t*  *", id="break-after-prose"),
        pytest.param("[job]: /url", id="link-definition"),
        pytest.param("[1\\]]: /url (We met)", id="link-definition-title"),
        pytest.param("<!-- note -->", id="html-comment"),
        pytest.param("<!--\nnote -->", id="end-of-a-comment"),
        pytest.param("| Job | Crane |\n| --- | --- |\n| Bo | red |", id="table"),
        pytest.param("Crew:\nJob | Crane\n--- | ---\nBo | red\nAnn", id="table-row-without-a-pipe"),
    ],
)
def test_indented_code_right_under_a_line_that_is_no_prose_is_left_alone(line: str) -> None:
    """`red_proofs.toml#relative-dates-code-under-heading`, `red_proofs.toml#relative-dates-code-after-pipe`."""
    for code in ("    run", "\trun", "   \trun", "        run", "\t\t./run"):
        text = f"{line}\n{code} yesterday\n"
        assert _found(text) == []
        assert _found(text.replace("\n", "\r\n")) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("- ## Job\n      run yesterday\n", id="heading"),
        pytest.param("10. Deploy\n    ## Job\n        run yesterday\n", id="heading-under-an-item"),
        pytest.param("- ***\n      run yesterday\n", id="break"),
        pytest.param("- Job\n  ===\n      run yesterday\n", id="underline"),
        pytest.param("- 1.\n         run yesterday\n", id="empty-items"),
        pytest.param("- [job]: /url\n      run yesterday\n", id="link-definition"),
        pytest.param("- <!-- note -->\n      run yesterday\n", id="html"),
    ],
)
def test_indented_code_in_a_list_is_left_alone(text: str) -> None:
    """`red_proofs.toml#relative-dates-code-under-heading`."""
    assert _found(text) == []
    assert _found(text.replace("\n", "\r\n")) == []


@pytest.mark.parametrize(
    "marker",
    [
        pytest.param("-     ", id="dash"),
        pytest.param("+     ", id="plus"),
        pytest.param("*      ", id="star"),
        pytest.param("1.     ", id="number"),
        pytest.param("123456789)     ", id="long-number"),
        pytest.param("-\t\t", id="tabs"),
        pytest.param("-\t  ", id="tab-and-spaces"),
        pytest.param("1.  \t", id="spaces-and-tab"),
        pytest.param("We ate:\n  -     ", id="indented-marker"),
        pytest.param("- We ate\n\t-     ", id="marker-after-a-tab"),
        pytest.param("- - 1.     ", id="marker-in-an-item"),
    ],
)
def test_code_on_the_line_of_a_list_marker_is_left_alone(marker: str) -> None:
    """`red_proofs.toml#relative-dates-code-after-marker`."""
    assert _found(f"{marker}run yesterday\n") == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We won\n    # Job\n    We met yesterday.", id="indented-hash"),
        pytest.param("We won\n    ===\n    We met yesterday.", id="indented-underline"),
        pytest.param("We won\n= =\n    We met yesterday.", id="broken-underline"),
        pytest.param("We won\n=-\n    We met yesterday.", id="mixed-underline"),
        pytest.param("We won\n**\n    We met yesterday.", id="two-stars"),
        pytest.param("We won\n*_*\n    We met yesterday.", id="mixed-break"),
        pytest.param("We won\n42\n    We met yesterday.", id="digits"),
        pytest.param("We won -> we ate\n    and met yesterday.", id="arrow"),
        pytest.param("<3 We won\n    and met yesterday.", id="less-than"),
        pytest.param("Bo | red\n- We won and\n    met yesterday.", id="item-under-a-table-row"),
        pytest.param("We won |\n    and met yesterday.", id="pipe-at-the-end"),
        pytest.param("- \tWe met yesterday.", id="blank-and-tab-after-a-marker"),
    ],
)
def test_an_indented_line_under_a_line_that_could_end_a_paragraph_is_left_alone(text: str) -> None:
    """Prose in Markdown: under a line without letters or with a heading mark, among others, an indented
    line is left alone. `red_proofs.toml#relative-dates-code-under-heading`,
    `red_proofs.toml#relative-dates-code-after-marker`, `red_proofs.toml#relative-dates-code-after-pipe`."""
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We met\n    yesterday.", id="under-prose"),
        pytest.param("We met\n\tyesterday.", id="under-prose-tab"),
        pytest.param("# Job\nWe met\n    yesterday.", id="under-prose-under-a-heading"),
        pytest.param("# Job\n   We met yesterday.", id="three-spaces-under-a-heading"),
        pytest.param("We ate.\n\n\n   We met yesterday.", id="three-spaces-after-blank-lines"),
        pytest.param("\n\nWe met yesterday.", id="after-empty-first-lines"),
        pytest.param("#job\n    We met yesterday.", id="hashtag"),
        pytest.param("####### Job\n    We met yesterday.", id="seven-hashes"),
        pytest.param("#5\n    We met yesterday.", id="hash-number"),
        pytest.param("We won\n#5 was ours\n    We met yesterday.", id="hash-number-and-words"),
        pytest.param("We won\n** we ate\n    We met yesterday.", id="stars-before-words"),
        pytest.param("We won ***\n    We met yesterday.", id="break-after-words"),
        pytest.param("We use C # here\n    We met yesterday.", id="hash-after-words"),
        pytest.param("We won [1]: gold\n    We met yesterday.", id="reference-after-words"),
        pytest.param("- We ate\n\tand met yesterday.", id="item"),
        pytest.param("10. We ate and\n    met yesterday.", id="numbered-item"),
        pytest.param("- We won\n  - We ate and\n    met yesterday.", id="item-in-an-item"),
        pytest.param("- **Ann**:\n    We met yesterday.", id="bold-item"),
        pytest.param("- [ ] We ate and\n      met yesterday.", id="task"),
        pytest.param("- [ ] We ate: ham\n      and met yesterday.", id="task-with-a-colon"),
        pytest.param("- [ ]\n      We met yesterday.", id="empty-task"),
        pytest.param("-    We met yesterday.", id="four-spaces-after-a-marker"),
        pytest.param("-\tWe met yesterday.", id="tab-after-a-marker"),
        pytest.param("-     \n  We met yesterday.", id="spaces-after-an-empty-marker"),
        pytest.param("1234567890.     We met yesterday.", id="number-too-long-for-a-marker"),
        pytest.param("We ate -     We met yesterday.", id="marker-after-words"),
        pytest.param("We won\n    and met yesterday.\nWe ate -> we left.", id="arrow-below"),
        pytest.param("We won\n    and met yesterday.\nBo | red", id="pipe-below"),
        pytest.param("We won\n    and met yesterday | Bo", id="pipe-after-the-phrase"),
        pytest.param("Bo |     and we met yesterday.", id="wide-gap-after-a-pipe"),
        pytest.param("Bo | red\n\nWe won\n    and met yesterday.", id="pipe-in-an-earlier-paragraph"),
        pytest.param("    run it\n\nWe met yesterday.", id="after-indented-code"),
        pytest.param("We met yesterday.\n# Job\n    ", id="spaces-at-the-end"),
    ],
)
def test_an_indented_line_that_goes_on_with_a_paragraph_is_dated(text: str) -> None:
    """`red_proofs.toml#relative-dates-indented-prose`."""
    for form in (text, text.replace("\n", "\r\n")):
        assert [form[item.start:item.end] for item in find_relative_dates(form, SAID)] == ["yesterday"]


def test_text_after_a_quotation_and_a_code_block_is_dated() -> None:
    text = 'She wrote "Dear Bo.\n\nYours, Ann" on a card.\n\n```\na\n\nb\n```\n\nWe met yesterday.'
    assert [item[0] for item in _found(text)] == ["yesterday"]


@pytest.mark.parametrize(
    "text",
    [
        "```\nrun yesterday\n```",
        "Use `date yesterday` here.",
        "```\nleft open yesterday",
        "x = yesterday",
        "yesterday = now()",
        "f(yesterday)",
        "date.yesterday",
        "logs/yesterday/a.txt",
        "yesterday.txt",
        "$yesterday",
        "date -d yesterday",
        "log --since yesterday",
        "SELECT 'yesterday'::date",
    ],
)
def test_code_is_left_alone(text: str) -> None:
    assert _found(text) == []


@pytest.mark.parametrize("text", ["la\u017ft week", "ye\u017fterday", "\u6628\u5929yesterday", ""])
def test_letters_outside_ascii_do_not_match_or_fail(text: str) -> None:
    assert _found(text) == []


def test_positions_hold_in_text_outside_ascii() -> None:
    text = "Caff\u00e8 \U0001f600 yesterday"
    assert [(item.words, text[item.start:item.end]) for item in find_relative_dates(text, SAID)] == [
        ("yesterday", "yesterday")
    ]


def test_long_lists_take_linear_time() -> None:
    """`red_proofs.toml#relative-dates-list-blank-line`."""
    nested = "".join(f"{' ' * (depth % 200)}- On 3 May:\n" for depth in range(1_000))
    text = "We ate:\n- We met yesterday\n\n" * 5_000 + "\nStandup on 3 May:\n" + "- We met yesterday\n" * 5_000 + nested
    text += "\n\u2022 The parser:\n\u2705 The build:" * 5_000 + "\n" + " " * 40_000
    started = time.perf_counter()
    assert len(find_relative_dates(text, SAID)) == 5_000
    assert time.perf_counter() - started < 20


def test_long_text_takes_linear_time() -> None:
    text = "We met yesterday. We ate two weeks ago. " * 8_000 + '\n\nHe said "no" and `x` yesterday.' * 8_000
    started = time.perf_counter()
    assert len(find_relative_dates(text, SAID)) == 16_000
    assert time.perf_counter() - started < 20


def _best_time(text: str) -> float:
    times = []
    for _ in range(3):
        started = time.perf_counter()
        find_relative_dates(text, SAID)
        times.append(time.perf_counter() - started)
    return min(times)


@pytest.mark.parametrize("mark", [pytest.param("`", id="backticks"), pytest.param("~", id="tildes")])
def test_long_fences_take_no_longer_than_ordinary_text(mark: str) -> None:
    """`red_proofs.toml#relative-dates-fence-time`."""
    fences = mark * 20_000 + "x" + mark * 19_999
    ordinary = "We met yesterday. We ate two weeks ago. " * 1_000
    assert len(fences) == len(ordinary)
    assert _best_time(fences) < _best_time(ordinary)


@pytest.mark.parametrize(
    ("value", "day"),
    [
        pytest.param("2023-05-08", date(2023, 5, 8), id="day"),
        pytest.param("2023-05-08T23:30:00-05:00", date(2023, 5, 8), id="behind-utc"),
        pytest.param("2023-05-08 00:30:00+02:00", date(2023, 5, 8), id="ahead-of-utc"),
        pytest.param("2023-05-08T23:30:00Z", date(2023, 5, 8), id="utc"),
    ],
)
def test_the_day_is_the_one_written_in_said_at(value: str, day: date) -> None:
    assert said_day(value) == day


@pytest.mark.parametrize(
    "value", ["yesterday", "", "2023-02-30", "2023-05-08T23:30:00", "0001-01-01", "9999-12-31"]
)
def test_a_said_at_that_names_no_usable_day_is_refused(value: str) -> None:
    with pytest.raises(ValueError):
        said_day(value)


def _memo(*front: str, body: str = "We met yesterday.\n") -> str:
    return "---\n" + "\n".join(front) + f"\n---\n{body}"


def _admitted(text: str) -> dict[str, object]:
    document = parse_document(text)
    return admit_said_at(document.meta, document.human_body, "a.md")


def test_a_memo_keeps_its_said_at_as_written() -> None:
    assert _admitted(_memo("type: note", 'said_at: "2023-05-08T23:30:00-05:00"')) == {
        "type": "note", SAID_AT_KEY: "2023-05-08T23:30:00-05:00",
    }


REPLY = "See below.\n\nOn Mon, May 1, 2023 at 9:00 AM Ann wrote:\nI came yesterday.\n"
FORWARD = "FYI\n\n---------- Forwarded message ---------\nI came yesterday.\n"
MAIL_HEADER = "FYI\n\nFrom: Ann\nSent: Monday\nTo: Bo\n\nI came yesterday.\n"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param(_memo("said_at: last week"), "not a date such as", id="not-a-date"),
        pytest.param(_memo("said_at: 2023-05-08T10:00:00"), "with its offset", id="no-offset"),
        pytest.param(_memo("said_at: 2023-05-08", "said_at: 2023-05-09"), "more than once", id="twice"),
        pytest.param(_memo("said_at: 2023-05-08", body=REPLY), "another message", id="reply"),
        pytest.param(_memo("said_at: 2023-05-08", body=FORWARD), "another message", id="forward"),
        pytest.param(_memo("said_at: 2023-05-08", body=MAIL_HEADER), "another message", id="mail-header"),
    ],
)
def test_an_unusable_said_at_is_dropped_with_its_reason(
    text: str, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert SAID_AT_KEY not in _admitted(text)
    assert "a.md" in caplog.text
    assert reason in caplog.text


def test_the_warning_does_not_repeat_the_line(caplog: pytest.LogCaptureFixture) -> None:
    """`red_proofs.toml#relative-dates-unreadable-repeated`."""
    with caplog.at_level(logging.WARNING):
        assert SAID_AT_KEY not in _admitted(_memo("said_at: 2023-05-08 # told to Ann in private"))
    assert "a.md" in caplog.text
    assert "Ann" not in caplog.text


def test_only_a_top_level_said_at_counts() -> None:
    nested = _admitted(_memo("said_at: 2023-05-08", "metadata:", "  said_at: 2020-01-01"))
    assert nested[SAID_AT_KEY] == "2023-05-08"


def test_the_served_form_names_the_day_and_says_who_worked_it_out() -> None:
    served = served_dates({SAID_AT_KEY: "2023-05-10", "ord": 0}, "We met yesterday. We ate two months ago.")
    assert served is not None
    assert served["said_at"] == "2023-05-10"
    assert "not part of the stored text" in str(served["note"])
    assert served["phrases"] == [
        {"words": "yesterday", "start": 7, "end": 16, "date": "2023-05-09"},
        {
            "words": "two months ago", "start": 25, "end": 39,
            "first_day": "2023-03-01", "last_day": "2023-03-31", "approximate": True,
        },
    ]


@pytest.mark.parametrize(
    "metadata", [{}, {"valid_from": "2023-05-10"}, {SAID_AT_KEY: 20230510}, {SAID_AT_KEY: "soon"}]
)
def test_without_a_usable_said_at_nothing_is_served(metadata: dict[str, object]) -> None:
    assert served_dates(metadata, "We met yesterday.") is None


def test_text_without_a_phrase_serves_nothing() -> None:
    assert served_dates({SAID_AT_KEY: "2023-05-10"}, "We met.") is None


FILLER = "The crane stood by the water and we painted it. "


@pytest.mark.parametrize(
    ("sentence", "marks"),
    [
        pytest.param("We signed the lease a year ago today.", "", id="cut-after"),
        pytest.param("We met the day before yesterday.", "", id="cut-before"),
        pytest.param("The cable arrived yesterday by truck.", '"', id="quotation"),
    ],
)
def test_a_piece_never_gives_a_date_the_whole_memo_does_not(sentence: str, marks: str) -> None:
    """`red_proofs.toml#relative-dates-cut-piece`."""
    wrong_alone = 0
    for shift in range(120):
        body = f"Anna wrote: {marks}{'x' * shift} {FILLER * 14}{sentence} {FILLER * 20}{marks}"
        whole = {item.first for item in find_relative_dates(body, SAID)}
        pieces = chunk_text(body)
        for meta, piece in zip(said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, body, pieces), pieces, strict=True):
            alone = {item.first for item in find_relative_dates(piece, SAID)}
            wrong_alone += not alone <= whole
            if SAID_AT_KEY in meta:
                assert alone <= whole
    assert wrong_alone, "no piece was cut where it alone gives a wrong date"


def test_the_pieces_of_a_code_block_give_no_dates() -> None:
    """`red_proofs.toml#relative-dates-cut-piece`."""
    body = "```\n" + "\n\n".join(["echo rerun yesterday so skip"] * 80) + "\n```\n\nWe met yesterday."
    metas = said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, body, chunk_text(body))
    assert len(metas) > 2
    assert not any(SAID_AT_KEY in meta for meta in metas[1:])


def test_the_pieces_of_a_list_under_a_line_that_gives_its_day_give_no_dates() -> None:
    """`red_proofs.toml#relative-dates-list-line`."""
    body = "Standup on 3 May:\n\n" + "\n\n".join([f"- Ann shipped the parser yesterday. {FILLER * 3}"] * 30)
    metas = said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, body, chunk_text(body))
    assert len(metas) > 2
    assert not any(SAID_AT_KEY in meta for meta in metas[1:])


def test_a_date_that_the_memo_rules_out_is_not_taken_for_another_one() -> None:
    """`red_proofs.toml#relative-dates-cut-piece-block`. The piece lost the indents of the memo, so the phrase under
    "Friday:" stands as far behind an earlier block as "yesterday" of the item before it stands in the memo."""
    nested = "".join(f"        - {word}\n\n" for word in ("docs", "tests", "build", "wiki", "site"))
    body = f"- Crew\n\n{nested}- We met yesterday\n\n- Friday:\n\n  - Anna shipped it yesterday"
    pieces = chunk_text(body)
    assert [len(find_relative_dates(text, SAID)) for text in (body, *pieces)] == [1, 2]
    assert said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, body, pieces) == [{}]


def test_a_piece_keeps_the_dates_that_the_whole_memo_gives() -> None:
    """`red_proofs.toml#relative-dates-cut-piece-overlap`, `red_proofs.toml#relative-dates-cut-piece-blanks`. The first
    paragraph is cut into pieces that overlap."""
    body = "\n\n".join([FILLER * 20, *(f"We met yesterday at gate {gate}. {FILLER * 3}" for gate in range(40))])
    meta = {SAID_AT_KEY: "2023-05-10", "type": "note"}
    pieces = chunk_text(body)
    assert len(pieces) > 3
    assert said_at_by_piece(meta, body, pieces) == [meta] * len(pieces)
    assert said_at_by_piece({"type": "note"}, body, ["We met"]) == [{"type": "note"}]


@pytest.mark.parametrize(
    ("overlap", "body", "dated"),
    [
        pytest.param(
            80, f"{FILLER * 16}We met yesterday.\n\n    We met yesterday.\n\nThe end.",
            [True, False], id="repeated-as-code",
        ),
        pytest.param(
            0, f"{'x' * 34} {FILLER * 15}We met yesterday. We met the day before yesterday.",
            [True, False], id="cut-without-overlap",
        ),
        pytest.param(
            80, f"{FILLER * 14}It rains. We met yesterday.{' We met the day before yesterday.' * 5}",
            [True, False], id="first-of-two-places",
        ),
        pytest.param(80, "\n\n  We met yesterday.\n\nWe ate.", [True], id="blank-lines-first"),
        pytest.param(
            80, "The `crane` broke. We met yesterday.\n\nWe met yesterday.", [True], id="no-overlap-after-a-blank-line",
        ),
        pytest.param(80, "We met yesterday.\n" * 80, [True, True], id="few-places"),
        pytest.param(80, "We met yesterday.\n" * 150, [True, True, False, False], id="too-many-places"),
    ],
)
def test_a_piece_is_dated_when_every_place_it_can_stand_at_gives_its_dates(
    overlap: int, body: str, dated: list[bool]
) -> None:
    """`red_proofs.toml#relative-dates-cut-piece` for the first three,
    `red_proofs.toml#relative-dates-cut-piece-first-place` for "first-of-two-places",
    `red_proofs.toml#relative-dates-cut-piece-blanks` for "blank-lines-first",
    `red_proofs.toml#relative-dates-cut-piece-no-overlap` for "no-overlap-after-a-blank-line",
    `red_proofs.toml#relative-dates-cut-piece-overlap` for "few-places" and
    `red_proofs.toml#relative-dates-cut-piece-places` for "too-many-places"."""
    metas = said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, body, chunk_text(body, overlap=overlap))
    assert [SAID_AT_KEY in meta for meta in metas] == dated


def test_pieces_that_are_not_in_the_memo_get_no_said_at() -> None:
    """`red_proofs.toml#relative-dates-rewritten-piece`."""
    assert said_at_by_piece({SAID_AT_KEY: "2023-05-10"}, "We met yesterday.", ["We  met yesterday."]) == [{}]


def test_brackets_follow_the_phrase_and_are_not_added_twice() -> None:
    text = "We met yesterday. We ate last week. It broke two weeks ago."
    bracketed = with_brackets(text, SAID)
    assert bracketed == (
        "We met yesterday [= 2023-05-09]. We ate last week [= 2023-05-01 to 2023-05-07]. "
        "It broke two weeks ago [\u2248 2023-04-26]."
    )
    assert with_brackets(bracketed, SAID) == bracketed
    possessive = with_brackets("Yesterday's walk", SAID)
    assert possessive == "Yesterday's [= 2023-05-09] walk"
    assert with_brackets(possessive, SAID) == possessive
