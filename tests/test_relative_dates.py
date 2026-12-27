"""A relative date phrase is dated from the day its memo was said, or left alone.

Red proofs: `red_proofs.toml#relative-dates-another-weekday`,
`red_proofs.toml#relative-dates-bracket-twice`,
`red_proofs.toml#relative-dates-cut-chunk`,
`red_proofs.toml#relative-dates-date-after`,
`red_proofs.toml#relative-dates-date-before`,
`red_proofs.toml#relative-dates-name`,
`red_proofs.toml#relative-dates-other-message`,
`red_proofs.toml#relative-dates-quotation`,
`red_proofs.toml#relative-dates-utc-day`,
`red_proofs.toml#relative-dates-two-readings`.
"""

from __future__ import annotations

import logging
import time
from datetime import date

import pytest

from recall.document import parse_document
from recall.relative_dates import (
    SAID_AT_KEY,
    admit_said_at,
    find_relative_dates,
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
        ("three days ago", "2023-05-07", "2023-05-07", False),
        ("10 days ago", "2023-04-30", "2023-04-30", False),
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
    ],
)
def test_a_phrase_that_names_no_one_date_is_left_alone(text: str) -> None:
    assert _found(text) == []


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("We watched the film Yesterday together.", id="film"),
        pytest.param("I saw Last Night in Soho.", id="two-words"),
        pytest.param("They show Last Week Tonight here.", id="show"),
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
    assert [item[0] for item in _found("I will hike tomorrow, and it's a Thursday.")] == ["tomorrow"]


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


def test_words_beside_a_quote_are_dated() -> None:
    assert [item[0] for item in _found('She said "hello" yesterday.\n\nIt was 5" wide.')] == ["yesterday"]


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


def test_long_text_takes_linear_time() -> None:
    text = 'We met yesterday, he said "no" and `x` two weeks ago. ' * 8_000
    started = time.perf_counter()
    assert len(find_relative_dates(text, SAID)) == 16_000
    assert time.perf_counter() - started < 20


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
        pytest.param(_memo("said_at: last week"), "expected a date", id="not-a-date"),
        pytest.param(_memo("said_at: 2023-05-08T10:00:00"), "needs its offset", id="no-offset"),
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


def test_only_a_top_level_said_at_counts() -> None:
    nested = _admitted(_memo("said_at: 2023-05-08", "metadata:", "  said_at: 2020-01-01"))
    assert nested[SAID_AT_KEY] == "2023-05-08"


def test_the_served_form_names_the_day_and_says_who_worked_it_out() -> None:
    served = served_dates({SAID_AT_KEY: "2023-05-10", "ord": 0}, "We met yesterday, two months ago too.")
    assert served is not None
    assert served["said_at"] == "2023-05-10"
    assert "not part of the stored text" in str(served["note"])
    assert served["phrases"] == [
        {"words": "yesterday", "start": 7, "end": 16, "date": "2023-05-09"},
        {
            "words": "two months ago", "start": 18, "end": 32,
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


def test_a_phrase_that_opens_a_later_chunk_may_be_cut_and_is_left_alone() -> None:
    metadata: dict[str, object] = {SAID_AT_KEY: "2023-05-10", "ord": 1}
    assert served_dates(metadata, "yesterday we met.") is None
    assert served_dates(metadata, "Yesterday we met.") is not None
    assert served_dates({**metadata, "ord": 0}, "yesterday we met.") is not None


def test_brackets_follow_the_phrase_and_are_not_added_twice() -> None:
    text = "We met yesterday, and last week, and two weeks ago."
    bracketed = with_brackets(text, SAID)
    assert bracketed == (
        "We met yesterday [= 2023-05-09], and last week [= 2023-05-01 to 2023-05-07], "
        "and two weeks ago [\u2248 2023-04-26]."
    )
    assert with_brackets(bracketed, SAID) == bracketed
    possessive = with_brackets("Yesterday's walk", SAID)
    assert possessive == "Yesterday's [= 2023-05-09] walk"
    assert with_brackets(possessive, SAID) == possessive
