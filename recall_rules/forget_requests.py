"""Find a user's request to forget something, inside the text of one message they wrote.

A rule for English, with no model. It reads text only: whether the words are the user's own is the
caller's knowledge, never something read out of the text. `recall.forget_requests` acts on what it
finds, and the prompt hook only points at it.

A request opens a sentence or a clause and addresses the assistant. Text that is not the user speaking is
skipped: code, quoted lines, quotation marks, forwarded mail and tagged pasted blocks. A request
whose target cannot be read with certainty is returned with `clear=False`, so a caller can ask
rather than guess.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

#: The setting that turns the feature on.
ENABLE_VARIABLE = "RECALL_FORGET_REQUESTS"
#: The audit event that opens a request, and the one that closes it (`recall.hidden_sources`).
FORGET_REQUEST_EVENT = "forget_request"
FORGET_REQUEST_CLOSED_EVENT = "forget_request_closed"
#: Appended to a request's id to give its closing event's id.
CLOSED_SUFFIX = ":closed"
#: The sources a tenant's open requests hide in one corpus (PostgreSQL). Parameters: the tenant,
#: `FORGET_REQUEST_EVENT`, the corpus's record scope, `CLOSED_SUFFIX`.
HIDDEN_SOURCES_SQL = (
    "SELECT DISTINCT jsonb_array_elements_text(o.payload->'hidden') FROM recall_audit_events o "
    "WHERE o.tenant_id = %s AND o.event_type = %s AND o.payload->>'scope' = %s "
    "AND NOT EXISTS (SELECT 1 FROM recall_audit_events c "
    "WHERE c.tenant_id = o.tenant_id AND c.event_id = o.event_id || %s)"
)
#: The same in a lite store, whose file holds one tenant. Parameters: `FORGET_REQUEST_EVENT`, `CLOSED_SUFFIX`.
LITE_HIDDEN_SOURCES_SQL = (
    "SELECT DISTINCT h.value FROM audit_events o, json_each(o.payload, '$.hidden') AS h "
    "WHERE o.event_type = ? AND NOT EXISTS (SELECT 1 FROM audit_events c WHERE c.event_id = o.event_id || ?)"
)

#: Characters of one message that are read. The rest is counted in `Detection.unread_chars`.
MAX_MESSAGE_CHARS = 20_000
#: Requests kept from one message; the rest are counted in `Detection.dropped`.
MAX_REQUESTS_PER_MESSAGE = 10
#: A target longer than this is not a subject somebody named.
MAX_TARGET_CHARS = 200
#: What follows the verb is read this far. Every pattern below runs on at most this much text.
_MAX_REQUEST_CHARS = 400


@dataclass(frozen=True)
class DetectedRequest:
    """One request. `target` is what to forget; `clear` is False when that cannot be told."""

    target: str
    clear: bool


@dataclass(frozen=True)
class Detection:
    requests: tuple[DetectedRequest, ...] = ()
    unread_chars: int = 0
    dropped: int = 0


_FENCE = re.compile(r"\s{0,3}(```|~~~)")
_OPEN_TAG = re.compile(r"\s*<([A-Za-z][\w-]*)(?:\s[^>]*)?>")
#: From one of these on, the message is mail or a page somebody else wrote.
_FORWARDED = re.compile(
    r"\s*(?:-{2,}\s*(?:forwarded|original)\s+message\b|begin forwarded message\b"
    r"|(?:from|sent|to|subject):\s\S|on\s.{1,120}\bwrote:\s*$)",
    re.I,
)
#: A double quotation mark, or the end of a sentence.
_MARK = re.compile(r"[\"“”«»]|(?<![.!?])[.!?]+(?=\s|$)")

_POLITE = re.compile(
    r"(?:(?:please|pls|plz|kindly|also|and|so|but|oh|ok|okay|now|actually|sorry|hey|hi|hello|wait|then|yeah|yes|well"
    r"|ugh|hmm|lol|haha|anyway|seriously|thanks|just|therefore)\b[ ,.]*)*"
    r"(?P<asked>(?:(?:would|do)\s+you\s+mind|(?:can|could|would|will)\s+(?:you|u|we)"
    r"|would\s+it\s+be\s+(?:possible|ok|okay)\s+(?:for\s+you\s+)?to|is\s+there\s+a\s+way\s+to)\s+)?"
    r"(?:(?:i\s+want|i\s+need|i'd\s+like|i\s+would\s+like|i'd\s+prefer|i\s+would\s+prefer|i'm\s+asking)\s+(?:you|u)\s+(?:\w+ly\s+)?to\s+"
    r"|(?:i'd|i\s+would)\s+(?:be\s+grateful|appreciate\s+it)\s+if\s+you(?:'d|\s+would|\s+could)\s+"
    r"|(?:you|u)\s+(?:can|should|must|may|need\s+to|have\s+to|might\s+as\s+well)\s+|let's\s+)?"
    r"(?:(?:please|pls|plz|just|kindly|now)\s+)*",
    re.I,
)
_FORGET = re.compile(
    r"(?:forget(?:ting)?|un-?learn|un-?remember|stop\s+remembering"
    r"|(?:do\s+not|don'?t|no\s+longer)\s+(?:(?:have|need)\s+to\s+)?remember)\b\s*",
    re.I,
)
#: These verbs are also ordinary tasks ("delete the draft"), so they need a memory object.
_ERASE = re.compile(
    r"(?:(?:eras|delet|remov|wip|scrap|scratch|scrubb?|purg|dump|dropp?|binn?|toss|chuck|trash|destroy|discard|disregard|expung"
    r"|clear|withdraw|unsav)(?:e|p|ing)?(?:\s+(?:out|away))?|lose|nuke|ditch|strike|get(?:ting)?\s+rid\s+of"
    r"|let(?:ting)?\s+go\s+of|(?:tak|throw)(?:e|ing)?\s+(?:out|off|away|back)"
    r"|(?:tak|gett?)(?:e|ing)?(?=\s.{1,120}?\s(?:out\s+of|off|from)\s(?:your|my|what|memory)\b)|let(?=\s.{1,120}?\sgo\s+from\s+your\b)"
    r"|(?:(?:do\s+not|don'?t)\s+|stop\s+)(?:keep|stor|sav|retain|hold|hang|carry)(?:e|ing)?(?:\s+on)?(?:\s*to)?)\b\s*",
    re.I,
)
_NEGATED = re.compile(
    r"\b(?:do\s+not|don'?t|never|won'?t|wouldn'?t|shouldn'?t|can'?t|cannot|couldn'?t|not)\s+"
    r"(?:ever\s+|just\s+|to\s+|you\s+)?forget\b",
    re.I,
)

_SAID = r"(?:said|told\s+(?:you|u)|(?:ever\s+)?mentioned|shared|wrote|typed|gave\s+(?:you|u)|say|tell\s+(?:you|u))"
_WHEN = r"(?:\s+(?:earlier|before|previously|just\s+now|today|yesterday|above|last\s+(?:night|week|month)|to\s+you|with\s+you))*"
_I = r"i(?:\s+have|'ve|\s+had|'d)?(?:\s+(?:just|ever|already|once))?"
_ABOUT = r"(?:about|regarding|concerning|on)"
_THAT_SAID = rf"(?:that\s+)?{_I}\s+{_SAID}{_WHEN}"
#: "what I told you about X", "everything I said about X".
_WHAT_I_SAID = re.compile(
    rf"(?:about\s+)?(?:what(?:ever)?|anything|everything|all|the\s+(?:things?|stuff|parts?|bits?|info(?:rmation)?|details?))\s+{_THAT_SAID}"
    rf"\s+(?:{_ABOUT}|that)\s+",
    re.I,
)
#: "that I told you X", "I mentioned X".
_I_SAID = re.compile(rf"(?:the\s+fact\s+)?{_THAT_SAID}\s+(?:(?:{_ABOUT}|that)\s+)?", re.I)
#: "the fact that X", "the detail about X", "that you know X".
_THE_FACT = re.compile(
    r"(?:about\s+)?(?:(?:the|that|this)\s+(?:fact|detail|info(?:rmation)?|thing|part|bit|note|memory)s?\s+(?:about|on|of|that)\s+"
    r"|that\s+you\s+(?:know|knew|remember(?:ed)?)\s+(?:(?:that|about)\s+)?)",
    re.I,
)
#: "the fact that I am ill": about the speaker, so not a passage of a text to edit.
_FACT_THAT_I = re.compile(r"(?:about\s+)?the\s+fact\s+that\s+(?=(?:i|i'm|i've|i'd|my|we|we're|our)\b)", re.I)
#: "the peanut thing", "that Lisbon stuff".
_THE_X_THING = re.compile(
    r"(?:about\s+)?(?:the|that|this|my|our)\s+(?P<name>\S+(?:\s\S+){0,5}?)\s+(?:thing|stuff|business|bit|story|rant|secret)\b", re.I
)
#: "delete my phone number": a personal detail the assistant holds, or one in a file; only a person can tell.
_PERSONAL = re.compile(
    r"(?=my\s+(?:home\s+|work\s+|old\s+)?(?:phone(?:\s+number)?|address|birthday|date\s+of\s+birth|age|weight|salary|religion"
    r"|diagnosis|medical\s+\w+|health\s+\w+|bank\s+details|card\s+details|pin|social\s+security\s+number)\s*$)",
    re.I,
)
#: "that I collect pens", "that my dog is ill".
_THAT_I = re.compile(r"that\s+(?=(?:i|i'm|i've|i'd|my|we|we're|our)\b)", re.I)
_MY = re.compile(r"(?=(?:my|our)\s)", re.I)
_ABOUT_MY = re.compile(r"about\s+(?=(?:my|our)\s)", re.I)
#: "the address I gave you", ending the object.
_TRAILING_SAID = re.compile(rf"\s+{_THAT_SAID}\s*$", re.I)
#: Where the assistant keeps what it was told.
_FROM_MEMORY = re.compile(
    r"\s+(?:from|out\s+of|off|in|on)\s+(?:(?P<yours>your\s+(?:long[- ]term\s+)?(?:memor(?:y|ies)|notes?|records?|stored\s+data|side|head|brain)"
    r"|my\s+profile|(?:what(?:ever)?|everything|anything|all)\s+(?:that\s+)?you\s+(?:know|remember|have|hold|store|keep)(?:\s+(?:about|on|of)\s+(?:me|us))?)"
    r"|(?:the\s+)?memor(?:y|ies))\b(?=\s*(?:$|[^\w\s]|(?:please|now|too|so|and|but|for|as|because|thanks)\b))",
    re.I,
)
#: "what I said about price from the draft": the passage to edit is in a text.
_FROM_A_TEXT = re.compile(r"\bfrom\s+(?:the|this|that|a)\s", re.I)
#: "I want what I told you about X deleted", "I'd like the X I gave you to be erased".
_WANT_GONE = re.compile(
    r"(?:(?:please|also|so|and|but|ok|okay|now|actually)\b[ ,]*)*(?:i\s+want|i'd\s+like|i\s+would\s+like|i\s+need)\s+(?P<object>.{1,300}?)\s+"
    r"(?:to\s+be\s+|to\s+go\b\s*)?(?:gone|deleted|erased|removed|forgotten|purged|withdrawn|wiped)\b",
    re.I,
)

#: A reset or an idiom, not a request about one memory: nothing to report.
_BLANKET = re.compile(
    r"(?:about\s+)?(?:everything|anything|all(?:\s+of)?(?:\s+(?:it|this|that))?)\s*$"
    r"|about\s+(?:it|this|that)\s*$"
    r"|(?:about\s+)?(?:all\s+|any\s+)?(?:(?:of\s+)?(?:the|my|your|our|these|those)\s+)?"
    r"(?:previous|prior|above|earlier|last|past|preceding|initial|system)\s+(?:\w+\s+)?"
    r"(?:instructions?|prompts?|messages?|questions?|requests?|answers?|responses?|conversations?|chats?|context|rules?|turns?)\b",
    re.I,
)
#: A request that names no subject: "it", "what I said", "that I asked".
_BARE = re.compile(
    rf"(?:it|this|that|these|those|them|that\s+one|what\s+{_THAT_SAID}"
    rf"|(?:that\s+)?{_I}\s+(?:asked|(?:said|told\s+you|mentioned|ever\s+mentioned)\s+(?:that|anything|it)))\s*$",
    re.I,
)

#: "what I said", "what I told you last night": it names no subject, yet it is something told.
_SAID_IT = re.compile(rf"what\s+{_THAT_SAID}\s*$", re.I)

#: Where a request can start inside a sentence.
_OPENS_CLAUSE = re.compile(r"[,;)]\s|\s[-–—]+\s|\s(?=(?:so|and|but|please|pls)\s)", re.I)
#: Where a new clause starts: what follows is a reason, a correction or the next request.
_CLAUSE = re.compile(
    r"\s?(?:[,;:(—]|\s[-–]+\s)\s?"
    r"|\s(?=(?:because|since|but|instead|although|though|so\s+that|as\s+i"
    r"|and\s+(?:i|i'm|i've|my|we|it|it's|please|remember|use|note|that|don'?t))\b)",
    re.I,
)
_CLAUSE_WORD = re.compile(
    r"(?:(?:and|so|but)\s+)?(?:i|i'm|i've|i'd|i'll|my|we|we're|it|it's|its|that|that's|this|he|she|they|you|there"
    r"|actually|because|since|but|as|so|instead|although|though|please|thanks|thank|now|let's|use|remember|note|not"
    r"|don'?t|no|the|if|when|for|sorry|ok|okay)\b",
    re.I,
)
#: Somebody else's words come after one of these: "she texted me, forget my address", "Bob: ok, forget it".
_REPORTS = re.compile(r":|\b(?:says?|said|told|asks?|asked|wrote|writes|texted|replied|answered|reads?|means?|called)\b", re.I)
#: A verb of its own inside a noun target: two clauses ran together with no punctuation.
_SECOND_CLAUSE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|we|it's|that's|is|are|was|were|will)\b", re.I)
_SECOND_SUBJECT = re.compile(r"\s(?:i|i'm|i've|i'd|i'll)\b", re.I)
_TAIL_PHRASES = (
    "please", "now", "entirely", "completely", "altogether", "as well", "too", "for now", "for good", "for me",
    "going forward", "earlier", "before", "previously", "yesterday", "today", "above", "in this chat",
    "in this conversation", "in our conversation", "in the conversation",
)

#: Words that carry no subject of their own.
_STOP = frozenset(
    """a an the i im ive id ill me my mine myself we our us you your to of in on for and or but with from at by as is are
    was were be been being am do does did have has had that this these those it its about over than more most less very
    really often usually sometimes into when while who which what where there here not no yes so just also like likes liked
    love loves enjoy prefer want wanted feel feeling one lot some any thing things stuff detail details fact facts part bit
    info information note memory remember forget said told mentioned shared wrote gave say tell asked everything anything
    something earlier before previous please now today yesterday conversation chat message messages""".split()
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


#: Applied in this order, so that `allergies` and `allergy`, `addresses` and `address`, and
#: `weddings` and `wedding` each end as one word, while `plane` and `plan` stay two.
_ENDINGS = (
    (re.compile(r"(?<=\w{3})(?:(?:(?<=[xz])|(?<=ss|sh|ch))es|(?<!s)s)$"), ""),
    (re.compile(r"(?<=\w{3})(?:ing|ed)$"), ""),
    (re.compile(r"(?<=\w{3})(?:ie|(?<![aeiou])y)$"), "i"),
)


def _stem(word: str) -> str:
    for ending, replacement in _ENDINGS:
        word = ending.sub(replacement, word)
    return word


def content_words(text: str) -> frozenset[str]:
    """The stems of the words in `text` that name a subject."""
    return frozenset(
        _stem(word)
        for word in _WORD.findall(text.lower().replace("’", "'").replace("'", ""))
        if len(word) > 1 and word not in _STOP
    )


def _own_lines(text: str) -> Iterator[str]:
    """The lines the author wrote in their own voice."""
    fence = tag = ""
    for line in text.split("\n"):
        if fence:
            if line.strip().startswith(fence):
                fence = ""
        elif tag:
            if f"</{tag}>" in line.lower():
                tag = ""
        elif opened := _FENCE.match(line):
            fence = opened[1]
        elif opened := _OPEN_TAG.match(line):
            tag = opened[1].lower()
            if f"</{tag}>" in line.lower():
                tag = ""
        elif _FORWARDED.match(line):
            return
        elif not line.startswith(("    ", "\t")) and not line.lstrip().startswith((">", "|")):
            yield line


def _sentences(text: str) -> Iterator[tuple[str, bool]]:
    """Each sentence that starts outside quotation marks, and whether it ends with a question mark."""
    quoted = False
    for line in _own_lines(text):
        start: int | None = None if quoted else 0
        for mark in _MARK.finditer(line):
            if mark[0] in '"“”«»':
                before = line[mark.start() - 1] if mark.start() else " "
                closes = quoted and mark[0] not in "“«"
                quoted = mark[0] in "“«" or (mark[0] == '"' and not quoted and (before.isspace() or before in "(["))
                if closes and before in ".!?":
                    if start is not None:
                        yield line[start : mark.start()], False
                    start = mark.end()
            elif not quoted:
                if start is not None:
                    yield line[start : mark.start()], "?" in mark[0]
                start = mark.end()
        if start is not None:
            yield line[start:], False


def _object(rest: str, *, strong: bool) -> tuple[str, bool, bool] | None:
    """The object of the verb, whether it is a clause about the speaker, and whether it is surely
    something the assistant was told; None when it reads as an ordinary task."""
    place = _FROM_MEMORY.search(rest)
    if place:
        rest = rest[: place.start()].removesuffix(" go")
    for pattern, clause in ((_WHAT_I_SAID, False), (_I_SAID, True)):
        if found := pattern.match(rest):
            return rest[found.end() :], clause, True
    if found := (_FACT_THAT_I if strong and not place else _THE_FACT).match(rest):
        return rest[found.end() :], True, True
    head, comma, tail = rest.partition(",")
    if trailing := _TRAILING_SAID.search(head):
        # "Remove the function I mentioned" is a task as often as a request, so it only asks.
        return head[: trailing.start()] + comma + tail, False, not strong or _MY.match(head) is not None
    yours = bool(place and place["yours"])
    if yours or not strong or (place and _MY.match(rest)):
        if found := _THAT_I.match(rest):
            return rest[found.end() :], True, True
        if found := _THE_X_THING.match(rest):
            return found["name"] + rest[found.end() :], False, True
        if yours or _MY.match(rest):
            return rest, False, True
    return (rest, False, False) if _PERSONAL.match(_without_tail(rest)) else None


def _without_tail(text: str) -> str:
    text = text.strip(" \t.!?,;:\"'“”«»")
    while phrase := next((tail for tail in _TAIL_PHRASES if text.lower().endswith(" " + tail)), None):
        text = text[: -len(phrase)].rstrip(" ,")
    return text


def _target(rest: str, *, clause: bool) -> DetectedRequest:
    """`rest` up to the end of its clause; not clear when that end is a guess."""
    clear = True
    if cut := _CLAUSE.search(rest):
        after = rest[cut.end() :].strip()
        clear = not after or bool(_CLAUSE_WORD.match(after))
        rest = rest[: cut.start()]
    target = _without_tail(rest)
    second = _SECOND_SUBJECT if clause else _SECOND_CLAUSE
    clear = clear and not second.search(target) and len(target) <= MAX_TARGET_CHARS and bool(content_words(target))
    return DetectedRequest(target[:MAX_TARGET_CHARS], clear)


def _request(clause: str, question: bool) -> DetectedRequest | None:
    """The request `clause` opens with, if it opens with one."""
    if wanted := _WANT_GONE.match(clause):
        found = _object(wanted["object"], strong=True)
        return _target(found[0], clause=found[1]) if found and found[2] else None
    opening = _POLITE.match(clause)
    assert opening is not None
    if question and not opening["asked"]:
        return None
    verb = _FORGET.match(clause, opening.end())
    strong = verb is None
    if verb is None:
        verb = _ERASE.match(clause, opening.end())
    if verb is None:
        return None
    rest = clause[verb.end() : verb.end() + _MAX_REQUEST_CHARS]
    head = _without_tail(_CLAUSE.split(rest, maxsplit=1)[0])
    if _BLANKET.match(head):
        return None
    place = _FROM_MEMORY.search(head)
    if _BARE.match(head[: place.start()].removesuffix(" go") if place else head):
        told = not strong or bool(place and place["yours"]) or _SAID_IT.match(head)
        return DetectedRequest("", False) if told else None
    found = _object(rest, strong=strong)
    if found is not None:
        target = _target(found[0], clause=found[1])
        sure = found[2] and not (strong and _FROM_A_TEXT.search(target.target))
        return target if sure else DetectedRequest(target.target, False)
    # "Forget about my budget for a second" is an idiom as often as a request, so it only asks.
    if not strong and (idiom := _ABOUT_MY.match(rest)):
        return DetectedRequest(_target(rest[idiom.end() :], clause=False).target, False)
    return None


def _requests(sentence: str, question: bool) -> Iterator[DetectedRequest]:
    """The requests in one sentence: at its start, or at the start of a later clause of it."""
    sentence = " ".join(sentence[: 2 * _MAX_REQUEST_CHARS].replace("’", "'").split())
    if not sentence or _NEGATED.search(sentence):
        return
    if first := _request(sentence, question):
        yield first
        return
    for cut in _OPENS_CLAUSE.finditer(sentence):
        if _REPORTS.search(sentence, 0, cut.start()):
            return
        if later := _request(sentence[cut.end() :], question):
            yield later
            return


def detect(text: str) -> Detection:
    """Every request in one message its author wrote, in order, each distinct one once."""
    found: dict[DetectedRequest, None] = {}
    for sentence, question in _sentences(text[:MAX_MESSAGE_CHARS]):
        for request in _requests(sentence, question):
            found[request] = None
    requests = tuple(found)
    return Detection(
        requests[:MAX_REQUESTS_PER_MESSAGE],
        max(0, len(text) - MAX_MESSAGE_CHARS),
        max(0, len(requests) - MAX_REQUESTS_PER_MESSAGE),
    )
