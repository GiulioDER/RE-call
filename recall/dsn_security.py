"""DSN safety: refuse or warn about connection strings that would leak credentials.

Moved out of `recall.store` (architecture step S7d). `recall.store` re-exports every name, so
existing imports and patches of `recall.store.<name>` keep working.
"""

from __future__ import annotations

import os
import re
from ipaddress import ip_address
from urllib.parse import unquote, urlsplit

from recall._env import truthy
from recall.observability import get_logger
from recall.security_policy import splice_spans

_log = get_logger("store")  # the store's own logger name, which tests filter on

#: The built-in dev credentials shipped in the default DSN — safe only against a local database.
_DEFAULT_CREDS = ("recall", "recall")

#: "" covers a hostless/unix-socket DSN. Bracketed IPv6 is absent on purpose: libpq strips
#: the brackets. All of 127.0.0.0/8 is handled numerically by `_is_local_host`.
#: `0.0.0.0` is here as a CONNECT target, not a bind address: as a destination it resolves to
#: the local host, so a DSN naming it carries the built-in credentials no further than
#: `localhost` would. S104 is about binding a LISTENER to every interface, which this is not;
#: the listener default lives in `recall_mcp/server.py` and is `127.0.0.1`.
_LOCAL_HOSTS = ("", "localhost", "::1", "0.0.0.0")  # noqa: S104

#: Hosts that get a WARNING but not a refusal. `host.docker.internal` used to sit in
#: `_LOCAL_HOSTS`, which was wrong in one direction: from inside a container it reaches the
#: container HOST, which can be a shared, network-reachable machine. It stays out of the
#: refusal so the compose quickstart keeps working, and the warning says what it reaches.
_WARN_ONLY_HOSTS = ("host.docker.internal",)


#: Opt-out for `require_secure_dsn`. Named so it cannot be set by accident, and so its presence
#: in a deploy is a visible, greppable decision rather than an oversight.
INSECURE_DSN_OPT_OUT = "RECALL_ALLOW_INSECURE_DSN"


def _is_local_host(host: str) -> bool:
    """True when `host` cannot reach a shared database (loopback, unix socket, or unset)."""
    if host in _LOCAL_HOSTS or host.startswith(("/", "%2f")):  # %2f: percent-encoded socket dir
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


#: Any URI scheme, not only libpq's two, found anywhere: a mistyped scheme, or one after any
#: leading character, is a DSN libpq reads as keyword form and echoes as one whole token.
_URI_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def _uri_passwords(dsn: str) -> list[str]:
    """The passwords a URI DSN carries, read by libpq's rules rather than `urlsplit`'s.

    libpq ends the userinfo at the FIRST `@` (there is none when a `/` comes first), takes the
    password after its first `:`, splits the query on `&` alone and gives `#` no meaning;
    `urlsplit` takes the last `@`, cuts at `#` and refuses some hosts libpq accepts. libpq also
    percent-decodes a query key, so `pass%77ord` is the password. Each value is
    kept raw, as libpq echoes a value it cannot decode, and decoded, as libpq uses it: measured,
    `postgresql://u:p%40ss@h/db` was scrubbed as `p%40ss` while the error text carried `p@ss`.
    """
    scheme = _URI_SCHEME.search(dsn)
    if scheme is None:
        return []
    rest = dsn[scheme.end():]
    raw: list[str] = []
    end = next((index for index, char in enumerate(rest) if char in "@/"), len(rest))
    if rest[end:end + 1] == "@":
        _user, colon, password = rest[:end].partition(":")
        if colon:
            raw.append(password)
        rest = rest[end + 1:]
    _location, question, query = rest.partition("?")
    for parameter in query.split("&") if question else ():
        key, equals, value = parameter.partition("=")
        if equals and unquote(key) in ("password", "sslpassword"):
            raw.append(value)
    found: list[str] = []
    for value in raw:
        found.extend(dict.fromkeys(spelling for spelling in (value, unquote(value)) if spelling))
    return found


def _dsn_passwords(dsn: str) -> tuple[str, ...]:
    """Every password this DSN could carry, in either libpq form. Never raises.

    The URI form (`postgresql://u:pw@host/db`) and the keyword form (`host=x password=pw`) are both
    accepted by libpq, so both are scrubbed. A DSN that parses as neither yields nothing to scrub,
    which is the honest answer: this is a redaction helper, not a validator, and a malformed DSN is
    exactly when the caller most needs it to keep working.
    """
    found = _uri_passwords(dsn)

    # The keyword form. libpq allows single-quoted values with backslash escapes, so a password
    # containing a space or a quote is reachable and must still be matched in full.
    for match in re.finditer(r"password\s*=\s*(?:'((?:[^'\\]|\\.)*)'|(\S+))", dsn):
        quoted, bare = match.group(1), match.group(2)
        value = quoted.replace("\\'", "'").replace("\\\\", "\\") if quoted is not None else bare
        if value:
            found.append(value)
    return tuple(found)


#: The shortest password `scrub_dsn_secrets` removes; its docstring says why there is a floor.
_MIN_SCRUBBED_PASSWORD_LENGTH = 4


def scrub_dsn_secrets(text: str, *dsns: str) -> str:
    """Remove any of these DSNs' passwords from `text`.

    `redacted_dsn` is not enough on its own, because the password can be inside the EXCEPTION rather
    than inside a DSN we format. Two measurements, years apart in spirit and days apart in fact:

    * a password containing `%` produced
      `psycopg.ProgrammingError: invalid percent-encoded token: "S3cr%tPw"`, so wrapping the error
      with a redacted DSN beside it still printed the secret verbatim;
    * a MALFORMED dsn produced
      `ProgrammingError: missing "=" after "not-a-dsn://user:PASSWORD@x" in connection info string`,
      echoing the entire connection string. That one reached a label in the desktop settings page,
      which is on screen, in screenshots, and in whatever a user pastes into an issue — and a
      mistyped DSN is exactly when a person is looking at that label.

    Anything derived from a connection attempt goes through here. Lives beside `redacted_dsn`
    rather than in one caller, because it was written twice before this: once in
    `recall/wizard/headless.py` and once, nearly, in the preflight.

    ⚠️ **A password shorter than `_MIN_SCRUBBED_PASSWORD_LENGTH` (4) characters is NOT
    removed.** A blind `str.replace` of a one-character password rewrote every occurrence of that
    letter: measured, a password of `a`
    turned "cannot connect to database at host a" into
    "c***nnot connect to d***t***b***se ***t host ***". An unreadable error is its own kind of
    failure, and the callers put this on screen. So the guarantee below has a floor, and it is
    stated HERE rather than in a comment inside the loop, because a caller who needs an
    unconditional guarantee must be able to see that this is not one.

    ⛔ **Both DSN forms, because libpq accepts both and the installer's field is free text.**
    This handled only the URI form: `urlsplit("host=db password=s3cret dbname=recall").password` is
    `None`, so a keyword/value DSN — which psycopg accepts, and which is what somebody pasting from
    a hosting provider's console often has — passed through with the password intact, while the
    caller's docstring promised it had been removed. The parse is hand-rolled rather than delegated
    to `psycopg.conninfo`, because this function must not fail on a MALFORMED dsn: malformed is the
    case that produced the second measurement above.
    """
    passwords = {
        password
        for dsn in dsns
        for password in _dsn_passwords(dsn)
        if len(password) >= _MIN_SCRUBBED_PASSWORD_LENGTH
    }
    # Match each literal against the original text so overlaps are masked together.
    spans = (
        match.span(1)
        for password in passwords
        for match in re.finditer(f"(?=({re.escape(password)}))", text)
    )
    return splice_spans(text, spans, "***")


def redacted_dsn(dsn: str) -> str:
    """`dsn` with any password removed — safe to print to a log or a systemd journal.

    A connection failure is exactly when an operator wants the DSN in the logs, and exactly when
    printing it verbatim would write the password to disk.
    """
    try:
        parts = urlsplit(dsn)
        if not parts.hostname:
            return "<dsn>"
        userinfo = (
            f"{parts.username}:***@"
            if parts.password
            else (f"{parts.username}@" if parts.username else "")
        )
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{userinfo}{parts.hostname}{port}{parts.path}"
    except ValueError:  # pragma: no cover - malformed URL
        return "<dsn>"


def _connection_parameters(dsn: str) -> dict[str, str]:
    """Parse libpq parameters, refusing a service absent from the resolved ambient defaults."""
    from psycopg.conninfo import conninfo_to_dict
    from psycopg.pq import Conninfo

    explicit = conninfo_to_dict(dsn)
    if explicit.get("service") and explicit["service"] != os.environ.get("PGSERVICE"):
        raise LookupError("cannot establish safety for the selected connection service")
    defaults = {
        option.keyword.decode(): option.val.decode()
        for option in Conninfo.get_defaults() if option.val is not None
    }
    return defaults | {name: str(value) for name, value in explicit.items() if value is not None}


def _database_target(dsn: str) -> tuple[str, int, str]:
    """Resolve a single PostgreSQL database target independently of the connection's role."""
    parameters = _connection_parameters(dsn)
    if parameters.get("service") or any(
        option in parameters and not parameters[option]
        for option in ("host", "hostaddr", "port", "dbname")
    ):
        raise ValueError
    host = parameters.get("host", "")
    address = parameters.get("hostaddr", "")
    port = parameters.get("port", "5432")
    database = parameters.get("dbname") or parameters.get("user")
    if not database or any("," in field for field in (host, address, port)):
        raise ValueError
    destination = address or host
    if destination and not destination.startswith(("/", "@")):
        try:
            destination = str(ip_address(destination))
        except ValueError:
            destination = destination.lower()
    return destination, int(port), database


def warn_if_insecure_dsn(dsn: str) -> str | None:
    """Warn when published-credential safety cannot be established for the destination.

    A shared, well-known password is fine against localhost but a footgun the moment the DSN
    points at a real remote database. This warns loudly and returns the message; it never blocks
    execution (returns None when there is nothing to warn about).
    """
    from itertools import zip_longest

    from psycopg import ProgrammingError
    from psycopg.conninfo import conninfo_to_dict

    try:
        explicit = conninfo_to_dict(dsn)
        if "user" in explicit and "password" in explicit and (
            explicit["user"], explicit["password"]
        ) != _DEFAULT_CREDS:
            return None
    except (ProgrammingError, ValueError):
        return None  # malformed connection strings are refused by the connection itself
    try:
        parts = _connection_parameters(dsn)
    except LookupError:
        msg = (
            "recall: WARNING: cannot establish credential safety for the selected connection "
            "service. Supply explicit non-default credentials or accept the risk deliberately."
        )
        _log.warning(msg)
        return msg
    # Use libpq's interpretation: keyword syntax and URI query parameters can override userinfo.
    if (parts.get("user", ""), parts.get("password", "")) != _DEFAULT_CREDS:
        return None
    # hostaddr is the actual destination when supplied; every fallback host must be safe too.
    hosts = str(parts.get("host") or "").split(",")
    addresses = str(parts.get("hostaddr") or "").split(",")
    for name, address in zip_longest(hosts, addresses, fillvalue=""):
        host = (address or name).lower()
        if _is_local_host(host):
            continue
        if host in _WARN_ONLY_HOSTS:
            # The documented container quickstart warns without blocking.
            _log.warning(
                "recall: WARNING — default 'recall:recall' credentials against %r, which reaches "
                "the container HOST, not this container. Fine for a local quickstart; set a strong "
                "password if that machine is shared.",
                host,
            )
            continue
        msg = (
            f"recall: WARNING — using the default 'recall:recall' credentials against non-local host "
            f"{host!r}. Set a strong password in this connection string before using a remote database."
        )
        _log.warning(msg)
        return msg
    return None


def _env_opt_out(name: str) -> bool:
    """True only when `name` is set to an explicit affirmative; a typo keeps the guard."""
    return truthy(os.environ.get(name))


def require_secure_dsn(dsn: str) -> None:
    """Raise unless `dsn` is safe to use unattended; the fail-closed form of the warning above.

    `warn_if_insecure_dsn` detects the built-in `recall:recall` credentials against a remote host
    and then RETURNS, so the process carries on talking to a shared database with a password
    published in this repository's README. A warning on stderr is not a control: under systemd it
    lands in a journal nobody reads, and the server comes up looking healthy.

    A server should therefore call this instead. The escape hatch is an explicit environment
    variable, because the legitimate case (a private network where the operator has genuinely
    accepted the risk) must be expressible — just not by default and not silently.
    """
    # Parsed, not merely truthy. A bare `os.environ.get(...)` reads ANY non-empty string as
    # "opt out", so `RECALL_ALLOW_INSECURE_DSN=0` — which an operator writes meaning "keep the
    # guard on" — silently switched the guard OFF, the exact inverse of the intent. Anything
    # unrecognised keeps the guard: this is a security control, so an ambiguous value must not
    # be read as permission.
    if _env_opt_out(INSECURE_DSN_OPT_OUT):
        return
    warning = warn_if_insecure_dsn(dsn)
    if warning is None:
        return
    raise PermissionError(
        f"refusing to start against {redacted_dsn(dsn)}: {warning} The built-in credentials "
        f"are published in this project's README. Set a real password, "
        f"or set {INSECURE_DSN_OPT_OUT}=1 to accept the risk deliberately."
    )
