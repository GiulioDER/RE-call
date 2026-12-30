"""Where a hosted client's credential lives, and how it reaches both consumers of it.

Hosted mode has two processes that need an `Authorization` header and cannot share one in memory:
the MCP client, which runs this module through a `headersHelper` subprocess, and the hooks, which
call it in-process. One credential store with two readers is the whole design.

**Nothing here imports `recall`.** Same measured rule as the rest of this package:
`recall/__init__.py` costs about a second and `SessionStart` runs before the user's first turn of
every session. In particular this does NOT import `recall.desktop.profiles`, whose own keyring
helper is the obvious thing to reuse and which drags in `recall.desktop.models` and therefore the
whole package.

**No hostname, client id or scope is written here.** They come from the hook config, so the public
package ships a generic device-code client and a hosting layer supplies only values.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config_paths import claude_config_home

#: Seconds of remaining life below which a cached access token is refreshed rather than used. A
#: token that expires mid-request costs a 401 and a retry; a minute of slack costs nothing.
REFRESH_MARGIN_S = 60
#: Lifetime assumed when the provider states none (or an unusable one): short, so a provider whose
#: tokens live minutes is not sent an expired bearer for the better part of an hour.
UNKNOWN_LIFETIME_S = 300.0
#: No stated lifetime is trusted past a day.
MAX_LIFETIME_S = 86400.0

#: Filename PREFIX for the cached access token, completed by a digest of the account. Beside the
#: hook config rather than inside it: the config is read by every session start, and a token has a
#: different lifetime and a different sensitivity from the settings around it.
TOKEN_CACHE_NAME = "recall-hook-token"  # noqa: S105 - a filename, not a secret

#: Fallback store for the refresh token when no OS keychain is reachable. Plaintext, 0600, and
#: `login` says so out loud when it uses this — a silent downgrade from a keychain to a file is not
#: a decision to make on somebody's behalf.
FALLBACK_NAME = "recall-credentials.json"

KEYRING_SERVICE = "recall"


class AuthError(RuntimeError):
    """No usable credential, and the caller must decide what that means.

    Raised rather than returned because the two callers want opposite things: `auth-headers` must
    still exit 0 and print an empty object, while a sync wants to record the failure and surface it
    at the next `SessionStart`.
    """


@dataclass(frozen=True)
class Credential:
    access_token: str
    expires_at: float

    def fresh(self, *, now: float | None = None) -> bool:
        return self.expires_at - (time.time() if now is None else now) > REFRESH_MARGIN_S


def _config_home() -> Path:
    """Use the hook's canonical config directory, including its override and expansion rules."""
    return claude_config_home()


def token_cache_path(config: dict[str, Any]) -> Path:
    """Where this credential context's short-lived access token is cached.

    ⛔ **Per account, and that is a correctness requirement rather than tidiness.** The refresh
    token has always been keyed by account, so that two accounts on one machine do not overwrite
    each other. This cache was not, and the two disagreeing is a silent cross-account leak:

    A hook runs in a project configured for account A and caches A's access token. Within that
    token's lifetime a hook runs in a project configured for account B. `access_token` returns the
    cached credential before it ever looks at which account asked, so B's session uploads B's
    memos under A's bearer, and the server resolves the tenant from the token. B's memories land
    in A's corpus. Nothing errors, and both sides look successful.

    The account is hashed rather than written in, so the filename does not put somebody's email
    address in a directory listing.

    Service identity is part of the key too: account isolation alone cannot prevent
    another issuer, client, scope set or endpoint from receiving this credential.
    """
    digest = hashlib.sha256(_credential_key(config).encode("utf-8")).hexdigest()[:16]
    return _config_home() / f"{TOKEN_CACHE_NAME}-{digest}.json"

def fallback_path() -> Path:
    return _config_home() / FALLBACK_NAME


def auth_config(config: dict[str, Any]) -> dict[str, str]:
    """The OAuth endpoints, from the hook config. Raises `AuthError` if it is not hosted-shaped."""
    block = config.get("auth")
    if not isinstance(block, dict):
        raise AuthError("this config names no auth block, so it is not a hosted config")
    missing = [k for k in ("token_url", "client_id") if not block.get(k)]
    if missing:
        raise AuthError(f"auth block is missing {', '.join(missing)}")
    return {
        "token_url": str(block["token_url"]),
        "client_id": str(block["client_id"]),
        "scopes": str(block.get("scopes", "")),
    }


def _keyring() -> Any:
    """The keyring module, or None. Absent is normal: it ships in the `desktop` extra."""
    try:
        import keyring  # noqa: PLC0415 - optional and deliberately lazy
    except Exception:  # BROAD-CATCH: fail-open
        return None
    return keyring


def _account(config: dict[str, Any]) -> str:
    """Which credential this is, so two accounts on one machine do not overwrite each other."""
    return str(config.get("account") or config.get("tenant") or "default")


def _credential_key(config: dict[str, Any]) -> str:
    """Bind both stores and the cache to the service that may receive the token.

    Unbound legacy account keys are deliberately not read. Their intended issuer
    cannot be established, so the user must sign in again after this upgrade.
    """
    raw_auth = config.get("auth")
    auth = raw_auth if isinstance(raw_auth, dict) else {}
    context = {
        "account": _account(config),
        "tenant": str(config.get("tenant") or ""),
        "endpoint": str(config.get("endpoint") or ""),
        "token_url": str(auth.get("token_url") or ""),
        "client_id": str(auth.get("client_id") or ""),
        "scopes": sorted(set(str(auth.get("scopes") or "").split())),
    }
    payload = json.dumps(context, sort_keys=True, separators=(",", ":"))
    return "context-v1:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically, and readable only by this user.

    `mkstemp` rather than a fixed temp name, and chmod BEFORE the rename, so the secret is never
    momentarily world-readable at its final path. Both points are the same ones `_save_config`
    makes about the hook config, for a file that matters more.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle)
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            # Windows has no meaningful mode bits here. Not fatal, and not silent either: the
            # caller that chose this path has already been told it is a plaintext fallback.
            pass
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_refresh_token(config: dict[str, Any]) -> str | None:
    """From the OS keychain if there is one, else from the plaintext fallback, else None."""
    account = _credential_key(config)
    ring = _keyring()
    if ring is not None:
        try:
            value = ring.get_password(KEYRING_SERVICE, account)
            if value:
                return str(value)
        except Exception:  # BROAD-CATCH: fail-open
            pass
    try:
        stored = json.loads(fallback_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):  # ValueError: undecodable bytes as well as bad JSON
        return None
    value = stored.get(account) if isinstance(stored, dict) else None
    return str(value) if value else None


def write_refresh_token(config: dict[str, Any], token: str) -> str:
    """Store it. Returns `"keyring"` or `"file"` — WHICH one is the caller's to report.

    Returning the store rather than logging it keeps this function quiet enough to call from a
    hook, while making it impossible for `login` to downgrade to plaintext without knowing.
    """
    account = _credential_key(config)
    ring = _keyring()
    if ring is not None:
        try:
            ring.set_password(KEYRING_SERVICE, account, token)
            return "keyring"
        except Exception:  # BROAD-CATCH: fail-open
            # `read_refresh_token` prefers the keychain, so an older token left there would
            # shadow the one about to go to the file, and after a rotation that one is dead.
            try:
                ring.delete_password(KEYRING_SERVICE, account)
            except Exception:  # BROAD-CATCH: fail-open
                pass
    path = fallback_path()
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            stored = {}
    except (OSError, ValueError):  # ValueError: undecodable bytes as well as bad JSON
        stored = {}
    stored[account] = token
    _write_private_json(path, stored)
    return "file"


def cached_access_token(config: dict[str, Any], *, now: float | None = None) -> Credential | None:
    """The cached token for THIS config's account if it has real life left, else None.

    Without this cache every MCP client start and every hook run pays a token round trip. The
    config is required rather than optional because a default would put every account that omits
    one back into a single shared bucket, which is the bug this signature exists to prevent.
    """
    try:
        raw = json.loads(token_cache_path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # ValueError: undecodable bytes as well as bad JSON
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("context") != _credential_key(config):
        # Check the complete context even after selecting its hashed filename. Legacy
        # account-only payloads have no established audience and are never reused.
        return None
    token = raw.get("access_token")
    expires = raw.get("expires_at")
    if not token or not isinstance(expires, (int, float)):
        return None
    cred = Credential(access_token=str(token), expires_at=float(expires))
    return cred if cred.fresh(now=now) else None


def store_access_token(config: dict[str, Any], cred: Credential) -> None:
    """Cache it with its full credential context, verified independently of the filename."""
    _write_private_json(
        token_cache_path(config),
        {
            "account": _account(config),
            "context": _credential_key(config),
            "access_token": cred.access_token,
            "expires_at": cred.expires_at,
        },
    )


def refresh(config: dict[str, Any], refresh_token: str, *, now: float | None = None) -> Credential:
    """Exchange a refresh token for an access token. One round trip, no retries.

    A retry loop here would turn an expired or revoked credential into a slow failure on the
    critical path of a session, and the remedy for both is the same: sign in again.
    """
    import urllib.error  # noqa: PLC0415 - stdlib, kept off the SessionStart import path
    import urllib.parse
    import urllib.request

    cfg = auth_config(config)
    body = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": cfg["client_id"],
            **({"scope": cfg["scopes"]} if cfg["scopes"] else {}),
        }
    ).encode("ascii")
    request = urllib.request.Request(  # noqa: S310 - scheme is checked below
        cfg["token_url"], data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}
    )
    if not cfg["token_url"].startswith("https://"):
        raise AuthError("token_url must be https; a bearer token must not cross a plaintext hop")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 - scheme is checked above
            payload = json.loads(response.read(1_000_000))
    except urllib.error.HTTPError as exc:
        raise AuthError(f"the identity provider refused the refresh ({exc.code})") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise AuthError(f"could not reach the identity provider: {exc}") from exc
    token = payload.get("access_token")
    if not token:
        raise AuthError("the identity provider returned no access_token")
    # `expires_in` is only RECOMMENDED (RFC 6749 section 5.1), and JSON lets a provider send
    # Infinity or 1e999, which would cache the token forever. A missing, non-numeric, non-finite
    # or non-positive value is treated as a short lifetime, and none is trusted past a day.
    try:
        lifetime = float(payload.get("expires_in"))
    except (TypeError, ValueError):
        lifetime = 0.0
    if not math.isfinite(lifetime) or lifetime <= 0:
        lifetime = UNKNOWN_LIFETIME_S
    lifetime = min(lifetime, MAX_LIFETIME_S)
    cred = Credential(
        access_token=str(token), expires_at=(time.time() if now is None else now) + lifetime
    )
    rotated = payload.get("refresh_token")
    if rotated:
        # Providers that rotate refresh tokens invalidate the old one on use. Losing the new one
        # here would sign the user out on the next refresh, with nothing to explain why.
        write_refresh_token(config, str(rotated))
    return cred


def access_token(config: dict[str, Any], *, now: float | None = None) -> Credential:
    """A usable access token: cached if fresh, refreshed if not, `AuthError` if neither."""
    block = config.get("auth")
    if isinstance(block, dict) and block.get("token_url") and not str(block["token_url"]).startswith("https://"):
        raise AuthError("token_url must be https; a bearer token must not cross a plaintext hop")
    cached = cached_access_token(config, now=now)
    if cached is not None:
        return cached
    from .general_knowledge import _claim_lock  # noqa: PLC0415 - only a refresh pays for it

    # One refresh per credential at a time. A provider that rotates refresh tokens refuses the
    # second redeemer of the same token, and with reuse detection revokes the whole family, so
    # two hooks refreshing together would sign the user out. The waiter re-reads the cache the
    # winner just wrote. The wait outlasts the 15 s token request, so it fails only on a hang.
    cache = token_cache_path(config)
    try:
        with _claim_lock(cache.parent, cache.stem, timeout=20.0):
            cached = cached_access_token(config, now=now)
            if cached is not None:
                return cached
            stored = read_refresh_token(config)
            if not stored:
                raise AuthError("no stored credential; run `recall-hooks login`")
            cred = refresh(config, stored, now=now)
            store_access_token(config, cred)
            return cred
    except TimeoutError as exc:
        raise AuthError("another process is still refreshing this credential") from exc


def headers(config: dict[str, Any], *, now: float | None = None) -> dict[str, str]:
    """The Authorization header, or raise `AuthError`."""
    return {"Authorization": f"Bearer {access_token(config, now=now).access_token}"}


def print_auth_headers(
    config: dict[str, Any], out: Any = None, err: Any = None
) -> int:
    """The `headersHelper` contract: JSON on stdout, and **exit 0 whatever happens**.

    ⛔ A non-zero exit from a headers helper makes the MCP client treat the server as broken, so an
    expired token would read as "recall is broken" rather than as "recall needs a login". Printing
    an empty object lets the client fail the request with a 401 instead, which is the accurate
    thing and the one the user can act on. The diagnosis goes to stderr, where the client shows it
    without interpreting it as the header.
    """
    out = out or sys.stdout
    err = err or sys.stderr
    try:
        print(json.dumps(headers(config)), file=out)
    except AuthError as exc:
        print("{}", file=out)
        print(f"recall: no credential ({exc})", file=err)
    except Exception as exc:  # noqa: BLE001 - the exit code is the contract, not the taxonomy  # BROAD-CATCH: error-translation
        print("{}", file=out)
        print(f"recall: credential lookup failed ({type(exc).__name__}: {exc})", file=err)
    return 0


# --------------------------------------------------------------------------- the human commands
#
# ⚠️ These are the OPPOSITE of the hook events in how they fail. A hook must degrade to silence and
# exit 0, because a hook that reports an error takes a session down. A command a person typed must
# do the reverse: say what went wrong and exit non-zero, because its whole purpose is to tell them
# whether they are signed in. Reusing the hooks' habit here is what produced the defect this code
# fixes, a `login` that did not exist and returned 0.


def login(
    config: dict[str, Any],
    argv: list[str] | None = None,
    *,
    stdin: Any = None,
    out: Any = None,
    err: Any = None,
    now: float | None = None,
) -> int:
    """Store a refresh token and prove it works.

    Exit codes are the point of this command, so they are specific: 0 stored AND verified against
    the token endpoint, 3 stored but NOT verified, 2 nothing was stored.

    ⛔ 3 is not a warning dressed as success. "Signed in" that cannot fetch a token is the same
    false success as the missing command this replaces: the user follows the instruction, sees it
    succeed, and their sync keeps failing. Being offline is the benign case and it still gets a 3,
    because from here the two are indistinguishable and only one of them is safe to assume.
    """
    out = out or sys.stdout
    err = err or sys.stderr
    args = list(argv or [])

    token = ""
    if "--token" in args:
        index = args.index("--token")
        if index + 1 >= len(args):
            print("recall: --token needs a value", file=err)
            return 2
        token = args[index + 1].strip()
    else:
        source = stdin if stdin is not None else sys.stdin
        try:
            token = source.read().strip()
        except (OSError, ValueError):
            token = ""
    if not token:
        print(
            "recall: no token given. Paste the token from your dashboard:\n"
            "    recall-hooks login < token.txt\n"
            "`--token` exists for scripts and puts the credential in your shell history.",
            file=err,
        )
        return 2

    try:
        auth_config(config)
    except AuthError as exc:
        # Storing it would be worse than refusing: nothing could ever exchange it, and the user
        # would be told they are signed in.
        print(f"recall: {exc}", file=err)
        return 2

    where = write_refresh_token(config, token)
    if where == "file":
        # 🔑 Said out loud, always. A silent downgrade from an OS keychain to a plaintext file is
        # not a decision to make on somebody's behalf.
        print(
            f"recall: no OS keychain available, so the token is in {fallback_path()} "
            # Windows has no mode bits to set: the file has only its folder's permissions.
            + ("(plaintext, permissions 0600). " if os.name != "nt"
               else "(plaintext, protected only by your profile folder's permissions). ")
            + "Install the `desktop` extra for keychain storage.",
            file=err,
        )
    else:
        print("recall: token stored in the OS keychain.", file=out)

    try:
        cred = refresh(config, token, now=now)
    except AuthError as exc:
        print(f"recall: stored, but it could not be verified: {exc}", file=err)
        return 3
    except Exception as exc:  # noqa: BLE001 - offline and rejected look the same from here  # BROAD-CATCH: error-translation
        print(
            f"recall: stored, but it could not be verified ({type(exc).__name__}: {exc}). "
            "If this machine is offline, the next session will try again.",
            file=err,
        )
        return 3
    store_access_token(config, cred)
    print(f"recall: signed in as {_account(config)}.", file=out)
    return 0


def logout(config: dict[str, Any], *, out: Any = None) -> int:
    """Attempt to clear stored credentials and the access-token cache.

    The fallback file is checked whatever the keychain says, because `write_refresh_token` falls
    back to it. Installing `keyring` later could otherwise leave a stale plaintext token behind.
    """
    out = out or sys.stdout
    removed_keychain = False
    removed_fallback_entries = False
    failures: set[str] = set()
    # The bare account key is what every version before the context-v1 key stored under. It is
    # never READ any more, which is exactly why logout must still remove it: nothing else will.
    accounts = [_credential_key(config), _account(config)]
    ring = _keyring()
    if ring is not None:
        no_backend_error = getattr(getattr(ring, "errors", None), "NoKeyringError", ())
        for account in accounts:
            try:
                ring.delete_password(KEYRING_SERVICE, account)
                deleted = True
            except no_backend_error:
                continue
            except Exception:  # BROAD-CATCH: error-translation
                # Backends can raise for a missing entry as well as a failed deletion.
                deleted = False
            try:
                absent = ring.get_password(KEYRING_SERVICE, account) is None
            except Exception:  # BROAD-CATCH: fail-closed
                absent = False
            if not absent:
                failures.add("keychain")
            elif deleted:
                removed_keychain = True
    path = fallback_path()
    try:
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            stored = {}
        if not isinstance(stored, dict):
            raise ValueError("fallback credential file must be a JSON object")
        present = [a for a in accounts if a in stored]
        if present:
            for account in present:
                del stored[account]
            _write_private_json(path, stored)
            removed_fallback_entries = True
    except (OSError, ValueError):  # ValueError: undecodable bytes as well as bad JSON
        failures.add("fallback credential file")
    cache_failed = False
    try:
        token_cache_path(config).unlink(missing_ok=True)
    except OSError:
        cache_failed = True
    for store in sorted(failures):
        print(f"recall: could not clear the {store}", file=sys.stderr)
    if cache_failed:
        print("recall: could not clear the credential cache", file=sys.stderr)
    if failures or cache_failed:
        if removed_keychain:
            print("recall: confirmed at least one keychain entry is absent.", file=out)
        if removed_fallback_entries:
            print("recall: removed matching entries from the fallback credential file.", file=out)
        if not cache_failed:
            print("recall: the credential cache is clear.", file=out)
        return 1
    removed = []
    if removed_keychain:
        removed.append("keychain")
    if removed_fallback_entries:
        removed.append(str(path))
    print(
        f"recall: removed the credential from {', '.join(removed)}."
        if removed
        else "recall: no stored credential to remove.",
        file=out,
    )
    return 0
