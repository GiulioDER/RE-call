"""Render and publish the Docker build recipe for a Recall stack."""

from __future__ import annotations

import json
import re
from pathlib import Path

# These package versions feed the FastEmbed profile and must match across the host and image.
_FASTEMBED_RUNTIME_PACKAGES = ("fastembed", "onnxruntime", "tokenizers")
_RUNTIME_TAG_SEPARATOR = "-runtime-"
_RUNTIME_VERSION = re.compile(r"[0-9][0-9A-Za-z.]*")


def _default_image() -> str:
    """The tag the generated stack builds and runs, scoped to RE-call and the FastEmbed runtime.

    ⚠️ **It used to be the fixed tag `recall-desktop-recall:local`, and that silently ran the wrong
    image.** `image:` alongside `build:` makes Compose REUSE an existing tag rather than build it,
    so on any machine that had ever built the hand-written `docker-compose.desktop.yml` the
    generated stack started that image instead. Measured: a container running an image built two
    days earlier, on Python 3.14 where this Dockerfile pins 3.13, with no `documents` extra and
    with the post-install assertion never executed. Nothing errored.

    A host dependency change must also select a new image. Keep the versions in the tag so an
    added tenant can reconstruct the runtime of the inherited image, even on an upgraded host.
    """
    from importlib.metadata import PackageNotFoundError, version

    from recall import __version__

    base = f"recall-wizard:{__version__}"
    try:
        versions = tuple(version(package) for package in _FASTEMBED_RUNTIME_PACKAGES)
    except PackageNotFoundError:
        return base
    tag = f"{base}{_RUNTIME_TAG_SEPARATOR}{'_'.join(versions)}"
    if len(tag.partition(":")[2]) <= 128 and all(_RUNTIME_VERSION.fullmatch(v) for v in versions):
        return tag
    return base


_DEFAULT_IMAGE = _default_image()
_DEFAULT_RECIPE = _DEFAULT_IMAGE.partition(":")[2]


#: Written beside the compose file, and referenced by every tenant service's `build:` stanza.
DOCKERFILE_NAME = "Dockerfile"

#: The extras the served image needs. `documents` is what makes LibreOffice worth its layer: the
#: desktop UI classifies .docx/.xlsx/.pptx as DOCUMENTS, so an image without it accepts those files
#: and extracts nothing from them, which is a silent failure rather than a missing feature.
_IMAGE_EXTRAS = "mcp,fastembed,documents"

#: The extras available before `documents` was published. Used when the pinned version predates it.
_LEGACY_IMAGE_EXTRAS = "mcp,fastembed"

#: The first release that publishes the `documents` extra. Pinning it on anything older produces a
#: Dockerfile that CANNOT build, because the post-install import assertion below fails on the
#: packages the extra would have brought.
#:
#: ⛔ This exists because making the Dockerfile follow the INHERITED image tag (so a stack keeps
#: serving the recall it was built with) turned a silent wrong-image bug into an unbuildable one:
#: adding a project to a 0.9.1 stack wrote `recall-rag[...,documents]==0.9.1`, and `documents`
#: first shipped in 0.9.6.
_DOCUMENTS_EXTRA_SINCE = (0, 9, 6)


def _publishes_documents(version: str) -> bool:
    """Whether `version` is a release that published the `documents` extra.

    Unparseable versions are treated as CURRENT (True). A pre-release or a local build carries the
    current extras by definition; guessing "legacy" for anything unfamiliar would silently drop
    document extraction from images that should have it, which is the quieter of the two failures
    and therefore the wrong default.
    """
    # ⛔ **Leading digits only.** The first version of this joined EVERY digit in the component,
    # so `"5rc1"` became 51 and `_publishes_documents("0.9.5rc1")` returned True — pinning the
    # `documents` extra on a release that predates it, which is precisely the unbuildable image this
    # function exists to prevent. Measured before the fix: 0.9.5rc1, 0.9.2b3 and 0.9.1rc1 all True.
    #
    # A suffix also means PRE-release, which sorts BELOW the release it precedes: 0.9.6rc1 comes
    # before 0.9.6 and must not claim an extra that 0.9.6 introduced.
    # ⛔ **Normalised first, because two shapes reached the wrong answer.** Measured: `v0.9.5`
    # and `0.9.post1` both returned True and pinned the `documents` extra on a release that
    # predates it, which builds an image whose own import assertion cannot pass; and `0.9.6+local`
    # returned False and silently dropped document extraction, contradicting this function's own
    # docstring. A leading `v` is an ordinary Docker tag spelling, and PEP 440 says local metadata
    # sorts ABOVE its base release while `.post` is a POST-release, not a pre-release.
    normalised = version.strip().lstrip("vV").split("+", 1)[0]
    match = re.match(r"(\d+(?:\.\d+)*)(.*)", normalised)
    if match is None:
        return True  # A branch build carries the current extras.
    parts = [int(piece) for piece in match.group(1).split(".")]
    while len(parts) > len(_DOCUMENTS_EXTRA_SINCE) and parts[-1] == 0:
        parts.pop()
    suffix = match.group(2).lstrip(".-_").lower()
    prerelease = suffix.startswith(("a", "b", "c", "rc", "dev", "pre"))
    exact = tuple(parts) == _DOCUMENTS_EXTRA_SINCE
    return tuple(parts) > _DOCUMENTS_EXTRA_SINCE or (exact and not prerelease)


def source_install_note() -> str | None:
    """A warning when the running recall is not a wheel, so the image may install another release.

    The generated Dockerfile installs `recall-rag==<running version>` from PyPI. A source or editable
    install reports the last version number while running newer code, which may already have
    migrated the database past what that release can read, so the services would refuse it at
    runtime. Warned and continued rather than refused (owner decision 2026-11-06), since a
    developer's `data_root` install is the common source install. `None` for a wheel install, and
    when the install record cannot be read: an unknown is not evidence of a skew.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    from recall import __version__

    try:
        direct_url = distribution("recall-rag").read_text("direct_url.json")
    except PackageNotFoundError:
        reason = "it is not installed as a package"
    else:
        try:
            dir_info = json.loads(direct_url).get("dir_info") if direct_url else None
        except (ValueError, AttributeError):
            return None
        if not isinstance(dir_info, dict):
            return None
        reason = (
            "it is an editable install" if dir_info.get("editable") else "it was installed from a folder"
        )
    return (
        f"warning: this recall runs from source ({reason}), but the stack's image installs "
        f"recall-rag=={__version__} from PyPI, which may be an older release than this code and the "
        "schema it applies; continuing"
    )


def dockerfile_text(version: str | None = None) -> str:
    """The Dockerfile the generated stack builds from.

    Installs from PyPI at a PINNED version rather than copying a source tree, because the wizard
    runs from an installed wheel and has no checkout to copy. Pinning to the running version is the
    point: the container that serves a corpus and the process that built it are then the same
    recall, and an upgrade of one without the other becomes a visible rebuild rather than a silent
    version skew across the embedder and the schema.

    ⚠️ It therefore requires the version to EXIST on PyPI. Running the wizard from a checkout whose
    version has not been published yet produces a stack whose build fails, saying so plainly; that
    is better than silently serving a different version than the one the user is running.
    """
    recipe = _DEFAULT_RECIPE if version is None else version
    version, separator, runtime = recipe.partition(_RUNTIME_TAG_SEPARATOR)
    pins = ""
    if separator:
        versions = runtime.split("_")
        if len(versions) != len(_FASTEMBED_RUNTIME_PACKAGES) or not all(
            _RUNTIME_VERSION.fullmatch(value) for value in versions
        ):
            raise RuntimeError("invalid FastEmbed runtime versions in the wizard image tag")
        pins = "".join(
            f' "{package}=={value}"'
            for package, value in zip(_FASTEMBED_RUNTIME_PACKAGES, versions, strict=True)
        )
    # The extras follow the PINNED version, not the running one. See `_DOCUMENTS_EXTRA_SINCE`.
    extras = _IMAGE_EXTRAS if _publishes_documents(version) else _LEGACY_IMAGE_EXTRAS
    # LibreOffice is a large layer and a slow build. It is here for parity with
    # `docker/desktop/Dockerfile`: the UI offers .docx/.xlsx/.pptx, and without it those files are
    # accepted and yield nothing, which reads as recall being bad at documents rather than as a
    # missing dependency.
    return (
        f"{GENERATED_DOCKERFILE_HEADER}\n"
        "FROM python:3.13-slim\n"
        "\n"
        "WORKDIR /opt/recall\n"
        "RUN apt-get update \\\n"
        "    && apt-get install -y --no-install-recommends \\\n"
        "        libreoffice-calc \\\n"
        "        libreoffice-impress \\\n"
        "        libreoffice-writer \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n"
        f'RUN pip install --no-cache-dir "recall-rag[{extras}]=={version}"{pins}\n'
        "\n"
        "# ⚠️ **pip only WARNS about an extra a release does not provide.** So a pin whose version\n"
        "# predates an extra installs cleanly, the image builds, the container runs, and the\n"
        "# missing support is discovered when a user drops a .docx in and gets nothing out of it.\n"
        "# Measured on recall-rag 0.9.5, whose published extras are bench, dev, entail, eval,\n"
        "# extract, fastembed, finetune, langchain, llamaindex, mcp, pool, rerank, s3, sparse and\n"
        "# voyage: `documents` is NOT among them. These imports turn that into a build failure,\n"
        "# where it is cheap and legible, instead of an extraction that silently returns nothing.\n"
        + _import_assertion(extras)
    )


def _import_assertion(extras: str) -> str:
    """The post-install `RUN` that turns a silently-missing extra into a build failure.

    ⛔ **Joined from a list so the line continuations are STRUCTURAL, not hand-placed.** The
    previous version wrote each fragment as its own string literal with a trailing `\\\\`, and
    moving the last fragment into a conditional expression silently made the fragment ABOVE it
    the end of the RUN instruction. Docker then parsed the next line as a top-level instruction
    and failed with `unknown instruction: &&` — so every Dockerfile generated for 0.9.6 or later
    was invalid, which is strictly worse than the unbuildable-pin bug that refactor was fixing.

    The substring tests could not see it: they assert that a fragment is PRESENT, and a
    continuation is a property of the line before it. `test_every_generated_dockerfile_is_syntactically_valid`
    asserts the invariant instead. (This named a test that was never written under that name, which
    is the quietest kind of stale reference: it points a future reader at nothing, on the one
    invariant a substring test cannot express.)
    """
    checks = [
        'python -c "import recall_mcp.server"',
        'python -c "import fastembed"',
    ]
    trailer = ""
    if extras == _IMAGE_EXTRAS:
        checks.append('python -c "import pdfplumber, docx, openpyxl, pptx, bs4"')
    else:
        trailer = (
            "# `documents` is not published for this pinned version, so the extraction\n"
            "# packages are deliberately not asserted; this image reads text formats only.\n"
        )
    body = " \\\n && ".join(checks)
    return f"RUN {body}\n{trailer}"


#: The first line of every Dockerfile this module writes; the mark that says a file is ours.
GENERATED_DOCKERFILE_HEADER = (
    "# Generated by the recall wizard. Rebuilt whenever the compose file is written."
)


def is_generated_dockerfile(path: Path) -> bool:
    """Whether `path` starts with this module's header, so the wizard may replace or remove it."""
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return handle.readline().rstrip("\r\n") == GENERATED_DOCKERFILE_HEADER
    except OSError:
        return False


def write_dockerfile(
    directory: Path, version: str | None = None, *, name: str = DOCKERFILE_NAME
) -> Path:
    """Write the Dockerfile the compose file's build stanza points at.

    Always beside the compose file, because a compose document referencing a Dockerfile that is not
    there is broken by construction. `write_compose` calls this for exactly that reason.
    """
    target = directory / name
    if target.exists() and not is_generated_dockerfile(target):
        # The chosen data folder may already be somebody's project; replacing their Dockerfile
        # (and having uninstall delete the replacement later) would destroy work nobody asked for.
        raise RuntimeError(
            f"{target} already exists and was not written by the recall wizard; choose an empty "
            "data folder, or move that file away first"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(dockerfile_text(version), encoding="utf-8", newline="\n")
    temporary.replace(target)
    return target


def _image_version(image: str) -> str | None:
    """The recipe key a `recall-wizard:<version>` tag names, including optional runtime pins.

    Deliberately narrow. It recognises only tags this module itself writes, because the value is
    used to PIN what a Dockerfile installs, and guessing a version out of somebody's own
    `myco/recall:latest` would install whatever that string happened to look like.
    """
    prefix, separator, version = image.partition(":")
    if prefix != "recall-wizard" or not separator or not version:
        return None
    return version


def _versioned_dockerfile_name(image: str) -> str:
    """A stable recipe name that cannot collide across installed image tags."""
    import hashlib

    digest = hashlib.sha256(image.encode("utf-8")).hexdigest()[:12]
    return f"{DOCKERFILE_NAME}.recall-{digest}"
