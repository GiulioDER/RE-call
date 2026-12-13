from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, local

import pytest

from recall import file_lock
from recall.cli import main
from recall.lineage import IndexManifestV1


def _create_args(tmp_path: Path) -> list[str]:
    inventory = tmp_path / "objects.json"
    inventory.write_text(
        json.dumps(
            [
                {
                    "uri": "s3://approved/corpora/tenant-a/memo.md",
                    "version_id": "object-v1",
                    "media_type": "text/markdown",
                    "size": 0,
                    "sha256": hashlib.sha256(b"").hexdigest(),
                }
            ]
        ),
        encoding="utf-8",
    )
    return [
        "--tenant", "tenant-a", "manifest", "create",
        "--corpus-version", "corpus-a", "--objects", str(inventory), "--output",
    ]


def test_manifest_create_prints_pins_for_its_own_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#manifest-create-pins-own-publication"""
    create = _create_args(tmp_path)
    output = tmp_path / "manifest.json"
    main([*create, str(output)])
    own_bytes = output.read_bytes()
    own = IndexManifestV1.from_json(own_bytes)
    capsys.readouterr()

    replacement = tmp_path / "replacement.json"
    replacement.write_text(IndexManifestV1("tenant-a", "corpus-b", own.objects).to_json(), encoding="utf-8")
    read_bytes = Path.read_bytes

    def read_after_other_writer(path: Path) -> bytes:
        if path == output:
            replacement.replace(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_after_other_writer)
    main([*create, str(output)])
    receipt = capsys.readouterr().out
    assert f" sha256={own.digest} " in receipt
    assert f" file_sha256={hashlib.sha256(own_bytes).hexdigest()} size={len(own_bytes)}" in receipt


def test_manifest_create_keeps_previous_output_if_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#manifest-create-keeps-previous-output"""
    create = _create_args(tmp_path)
    output = tmp_path / "manifest.json"
    previous = IndexManifestV1("tenant-a", "corpus-b", ()).to_json().encode("utf-8")
    output.write_bytes(previous)
    replace = os.replace
    attempted = []

    def fail_publication(src, dst, *args, **kwargs):
        if Path(dst) == output:
            attempted.append(dst)
            raise OSError("manifest publication failed")
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_publication)
    failure = None
    try:
        main([*create, str(output)])
    except (OSError, SystemExit) as exc:
        failure = exc
    assert output.read_bytes() == previous
    assert attempted
    assert failure is not None


@pytest.mark.skipif(os.name == "nt", reason="Unix mode and symlink semantics")
def test_manifest_create_keeps_creation_and_replacement_permissions(tmp_path: Path) -> None:
    """red_proofs.toml#manifest-create-keeps-output-permissions"""
    create = _create_args(tmp_path)
    output = tmp_path / "manifest.json"
    link = tmp_path / "manifest-link.json"
    original_umask = os.umask(0o027)
    try:
        main([*create, str(output)])
        assert stat.S_IMODE(output.stat().st_mode) == 0o640
        output.chmod(0o660)
        link.symlink_to(output.name)
        main([*create, str(link)])
    finally:
        os.umask(original_umask)
    assert link.is_symlink()
    assert stat.S_IMODE(output.stat().st_mode) == 0o660


def test_manifest_create_refuses_a_multiply_linked_output(tmp_path: Path) -> None:
    """red_proofs.toml#manifest-create-refuses-hard-linked-output"""
    create = _create_args(tmp_path)
    output = tmp_path / "manifest.json"
    previous = IndexManifestV1("tenant-a", "corpus-b", ()).to_json().encode("utf-8")
    output.write_bytes(previous)
    alias = tmp_path / "manifest-alias.json"
    os.link(output, alias)

    with pytest.raises(SystemExit, match="multiple hard links"):
        main([*create, str(output)])
    assert output.read_bytes() == alias.read_bytes() == previous


@pytest.mark.skipif(os.name == "nt", reason="Unix mode semantics")
def test_manifest_create_keeps_mode_when_another_writer_publishes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#manifest-create-keeps-first-publisher-mode"""
    create = _create_args(tmp_path)
    output = tmp_path.resolve() / "manifest.json"
    first_at_publication = Event()
    second_attempted_output = Event()
    writer = local()
    observations: list[tuple[str, int]] = []
    open_path = Path.open
    link = os.link
    replace = os.replace
    try_lock = file_lock.try_lock

    def open_stage(path: Path, mode: str = "r", *args, **kwargs):
        handle = open_path(path, mode, *args, **kwargs)
        if mode == "wb" and path.name == "output" and path.parent.parent == output.parent:
            os.fchmod(handle.fileno(), writer.mode)
        return handle

    def observe_lock_contention(handle) -> bool:
        acquired = try_lock(handle)
        if not acquired and getattr(writer, "corpus", None) == "corpus-b":
            second_attempted_output.set()
        return acquired

    def observe_publication(publish, source, destination, *args, **kwargs):
        if Path(destination) != output:
            return publish(source, destination, *args, **kwargs)
        if writer.corpus == "corpus-a":
            first_at_publication.set()
            # B either contends on the output lock or finishes without one.
            assert second_attempted_output.wait(10), "the second writer never reached the output"
        publish(source, destination, *args, **kwargs)
        observations.append((writer.corpus, stat.S_IMODE(output.stat().st_mode)))

    def publish_via_link(source, destination, *args, **kwargs):
        return observe_publication(link, source, destination, *args, **kwargs)

    def publish_via_replace(source, destination, *args, **kwargs):
        return observe_publication(replace, source, destination, *args, **kwargs)

    def create_manifest(corpus: str, mode: int) -> None:
        writer.corpus, writer.mode = corpus, mode
        argv = [*create, str(output)]
        argv[argv.index("--corpus-version") + 1] = corpus
        try:
            main(argv)
        finally:
            if corpus == "corpus-b":
                second_attempted_output.set()

    monkeypatch.setattr(file_lock, "try_lock", observe_lock_contention)
    monkeypatch.setattr(Path, "open", open_stage)
    monkeypatch.setattr(os, "replace", publish_via_replace)
    monkeypatch.setattr(os, "link", publish_via_link)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(create_manifest, "corpus-a", 0o640)
        assert first_at_publication.wait(10), "the first writer never reached publication"
        second = pool.submit(create_manifest, "corpus-b", 0o660)
        first.result(timeout=15)
        second.result(timeout=15)

    assert {corpus for corpus, _mode in observations} == {"corpus-a", "corpus-b"}
    (_, first_mode), (last_corpus, _) = observations
    assert IndexManifestV1.from_json(output.read_bytes()).corpus_version == last_corpus
    assert stat.S_IMODE(output.stat().st_mode) == first_mode


@pytest.mark.skipif(sys.platform != "linux", reason="Linux extended file attributes")
@pytest.mark.parametrize("attribute", ["user.recall-note", "system.posix_acl_access"],
                         ids=["user-attribute", "access-acl"])
def test_manifest_create_keeps_existing_linux_metadata(
    tmp_path: Path, attribute: str,
) -> None:
    """red_proofs.toml#manifest-create-keeps-linux-output-metadata"""
    create = _create_args(tmp_path)
    output = tmp_path / "manifest.json"
    output.write_bytes(IndexManifestV1("tenant-a", "first-corpus", ()).to_json().encode("utf-8"))
    output.chmod(0o600)
    if attribute == "system.posix_acl_access":
        # Linux's ACL xattr ABI uses a v2 header and tag/permission/ID entries.
        # The named entry is for the current UID and grants no additional access.
        undefined = 0xFFFFFFFF
        access_entries = (
            (0x01, 0x06, undefined),       # owner read/write
            (0x02, 0, os.getuid()),        # named user
            (0x04, 0, undefined),         # owning group
            (0x10, 0, undefined),         # mask
            (0x20, 0, undefined),         # others
        )
        value = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in access_entries)
    else:
        value = b"manifest fixture note"

    try:
        os.setxattr(output, attribute, value)
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise
        pytest.skip(f"temporary filesystem cannot store {attribute}")
    previous = os.getxattr(output, attribute)

    main([*create, str(output)])

    assert IndexManifestV1.from_json(output.read_bytes()).corpus_version == "corpus-a"
    assert attribute in os.listxattr(output)
    assert os.getxattr(output, attribute) == previous


@pytest.mark.skipif(os.name == "nt", reason="POSIX first-publication path")
def test_manifest_create_publishes_on_a_filesystem_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#manifest-publish-needs-no-hard-links"""
    create = _create_args(tmp_path)
    output = tmp_path.resolve() / "manifest.json"
    link = os.link

    def link_without_output_support(source, destination, *args, **kwargs):
        if Path(destination) == output:
            raise OSError(errno.EOPNOTSUPP, "hard links are unavailable", str(output))
        return link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", link_without_output_support)
    refusal = None
    try:
        main([*create, str(output)])
    except SystemExit as exc:
        refusal = str(exc)

    assert refusal is None, refusal
    data = output.read_bytes()
    assert IndexManifestV1.from_json(data).corpus_version == "corpus-a"
    assert f" file_sha256={hashlib.sha256(data).hexdigest()} size={len(data)}" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="POSIX first-publication path")
def test_manifest_is_visible_without_a_second_link_to_its_staged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#manifest-publication-no-stage-alias"""
    create = _create_args(tmp_path)
    output = tmp_path.resolve() / "manifest.json"
    observations: list[tuple[str, int]] = []
    link = os.link
    replace = os.replace

    def observe_publication(publish, source, destination, *args, **kwargs):
        publish(source, destination, *args, **kwargs)
        if Path(destination) == output:
            manifest = IndexManifestV1.from_json(output.read_bytes())
            observations.append((manifest.corpus_version, output.stat().st_nlink))

    def publish_via_link(source, destination, *args, **kwargs):
        return observe_publication(link, source, destination, *args, **kwargs)

    def publish_via_replace(source, destination, *args, **kwargs):
        return observe_publication(replace, source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", publish_via_link)
    monkeypatch.setattr(os, "replace", publish_via_replace)
    main([*create, str(output)])

    assert observations == [("corpus-a", 1)]

