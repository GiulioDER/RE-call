"""`recall image add`: remember image files in the isolated multimodal tenant."""

from __future__ import annotations

import argparse
from pathlib import Path

from recall.backends import open_legacy_store, write_session
from recall.cli_commands._shared import _make_embedder
from recall.lite.writer_lock import queued_notice
from recall.multimodal import (
    MULTIMODAL_TENANT,
    MultimodalError,
    MultimodalTenantConfig,
    VoyageMultimodalEmbedder,
)
from recall.runtime_route import resolve_runtime_route


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser(
        "image",
        help="remember images (needs RECALL_MULTIMODAL_ENABLED=1)",
        description=(
            "Store image files in the re-call-multimodal tenant: each original is written once "
            "under RECALL_MULTIMODAL_OBJECT_ROOT, and one row holds its reference and its text."
        ),
    )
    commands = parser.add_subparsers(dest="image_cmd", required=True)
    add = commands.add_parser("add", help="remember one or more .png, .jpg or .webp files")
    add.add_argument("paths", nargs="+", type=Path)
    add.add_argument("--text", default="", help="text that travels with every image given")
    add.add_argument("--caption", default="", help="a caption for every image given")
    add.add_argument("--ocr", default="", help="text read from the images, supplied by you")
    add.set_defaults(func=_cmd_image_add)


def _cmd_image_add(args: argparse.Namespace) -> None:
    from recall.images import ImageMemory, media_type_for, remember_images

    try:
        config = MultimodalTenantConfig.from_env()
    except (MultimodalError, ValueError) as exc:
        raise SystemExit(f"recall image add: {exc}") from exc
    if not config.enabled:
        raise SystemExit("recall image add: set RECALL_MULTIMODAL_ENABLED=1 to remember images")
    if args.tenant != MULTIMODAL_TENANT:
        raise SystemExit(f"recall image add: images are remembered under --tenant {MULTIMODAL_TENANT}")
    route = getattr(args, "_runtime_route", None) or resolve_runtime_route()
    if route.uses_generation:
        raise SystemExit(
            f"{route.describe()}: local image ingest is unavailable on the generation route"
        )
    assert config.object_root is not None  # an enabled config refuses to start without one
    embedder = _make_embedder(args.embedder)
    if not isinstance(embedder, VoyageMultimodalEmbedder):
        raise SystemExit("recall image add: images are embedded with --embedder voyage-multimodal")
    try:
        memories = [
            ImageMemory(
                payload=path.read_bytes(),
                media_type=media_type_for(path),
                source=str(path.resolve()),
                text=args.text,
                caption=args.caption,
                ocr_text=args.ocr,
            )
            for path in args.paths
        ]
    except (OSError, MultimodalError) as exc:
        raise SystemExit(f"recall image add: {exc}") from exc
    with open_legacy_store(
        args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
    ) as store:
        store.check_schema()
        with write_session(store, "image", on_queued=queued_notice("recall image add")):
            try:
                written = remember_images(
                    store, embedder, memories, object_root=config.object_root
                )
            except (MultimodalError, OSError) as exc:
                raise SystemExit(f"recall image add: {exc}") from exc
    print(f"remembered {written} image(s) in {MULTIMODAL_TENANT}")
