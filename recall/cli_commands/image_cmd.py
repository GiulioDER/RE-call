"""`recall image add`: remember image files in the isolated multimodal tenant."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from recall.backends import open_legacy_store
from recall.cli_commands._input import read_input_bytes
from recall.cli_commands._shared import _make_embedder
from recall.index_lock import ConcurrentIndex
from recall.multimodal import (
    DEFAULT_MAX_MEDIA_BYTES,
    MULTIMODAL_EMBEDDING_MODEL,
    MULTIMODAL_TENANT,
    MediaBudgetExceeded,
    MediaValidationError,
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
    add = commands.add_parser("add", help="remember one or more .png, .jpg, .jpeg or .webp files")
    add.add_argument("paths", nargs="+", type=Path)
    add.add_argument("--text", default="", help="text that travels with every image given")
    add.add_argument("--caption", default="", help="a caption for every image given")
    add.add_argument("--ocr", default="", help="text read from the images, supplied by you")
    add.set_defaults(func=_cmd_image_add, _opens_db=True)


def _cmd_image_add(args: argparse.Namespace) -> None:
    from recall.cli_commands.policy import _refuse_under_source_policy
    from recall.images import MAX_IMAGE_BATCH_BYTES, ImageMemory, media_type_for, remember_images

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
            f"{route.describe()}: on the generation route images are built from the manifest; "
            "list them with `recall manifest inventory --glob '**/*.png'` (the default scan "
            "skips images) and run `recall generation build`"
        )
    assert config.object_root is not None  # an enabled config refuses to start without one
    _refuse_under_source_policy("recall image add", "image ingest cannot enforce source authorization")
    if args.embedder not in {"voyage-multimodal", f"voyage-multimodal:{MULTIMODAL_EMBEDDING_MODEL}"}:
        raise SystemExit("recall image add: images are embedded with --embedder voyage-multimodal")

    memories: list[ImageMemory] = []
    remaining = MAX_IMAGE_BATCH_BYTES
    try:
        for path in args.paths:
            media_type = media_type_for(path)
            try:
                source = str(path.resolve())
            except RuntimeError as exc:
                raise MediaValidationError(f"{path.name} cannot be resolved") from exc
            limit = min(DEFAULT_MAX_MEDIA_BYTES, remaining)
            payload = read_input_bytes(source, limit)
            if len(payload) > limit:
                budget = "batch" if remaining < DEFAULT_MAX_MEDIA_BYTES else "image"
                raise MediaBudgetExceeded(f"{path.name}: exceeds the remaining {budget} byte budget")
            remaining -= len(payload)
            memories.append(ImageMemory(
                payload=payload,
                media_type=media_type,
                source=source,
                text=args.text,
                caption=args.caption,
                ocr_text=args.ocr,
            ))
    except (OSError, MultimodalError) as exc:
        raise SystemExit(f"recall image add: {exc}") from exc
    embedder = _make_embedder(
        "voyage-multimodal", env={**os.environ, "RECALL_EMBED_PROFILE": config.embedding_profile}
    )
    if not isinstance(embedder, VoyageMultimodalEmbedder):
        raise SystemExit("recall image add: the fixed profile did not build a multimodal embedder")
    with open_legacy_store(
        args.dsn, dim=embedder.dim, table=args.table, tenant=args.tenant
    ) as store:
        store.check_schema()
        try:
            written = remember_images(store, embedder, memories, object_root=config.object_root)
        except (ConcurrentIndex, MultimodalError, OSError) as exc:
            raise SystemExit(f"recall image add: {exc}") from exc
    print(f"remembered {written} image(s) in {MULTIMODAL_TENANT}")
