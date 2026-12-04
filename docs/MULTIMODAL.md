# Isolated multimodal retrieval

The multimodal specialist is a separate physical retrieval tenant, not a second vector attached to
the text tenants. Its fixed identity is:

| Boundary | Value |
|---|---|
| Tenant | `re-call-multimodal` |
| Embedding profile | `voyage-multimodal-3.5-v2` |
| Provider model | `voyage-multimodal-3.5` |
| Declared dimension | 1,024 |
| Default state | Disabled |

The existing control plane remains the authority for the physical table, generation, profile, and
calibration binding. A multimodal generation must be built, validated, calibrated, and promoted
under this tenant exactly as any other generation. Equal dimensions never make the text tenants
interchangeable, and no raw cosine score or vector is compared across tenants.

## Stored contract

`recall.multimodal.build_media_ref` validates an image admission and returns a
`MediaObjectRef`. It requires `object_root` or `RECALL_MULTIMODAL_OBJECT_ROOT` and refuses object
URIs outside that root, including normalized path traversal. The vector store receives only bounded metadata: SHA256 content digest, media
type, byte size, controlled `s3://` or `file://` object reference, source linkage, authoritative
timestamp, access policy, OCR, caption, entities, location, and region or page references. Binary media,
base64 data URLs, and unbounded payloads are not stored in vector metadata or vector rows.

`MultimodalSidecar` associates that reference with bounded text. The sidecar can carry OCR and
operator supplied captions, but it does not replace the original object. The original object is
returned only as a controlled reference after owning tenant authorization (and, for private
media, a non empty authenticated principal) and within the response byte budget. Missing authorization, an unknown object scheme, an overlarge upload, or an
overlarge response refuses the operation. `project_media_evidence` also re-checks the
reference's `object_uri` under its `object_root` argument, or under
`RECALL_MULTIMODAL_OBJECT_ROOT` when that is set, and refuses one outside it; with neither, it
does not check, so a reference built directly is held to a root only when one is configured.

Provider image bytes are transient request material. `MultimodalQuery` builds the provider input
without adding the input bytes to persisted metadata. Original media must be retained in the
deployment owned object store according to its retention and erasure policy, with the digest kept
as the linkage key.

## Remembering images

`recall image add` writes to the multimodal PostgreSQL tenant on the legacy development route.
Configure `RECALL_ENV=development`, `RECALL_INDEX_MODE=legacy`, and the local activation settings
below. After applying the default table's migrations, use the migration DSN to provision a
dedicated 1,024 dimension table and apply the generated grants as the database owner.
Use the role from your serving DSN if it differs from `recall_server`.

```text
recall --table multimodal_chunks schema --dim 1024 apply
recall --table multimodal_chunks schema grants --role recall_server
recall --table multimodal_chunks --tenant re-call-multimodal --embedder voyage-multimodal image add photo.jpg --caption "the whiteboard after the review"
```

The command uses the tenant's fixed embedding profile. It refuses to open files when a source
policy is configured because the image path cannot apply that policy. The Python entry point for
writing image memories is `recall.images.remember_images`.

Every image must decode as JPEG, PNG or WebP within its 30 MiB admission budget. A batch can
contain up to 120 MiB across distinct sources. RE-call validates the batch before publishing
originals as `<sha256>.<ext>` under the `file://` root. An existing digest is reused only when
it names a regular file with identical bytes. To reference an original held in S3, upload it
separately and call `build_media_ref` to construct the reference metadata.

Each image becomes one row whose metadata is its `MediaObjectRef` with `record_type` `image`, and
whose text is the text, caption and OCR supplied with it (`[image <type>]` when none was). Its
vector is the multimodal embedding of the image and that text together; an image with no text is
embedded alone. RE-call builds no captions and runs no OCR of its own. Adding the same source
in a later batch replaces its row. Directory re-indexing leaves remembered images in place when
their input paths are removed. A lite store refuses image ingest.

## Searching image memories

On an authenticated multi tenant server, `recall_search` reaches the image tenant when that tenant
holds an image row within the authorized source scope, whatever words the question uses. The tenant joins as a second leg only when
all of these hold, and otherwise the search runs as it would without images:

- the feature is enabled and the request's `modality` is not `text`;
- federation is enabled and there is room for a second leg;
- the tenant is on the server's allowlist, and the caller holds `recall:federate` and, when its
  token binds tenants, is bound to it;
- both legs have certified calibration and the image generation uses the configured multimodal profile.

Its hits are fused with the text hits by reciprocal rank fusion (k = 60 by default), and they are served only
when `RECALL_FEDERATION_MODE=active`: the served list is the primary leg's hits plus
`RECALL_FEDERATION_RESCUE_SLOTS` (default 1) from the other legs. `recall_evidence` reads only the
caller's tenant. Its bundle can cite the text of image rows there. Original references are available
through `recall_search`. A single tenant stdio server searches only its own tenant.

A served image hit carries `image`: the `object_uri`, `content_digest`, `media_type` and
`byte_size` of its original, beside its text. The reference is given only for a row of a tenant
this search read and while the originals given so far fit the 30 MiB response budget. The instance
must have an object root configured. The hit still carries its text when any of these checks
prevents delivery of the original.

`recall_search` also accepts `image`, a base64 data URL of a JPEG, PNG or WebP, to search with.
The search validates the image locally and fits it to the provider's limits. The multimodal legs
embed it together with the query text. Other tenants and the keyword legs use the text alone.
An image request is refused when it has no eligible image leg, the image leg fails, or the result
window excludes it.

Automatic federation needs a separately provisioned, certified image generation. The local
`recall image add` command writes to legacy PostgreSQL and cannot populate that generation.

## The delivery record

Every search answer logs one structured INFO record, `Search delivery`, from the
`recall.delivery` logger, with the record under the log record's `delivery` attribute. MCP
`recall_search` writes it as `mcp_search`, `recall_evidence` as `mcp_evidence`, and the CLI's
`recall search` listing as `cli_search`. It tells three cases apart: an id absent from
`candidate_ids` was never retrieved; an id in `dropped` was retrieved and left out, with the
reason; an id in `delivered` went out, and its `mode` says how: `image` (the original's
reference and its text), `caption` (an image memory's text alone) or `text` (any other row).

| Field | Holds |
|---|---|
| `surface` | `mcp_search`, `mcp_evidence` or `cli_search` |
| `query_sha256` | the SHA256 of the query, never the query |
| `tenant` | the tenant the result came from |
| `candidate_count`, `candidate_ids` | every verdicted hit, then the ids the retriever ranked below k, each with its confidence (none for a cut id); at most 200 ids listed |
| `delivered` | `id`, `rank`, `score`, `mode` and `media_ids` (the original's content digest) of each item returned, in order |
| `dropped` | `id` and `reason` of each candidate not returned, at most 200 |
| `abstained`, `trust_verdict` | the result's abstention and trust state |

A reason is one of `rank_cut` (ranked below k by the retriever), `abstained`,
`verdict:<verdict>` (demoted by the trust gate), `answer_slot_gap`, `answer_slots`,
`beam_selection`, `document_mode`, `max_items` or `token_budget` (left out of an evidence bundle
by that step), `packing` or `query_aware_selection` (left out by the compact or query aware
evidence builder), or `not_selected` and `not_delivered` for anything else. An image delivered as
its caption is also listed in `dropped`, with the reason its original stayed back:
`media_budget`, `media_denied` or `media_invalid`.

The record holds ids, scores, reasons, content digests and the query's hash, never a passage, a
caption, OCR text or image bytes. Reasons decided before retrieval (a source the security policy
filters out never becomes a candidate) or after it on other paths (the depth cut, a non finite
score, the answerability judge's verdict) are not recorded, and `recall search --sqlite-snapshot`
writes no record.

## Activation

Local image ingest requires a `file://` object root and a Voyage API key. The tenant and profile
settings below show the fixed defaults.
On POSIX, the object root filesystem must support hard links for atomic publication.

```text
RECALL_MULTIMODAL_ENABLED=1
RECALL_MULTIMODAL_OBJECT_ROOT=file:///var/lib/recall/images/
RECALL_MULTIMODAL_TENANT=re-call-multimodal
RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v2
VOYAGE_API_KEY=...
```

`RECALL_MULTIMODAL_ENABLED` accepts 1, true, yes or on, and 0, false, no or off; any other
value is refused rather than read as off.

The embedder needs `voyageai>=0.3` and Pillow 10 or later. The `voyage` extra installs Pillow 10
but allows voyageai from 0.2.2, so install `pip install "recall-rag[voyage]" "voyageai>=0.3"`. An
older voyageai, without the multimodal endpoint, is refused when the embedder is built. Without Pillow an image
over Voyage's pixel or byte limit cannot be fitted, so Voyage refuses the whole request holding
it; the embedder logs `voyage_multimodal_images_unfitted` at construction when Pillow is missing.
An image whose type is not JPEG, PNG or WebP is never opened locally and goes to Voyage as given.

The media reference contract also accepts `s3://` roots for objects created outside local image
ingest. Both schemes require an absolute path prefix.

The fixed tenant and profile cannot be renamed through environment configuration: a
`RECALL_MULTIMODAL_EMBED_PROFILE` other than `voyage-multimodal-3.5-v2`, including the earlier
`-v1`, is refused at startup, and a generation built under `-v1` is rebuilt under `-v2`.
The media and response byte bounds are not configurable: `build_media_ref` and
`project_media_evidence` enforce the budget a caller passes, defaulting to the 30 MiB module
constants. The `RECALL_MULTIMODAL_MAX_MEDIA_BYTES`, `RECALL_MULTIMODAL_MAX_RESPONSE_BYTES` and
`RECALL_MULTIMODAL_MAX_ITEMS` variables of earlier releases are no longer read, because no serving
path applied them. The session MCP file
does not include this specialist unless `RECALL_MCP_INCLUDE_MULTIMODAL=1` is set.

## Evidence boundary

The MM2 result is operational wiring evidence only. It supports the specialist's isolation,
provenance, bounded media handling, and opt in behavior. It does not establish official retrieval
quality, recall, or exact image preservation. Any quality evaluation requires a new preregistration,
its own generation and calibration, and explicit approval.
