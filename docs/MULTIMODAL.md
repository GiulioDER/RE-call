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
- both legs have certified calibration and the image generation uses the configured multimodal profile;
- the question does not ask when something happened (see "Temporal questions" below), or the
  search sends an image.

Its hits are fused with the text hits by reciprocal rank fusion (k = 60 by default), and they are served only
when `RECALL_FEDERATION_MODE=active`: the served list is the primary leg's hits plus
`RECALL_FEDERATION_RESCUE_SLOTS` (default 1) from the other legs. `recall_evidence` reads only the
caller's tenant. Its bundle can cite the text of image rows there. Original references are available
through `recall_search`. A single tenant stdio server searches only its own tenant.

A served image hit carries `image`: the `object_uri`, `content_digest`, `media_type` and
`byte_size` of its original, beside its text. The reference is given only for a row of a tenant
this search read and while the originals given so far fit the 30 MiB response budget. The instance
must have an object root configured, and a `file://` original must still exist at its
`<sha256>.<ext>` path: the search checks that the file is there without reading it. An `s3://`
original is not checked. The hit still carries its text when any of these checks prevents
delivery of the original.

`recall_search` also accepts `image`, a base64 data URL of a JPEG, PNG or WebP, to search with.
The search validates the image locally and fits it to the provider's limits. The multimodal legs
embed it together with the query text. Other tenants and the keyword legs use the text alone.
An image request is refused when it has no eligible image leg, the image leg fails, or the result
window excludes it.

With RECALL_VISION_RERANK enabled, MCP search can reorder the image tenant's trusted hits
among the first 20 results. It sends query text and eligible candidate images to OpenRouter when
at least two originals are available under the local object root and authorized for the current
principal. The input search image goes to the multimodal embedder. A request with an access context
must allow egress, and with a source policy configured a request that passes no context, or not the
policy, sends no images to OpenRouter and keeps its order. Enable the feature only for users who opt in to that transfer. Scores, verdicts,
citations and result membership are set before vision ordering. A failed or invalid response keeps
the incoming order. RECALL_VISION_RERANK_ORDERS=3 requests three seeded orders and merges their
rankings when all three calls succeed. The variables are in [ENVIRONMENT.md](ENVIRONMENT.md).

Automatic federation needs a certified image generation. The local `recall image add` command
writes to legacy PostgreSQL and cannot populate it; `recall generation build` does.

### Temporal questions

An image holds what was in front of the camera, not when it was taken or how long apart two moments
were, so a question that asks when something happened is outside the image tenant's scope.
`recall.temporal_scope` decides this from the question's text with one fixed English rule
(questions that start "when did", "when was", "what date", "how long", "how many days", "which ...
first", and a few others), before anything is embedded:

- Automatic federation in `recall_search` omits the image tenant for such a question. A route
  configured to include the image tenant keeps that leg. Under `fail_closed`, the out of scope
  leg can cause the federated request to fail.
- A search of the image tenant itself returns no hits, `abstained: true` and
  `decision_state: out_of_scope`, with `calibration_status: not_consulted`. It is not an empty
  memory and not a trust refusal: the tenant was not searched, and no score or threshold was read.
  The standard CLI listing displays `OUT OF SCOPE`, and `recall search` exits with status 6.
- A search that sends an image is never set aside, whatever its words ask. That path is untested:
  the image tenant's calibration was measured on text questions with temporal ones set aside, so
  it says nothing about how the gate scores a temporal question asked with an image.

The rule is fixed. It misses some phrasings, such as "When is ... planning" or "Which year did
...", and those go to the image tenant as before. A changed rule needs a new measurement and a new
calibration of the image generation.

## Building the image generation

A JPEG, PNG or WebP object in the manifest of the `re-call-multimodal` tenant is built as an image
memory, beside any text objects in the same manifest. `recall manifest inventory` records each
image with its media type, but only under an explicit glob: its default scan (`**/*`) keeps
document types and skips images, so pass `--glob '**/*.png'` (one inventory per image type, the
arrays joined before `recall manifest create`) or a glob that matches every file you mean to
build, such as `--glob '**/*.*'` over a folder that holds only the corpus. The build fetches the verified original, admits it as `image add`
does, keeps it once under its digest in the object root and writes one row whose text is
`[image <type>]`, embedded from the image alone; a manifest carries no caption or OCR. A source
forgotten before the build is skipped before its source is read. Image rules that require
redaction refuse the build before the image is read, retained, or embedded.

For this example, the generation database must have a 1,024-dimensional `recall_chunks_v1`
table. Text and image generations in that table share its vector width. Set
`RECALL_LOCAL_ALLOWLIST` to include the local corpus root, and set
`RECALL_MULTIMODAL_OBJECT_ROOT` to the controlled `file://` directory for retained images.
Use the `file_sha256=` and `size=` values from `recall manifest create` for the production pins.
See the [generation guide](GENERATIONS.md) for manifest verification.

```bash
RECALL_MULTIMODAL_ENABLED=1 RECALL_EMBED_PROFILE=voyage-multimodal-3.5-v2 \
  recall --tenant re-call-multimodal --embedder voyage-multimodal generation build manifest.json \
  --manifest-sha256 "$manifest_sha256" --manifest-size "$manifest_size"
```

The build refuses an image object, before anything is kept or sent, outside the
`re-call-multimodal` tenant, without `RECALL_MULTIMODAL_ENABLED=1` and an object root, or with an
embedder that cannot embed images. Validate the generation, calibrate it with labelled queries,
and publish its certified calibration before promoting it for federated search. A generation
built under any profile other than the tenant's is not joined. The image tenant's generations are
not reused from build to build, so every build embeds every image again.
Build progress reports the `embedding` stage before sending each image to the provider.

Python callers may supply a resolved `multimodal_config` to `build_generation` or
`GenerationManager.build`. By default the builder reads the process settings when it first
needs them and uses those settings for the rest of the build.

## The delivery record

Set `RECALL_LOG_FORMAT=json` and keep INFO logging enabled to read the `delivery` object on
stderr. The default text format prints the `Search delivery` message. The search surfaces
build delivery records only when the logger enables INFO. MCP `recall_search`
records `mcp_search`, `recall_evidence` records `mcp_evidence`, and the CLI's `recall search`
listing records `cli_search`.

Each record gives the observed candidate pool, the returned items and the reasons that items or
originals stayed back. Compare `candidate_count` with the length of `candidate_ids` to detect
truncation. Absence from the list can also mean a stage outside the recorder removed the item.

| Field | Holds |
|---|---|
| `surface` | `mcp_search`, `mcp_evidence` or `cli_search` |
| `query_sha256` | SHA256 of the UTF-8 encoded query |
| `tenant` | the primary tenant |
| `candidate_count`, `candidate_ids` | total observed candidates and the first 200, with tenant, id digest and confidence when available |
| `delivered` | tenant, id digest, rank, score, mode and original content digests for each returned item, including related items |
| `dropped` | tenant, id digest and reason for each omitted item or withheld original, up to 200 rows |
| `abstained`, `trust_verdict` | the surface's abstention decision and trust state |

The mode is `image` for the original's reference with its text, `caption` for an image
memory's text alone, or `text` for another row. MCP search can report a withheld original
as `media_budget`, `media_denied`, `media_invalid`, `media_missing` or `media_unchecked`.
`media_denied` covers a tenant or media access refusal, or a failed local path containment
check. `media_missing` means a `file://` original's path could not be resolved or confirmed to
point to a regular file. The existence checks of one response share a one second deadline and
at most four run at once in the process; `media_unchecked` is an original whose check did not
finish within it. A stalled probe holds its worker slot until the check returns. The server
can still return the search response and exit. MCP evidence and the CLI listing serve captions directly.

`rank_cut` marks a retriever's cut below k. `federation_cut` marks a candidate left out by
the federated result limit or merge. Active federation records candidates from accepted
legs. Shadow federation records the primary path. Other reasons include `abstained`,
`verdict:<verdict>`, an evidence bundle stage (`answer_slot_gap`, `answer_slots`,
`beam_selection`, `document_mode`, `max_items` or `token_budget`), a packing stage
(`packing` or `query_aware_selection`), and the fallbacks `not_selected` and `not_delivered`.

To correlate a log entry with a chunk, use its tenant and the SHA256 of the UTF-8 encoded
chunk ID. The payload omits raw chunk IDs, query text, passages, captions, OCR text and image
bytes. Source policy filtering, the pre-trust depth cut and nonfinite scores fall outside
the observed stages. `recall search --sqlite-snapshot` writes no delivery record.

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
