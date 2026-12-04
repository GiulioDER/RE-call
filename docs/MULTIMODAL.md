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

`recall image add` (or `recall.images.remember_images`) writes image memories into the tenant:

```text
recall --tenant re-call-multimodal --embedder voyage-multimodal image add photo.jpg --caption "the whiteboard after the review"
```

Every image is checked before anything is written. A type other than JPEG, PNG or WebP, bytes that
do not decode as the declared type, or an image over the 30 MiB admission budget refuses the whole
call. Each original is then written once, as `<sha256>.<ext>`, below the object root; a digest
already there is the same bytes and is not rewritten. RE-call writes originals only to a `file://`
root: with an `s3://` root, upload the object yourself and record it with `build_media_ref`.

Each image becomes one row whose metadata is its `MediaObjectRef` with `record_type` `image`, and
whose text is the text, caption and OCR supplied with it (`[image <type>]` when none was). Its
vector is the multimodal embedding of the image and that text together; an image with no text is
embedded alone. RE-call builds no captions and runs no OCR of its own. Adding the same source
again replaces its row, as `recall index` replaces a file's. Ingest needs PostgreSQL: a lite store
refuses it.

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

## Activation

The feature is off unless all of the following are explicit:

```text
RECALL_MULTIMODAL_ENABLED=1
RECALL_MULTIMODAL_OBJECT_ROOT=s3://approved-bucket/multimodal/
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

The object root must be an `s3://` or `file://` URI with an absolute path prefix; an enabled
tenant with any other root refuses to start.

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
