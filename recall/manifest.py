"""Compatibility imports for manifests and immutable object readers."""

from recall.manifest_readers import (
    ExtractingLocalObjectReader as ExtractingLocalObjectReader,
    ExtractingS3ObjectReader as ExtractingS3ObjectReader,
    reader_for_manifest as reader_for_manifest,
)
from recall.manifest_types import IndexManifestV1 as IndexManifestV1
from recall.manifest_types import ManifestObjectV1 as ManifestObjectV1
from recall.object_access import (
    ManifestVerificationError as ManifestVerificationError,
    ObjectNotAllowed as ObjectNotAllowed,
    _unc_supported as _unc_supported,
    local_path_for as local_path_for,
)
from recall.object_readers import (
    LocalObjectReader as LocalObjectReader,
    ObjectReader as ObjectReader,
    S3Allowlist as S3Allowlist,
    S3Client as S3Client,
    S3Location as S3Location,
    S3ObjectReader as S3ObjectReader,
    S3Prefix as S3Prefix,
    VerifiedObject as VerifiedObject,
    load_inventory as load_inventory,
    load_manifest as load_manifest,
    require_manifest_objects as require_manifest_objects,
)
