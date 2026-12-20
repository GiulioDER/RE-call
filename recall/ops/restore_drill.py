"""Scheduled command wrapper for the application restore drill."""

from recall.application.restore_drill import (
    ChecksumPolicy as ChecksumPolicy,
    _checksum_policy as _checksum_policy,
    _checksum_provider as _checksum_provider,
    _expected_checksums as _expected_checksums,
    _validation_dsn as _validation_dsn,
    run as run,
)


if __name__ == "__main__":
    run()
