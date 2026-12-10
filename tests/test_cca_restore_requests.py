from datetime import UTC, datetime, timedelta, timezone

import pytest

from recall.ops.backup import DRILL_TAG, BackupManager, BackupReceipt


@pytest.mark.parametrize(
    "restore_time",
    [None, datetime(2026, 10, 1, tzinfo=UTC)],
    ids=["latest", "point-in-time"],
)
def test_pitr_request_uses_only_supported_fields(restore_time):
    """Cites red_proofs.toml#aurora-pitr-unsupported-request-field."""
    botocore_session = pytest.importorskip("botocore.session")
    from botocore.validate import ParamValidator

    shape = botocore_session.get_session().get_service_model("rds").operation_model(
        "RestoreDBClusterToPointInTime"
    ).input_shape

    class Rds:
        def restore_db_cluster_to_point_in_time(self, **params):
            errors = ParamValidator().validate(params, shape)
            assert not errors.has_errors(), errors.generate_report()
            assert params["KmsKeyId"] == "alias/test"
            if restore_time is None:
                assert params["UseLatestRestorableTime"] is True
                assert "RestoreToTime" not in params
            else:
                assert params["RestoreToTime"] == restore_time
                assert "UseLatestRestorableTime" not in params
            return {"DBCluster": {"DBClusterIdentifier": "restore-target"}}

    manager = BackupManager(rds_client=Rds(), s3_client=object())
    receipt = manager.restore_pitr(
        "restore-source", "restore-target", restore_time=restore_time,
        kms_key_id="alias/test", subnet_group_name="restore-subnets",
        confirmation="RESTORE_NEW_CLUSTER",
    )
    assert receipt["cluster_identifier"] == "restore-target"


def test_cleanup_describes_each_drill_resource_before_deletion():
    """Cites red_proofs.toml#aurora-drill-resource-admission."""
    calls = []

    class Rds:
        def describe_db_clusters(self, *, DBClusterIdentifier):
            calls.append(("describe cluster", DBClusterIdentifier))
            return {"DBClusters": [{"DBClusterIdentifier": DBClusterIdentifier, "TagList": [DRILL_TAG]}]}

        def describe_db_instances(self, *, DBInstanceIdentifier):
            calls.append(("describe instance", DBInstanceIdentifier))
            return {"DBInstances": [{"DBInstanceIdentifier": DBInstanceIdentifier, "TagList": [DRILL_TAG]}]}

        def delete_db_cluster(self, *, DBClusterIdentifier, SkipFinalSnapshot):
            calls.append(("delete cluster", DBClusterIdentifier))

        def delete_db_instance(self, *, DBInstanceIdentifier, SkipFinalSnapshot):
            calls.append(("delete instance", DBInstanceIdentifier))

        def get_waiter(self, name):
            class Waiter:
                def wait(self, **params):
                    calls.append((name, next(iter(params.values()))))

            return Waiter()

    manager = BackupManager(rds_client=Rds(), s3_client=object())
    manager.delete_instance("drill-writer", confirmation="DELETE_RESTORE_DRILL_INSTANCE")
    manager.delete_cluster("drill-cluster", confirmation="DELETE_RESTORE_DRILL_CLUSTER")
    assert calls == [
        ("describe instance", "drill-writer"),
        ("delete instance", "drill-writer"),
        ("db_instance_deleted", "drill-writer"),
        ("describe cluster", "drill-cluster"),
        ("delete cluster", "drill-cluster"),
        ("db_cluster_deleted", "drill-cluster"),
    ]


def test_restore_uses_utc_for_naive_timestamps():
    """Cites red_proofs.toml#aurora-pitr-host-timezone."""
    local_offset = timezone(timedelta(hours=2))
    timestamps = []

    class LocalTime(datetime):
        def astimezone(self, tz=None):
            if self.utcoffset() is None:
                return datetime.astimezone(self.replace(tzinfo=local_offset), tz)
            return datetime.astimezone(self, tz)

    class Rds:
        def restore_db_cluster_to_point_in_time(self, **params):
            timestamps.append(params["RestoreToTime"])
            return {"DBCluster": {}}

    manager = BackupManager(rds_client=Rds(), s3_client=object())
    for restore_time in (LocalTime(2026, 10, 1, 10), LocalTime(2026, 10, 1, 12, tzinfo=local_offset)):
        manager.restore_pitr(
            "restore-source", "restore-target", restore_time=restore_time,
            kms_key_id="alias/test", subnet_group_name="restore-subnets",
            confirmation="RESTORE_NEW_CLUSTER",
        )
    assert timestamps == [datetime(2026, 10, 1, 10, tzinfo=UTC)] * 2


def test_receipt_upload_requests_checksum():
    """Cites red_proofs.toml#aurora-receipt-checksum."""
    requests = []

    class S3:
        def put_object(self, **params):
            requests.append(params)

    receipt = BackupReceipt(
        database_identifier="fixture", backup_identifier="snapshot",
        backup_timestamp="2026-10-01T10:00:00+00:00", backup_type="manual_snapshot",
        region="test", schema_version="0008", active_generation=None, row_counts={},
        checksums={}, configuration_fingerprint="fixture", verified=False,
    )
    BackupManager(rds_client=object(), s3_client=S3()).put_receipt("fixture-bucket", "receipt.json", receipt)
    assert requests[0].get("ChecksumAlgorithm") == "SHA256"
    assert requests[0]["Body"] == receipt.json().encode("utf-8")

