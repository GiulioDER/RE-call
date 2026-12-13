"""Propagated version tags prove identity at creation, not task health.

Red proof: 3ada1afd0 EcsSecretRotator.verify_tasks treats all matching tags as healthy.
Each unhealthy status node fails its healthy assertion. The mismatched-version case is
proven with a deliberate mutation removing the ``not missing`` term from the fixed guard.
"""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from recall.ops.rotation import EcsSecretRotator


def test_rotation_uses_the_configured_region(monkeypatch) -> None:
    """red_proofs.toml#rotation-region-ignores-recall-setting"""
    session = Mock()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(session=SimpleNamespace(Session=session)))
    monkeypatch.setenv("RECALL_AWS_REGION", "eu-west-1")
    session.return_value.client.return_value.list_tasks.return_value = {"taskArns": []}

    EcsSecretRotator().verify_tasks("cluster", "service", {"RECALL_SERVING_DSN": "v1"})
    assert session.call_args.kwargs["region_name"] == "eu-west-1"


def test_rotation_requires_at_least_one_expected_version() -> None:
    """red_proofs.toml#rotation-accepts-empty-version-expectations"""
    ecs = Mock()
    ecs.list_tasks.return_value = {"taskArns": []}
    rotator = EcsSecretRotator(ecs_client=ecs, secrets_client=object())

    try:
        rotator.verify_tasks("cluster", "service", {})
    except ValueError:
        pass
    assert not ecs.list_tasks.called


def test_rotation_reads_version_tags_from_each_describe_batch() -> None:
    """red_proofs.toml#rotation-describe-batch-omits-version-tags"""
    ecs = Mock()
    task_arns = [f"task-{number}" for number in range(101)]
    ecs.list_tasks.return_value = {"taskArns": task_arns}
    tasks: list[dict[str, object]] = [
        {"taskArn": arn, "lastStatus": "RUNNING", "healthStatus": "HEALTHY"}
        for arn in task_arns[:100]
    ]
    for task in tasks[1:]:
        task["tags"] = [{"key": "recall:secret-version:RECALL_SERVING_DSN", "value": "v1"}]
    ecs.describe_tasks.side_effect = [{"tasks": tasks}, {"tasks": []}]
    ecs.list_tags_for_resource.return_value = {"tags": []}

    rotator = EcsSecretRotator(ecs_client=ecs, secrets_client=object())
    checks = rotator.verify_tasks("cluster", "service", {"RECALL_SERVING_DSN": "v1"})

    assert ecs.describe_tasks.call_args_list == [
        call(cluster="cluster", tasks=task_arns[:100], include=["TAGS"]),
        call(cluster="cluster", tasks=task_arns[100:], include=["TAGS"]),
    ]
    ecs.list_tags_for_resource.assert_not_called()
    assert [check.task_arn for check in checks] == task_arns
    assert all(check.healthy for check in checks[1:-1])
    for check in (checks[0], checks[-1]):
        assert not check.healthy
        assert check.missing == ("RECALL_SERVING_DSN",)


@pytest.mark.parametrize(
    ("last_status", "health_status", "version"),
    [("PENDING", "HEALTHY", "v1"), ("RUNNING", "UNHEALTHY", "v1"),
     ("RUNNING", "UNKNOWN", "v1"), ("RUNNING", None, "v1"),
     ("RUNNING", "HEALTHY", "old")],
)
def test_version_tags_do_not_bypass_task_health(last_status, health_status, version) -> None:
    class Ecs:
        def list_tasks(self, **kwargs):
            return {"taskArns": ["task-a"]}

        def describe_tasks(self, **kwargs):
            return {"tasks": [{"taskArn": "task-a", "lastStatus": last_status,
                               "healthStatus": health_status,
                               "tags": [{"key": "recall:secret-version:RECALL_SERVING_DSN",
                                         "value": version}]}]}

    rotator = EcsSecretRotator(ecs_client=Ecs(), secrets_client=object())
    checks = rotator.verify_tasks("cluster", "service", {"RECALL_SERVING_DSN": "v1"})
    assert checks and not checks[0].healthy, "version identity cannot replace a healthy running task"
    with pytest.raises(RuntimeError, match="not every replacement"):
        rotator.require_all_tasks_healthy(checks)
    last_status, health_status, version = "RUNNING", "HEALTHY", "v1"
    healthy = rotator.verify_tasks("cluster", "service", {"RECALL_SERVING_DSN": "v1"})
    assert healthy[0].healthy
    rotator.require_all_tasks_healthy(healthy)


def test_secret_verify_refuses_repeated_expected_names(monkeypatch) -> None:
    """red_proofs.toml#secret-verify-accepts-repeated-expected-names"""
    from recall import cli
    from recall.ops import rotation

    rotator = Mock()
    rotator.return_value.verify_tasks.return_value = []
    monkeypatch.setattr(rotation, "EcsSecretRotator", rotator)
    args = [
        "secret", "verify", "--cluster", "demo-cluster", "--service", "demo-service",
        "--region", "eu-west-1", "--versions",
    ]
    name = "RECALL_SERVING_DSN"
    first_version = "1" * 32
    second_version = "2" * 32

    refusal = None
    try:
        cli.main([*args, f'{{"{name}":"{first_version}","{name}":"{second_version}"}}'])
    except SystemExit as exc:
        refusal = str(exc)
    assert refusal is not None, "secret verify accepted repeated expected names"
    assert "repeated secret name" in refusal
    assert first_version not in refusal
    assert second_version not in refusal
    rotator.assert_not_called()

    cli.main([*args, f'{{"{name}":"{second_version}"}}'])
    rotator.assert_called_once_with(region="eu-west-1")
    rotator.return_value.verify_tasks.assert_called_once_with(
        "demo-cluster", "demo-service", {name: second_version}
    )
