import json
from pathlib import Path

import pytest

from anti_uav.runtime import ExperimentRunner, sha256_file


def _runner(tmp_path: Path, *, artifacts: dict[str, Path] | None = None) -> ExperimentRunner:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    source = tmp_path / "input.txt"
    source.write_text("input\n", encoding="utf-8")
    return ExperimentRunner(
        tmp_path,
        stage="detection_eval",
        resolved_config={"seed": 42, "imgsz": 640},
        config_path=config,
        overrides={"imgsz": 640},
        inputs={"source": source},
        artifacts=artifacts,
        command=["anti-uav", "eval", "detection"],
    )


def test_experiment_runner_records_complete_run_and_references_artifact(tmp_path: Path):
    artifact = tmp_path / "outputs/result.json"
    runner = _runner(tmp_path, artifacts={"result": artifact})

    def operation() -> dict[str, bool]:
        running = json.loads(runner.manifest_path.read_text(encoding="utf-8"))
        assert running["status"] == "running"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text('{"ok": true}\n', encoding="utf-8")
        return {"ok": True}

    assert runner.run(operation) == {"ok": True}

    record = json.loads(runner.manifest_path.read_text(encoding="utf-8"))
    assert record["status"] == "complete"
    assert record["stage"] == "detection_eval"
    assert record["config"]["resolved"]["seed"] == 42
    assert record["config"]["overrides"] == {"imgsz": 640}
    assert record["inputs"]["source"]["sha256"] == sha256_file(tmp_path / "input.txt")
    assert record["artifacts"]["result"]["path"] == "outputs/result.json"
    assert record["artifacts"]["result"]["existed_before"] is False
    assert record["artifacts"]["result"]["sha256"] == sha256_file(artifact)
    assert not list(runner.manifest_path.parent.glob("*.tmp"))


def test_experiment_runner_records_failure_and_reraises(tmp_path: Path):
    runner = _runner(tmp_path)

    def operation() -> None:
        raise ValueError("broken run")

    with pytest.raises(ValueError, match="broken run"):
        runner.run(operation)

    record = json.loads(runner.manifest_path.read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error"]["type"] == "ValueError"
    assert record["error"]["message"] == "broken run"
    assert "ValueError: broken run" in record["error"]["traceback"]


def test_experiment_runner_uses_unique_run_ids(tmp_path: Path):
    first = _runner(tmp_path)
    second = _runner(tmp_path)

    first.run(lambda: None)
    second.run(lambda: None)

    assert first.run_id != second.run_id
    assert len(list((tmp_path / "outputs/manifests/runs").glob("*.json"))) == 2
