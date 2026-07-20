from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypedDict, cast

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY_ROOT / ".agents/skills/setup-torch/scripts/detect-environment.py"


class CommandResult(TypedDict):
    available: bool
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    error: str | None


class NvidiaInfo(TypedDict):
    available: bool
    detected: bool
    driver_version: str | None
    driver_cuda_max: str | None
    gpus: list[str]
    interpretation: str
    summary: CommandResult
    gpu_query: CommandResult


class EnvironmentInfo(TypedDict):
    os: str
    architecture: str
    python_version: str
    apple_silicon: bool
    candidate_backend: str
    verification_required: bool
    candidate_reason: str
    nvidia_smi: NvidiaInfo
    nvtop: CommandResult


CommandRunner = Callable[[str, list[str]], CommandResult]


class DetectorModule(Protocol):
    subprocess: ModuleType
    shutil: ModuleType

    def detect_environment(
        self,
        *,
        system: str | None = None,
        machine: str | None = None,
        python_version: str | None = None,
        command_runner: CommandRunner | None = None,
    ) -> EnvironmentInfo: ...

    def run_command(self, executable: str, arguments: list[str]) -> CommandResult: ...


def load_detector() -> DetectorModule:
    spec = importlib.util.spec_from_file_location("detect_environment", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load detect-environment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(DetectorModule, module)


def command_result(
    *,
    available: bool = True,
    returncode: int | None = 0,
    stdout: str = "",
    stderr: str = "",
    timed_out: bool = False,
    error: str | None = None,
) -> CommandResult:
    return {
        "available": available,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
        "error": error,
    }


def unavailable_result() -> CommandResult:
    return command_result(available=False, returncode=None)


def nvidia_runner(
    *,
    summary_stdout: str,
    query_stdout: str = "NVIDIA RTX 5090\n",
    query_stderr: str = "",
    query_returncode: int | None = 0,
) -> CommandRunner:
    def runner(executable: str, arguments: list[str]) -> CommandResult:
        if executable == "nvidia-smi" and arguments:
            return command_result(
                returncode=query_returncode,
                stdout=query_stdout,
                stderr=query_stderr,
            )
        if executable == "nvidia-smi":
            return command_result(stdout=summary_stdout)
        return command_result(stdout="nvtop 3.2.0\n")

    return runner


def test_detects_nvidia_and_treats_legacy_cuda_as_a_driver_limit() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        python_version="3.13.5",
        command_runner=nvidia_runner(
            summary_stdout="Driver Version: 590.48.01   CUDA Version: 13.2",
        ),
    )

    assert payload["candidate_backend"] == "cuda"
    assert payload["verification_required"] is True
    assert "runtime" in payload["candidate_reason"]
    assert payload["nvidia_smi"]["detected"] is True
    assert payload["nvidia_smi"]["driver_version"] == "590.48.01"
    assert payload["nvidia_smi"]["driver_cuda_max"] == "13.2"
    assert "latest/maximum driver-supported CUDA level" in payload["nvidia_smi"]["interpretation"]
    assert "matching CUDA toolkit" in payload["nvidia_smi"]["interpretation"]


def test_parses_current_nvidia_version_labels() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        command_runner=nvidia_runner(
            summary_stdout="KMD Version: 590.48.01 | CUDA UMD Version: 13.2",
        ),
    )

    assert payload["nvidia_smi"]["driver_version"] == "590.48.01"
    assert payload["nvidia_smi"]["driver_cuda_max"] == "13.2"


def test_preserves_alphanumeric_and_suffix_version_tokens() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        command_runner=nvidia_runner(
            summary_stdout="KMD Version: 590.48.01-beta | CUDA UMD Version: 13.2a",
        ),
    )

    assert payload["nvidia_smi"]["driver_version"] == "590.48.01-beta"
    assert payload["nvidia_smi"]["driver_cuda_max"] == "13.2a"


def test_preserves_na_version_tokens() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        command_runner=nvidia_runner(
            summary_stdout="KMD Version: N/A | CUDA UMD Version: N/A",
        ),
    )

    assert payload["nvidia_smi"]["driver_version"] == "N/A"
    assert payload["nvidia_smi"]["driver_cuda_max"] == "N/A"


def test_prefers_current_nvidia_labels_over_legacy_labels() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        command_runner=nvidia_runner(
            summary_stdout=(
                "Driver Version: legacy-driver | KMD Version: current-driver | "
                "CUDA Version: legacy-cuda | CUDA UMD Version: current-cuda"
            ),
        ),
    )

    assert payload["nvidia_smi"]["driver_version"] == "current-driver"
    assert payload["nvidia_smi"]["driver_cuda_max"] == "current-cuda"


@pytest.mark.parametrize(
    ("system", "machine"),
    [("darwin", "ARM64"), ("Darwin", "aarch64")],
)
def test_detects_apple_silicon_aliases_as_mps_candidates(system: str, machine: str) -> None:
    detector = load_detector()

    payload = detector.detect_environment(
        system=system,
        machine=machine,
        python_version="3.13.5",
        command_runner=lambda _executable, _arguments: unavailable_result(),
    )

    assert payload["os"] == system
    assert payload["architecture"] == machine
    assert payload["apple_silicon"] is True
    assert payload["candidate_backend"] == "mps"
    assert payload["verification_required"] is True
    assert "runtime" in payload["candidate_reason"]


def test_does_not_treat_rosetta_x86_64_as_apple_silicon() -> None:
    detector = load_detector()

    payload = detector.detect_environment(
        system="Darwin",
        machine="x86_64",
        command_runner=lambda _executable, _arguments: unavailable_result(),
    )

    assert payload["apple_silicon"] is False
    assert payload["candidate_backend"] == "cpu"


def test_falls_back_to_cpu_without_claiming_no_gpu_exists() -> None:
    detector = load_detector()

    payload = detector.detect_environment(
        system="Linux",
        machine="aarch64",
        python_version="3.13.5",
        command_runner=lambda _executable, _arguments: unavailable_result(),
    )

    assert payload["candidate_backend"] == "cpu"
    assert payload["verification_required"] is True
    assert "safe fallback" in payload["candidate_reason"]
    assert payload["nvidia_smi"]["detected"] is False
    assert "does not prove that no NVIDIA GPU exists" in payload["nvidia_smi"]["interpretation"]


def test_does_not_detect_nvidia_when_the_summary_probe_fails() -> None:
    detector = load_detector()

    def runner(executable: str, _arguments: list[str]) -> CommandResult:
        if executable == "nvidia-smi":
            return command_result(returncode=9, stderr="driver communication failed")
        return unavailable_result()

    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        command_runner=runner,
    )

    assert payload["candidate_backend"] == "cpu"
    assert payload["nvidia_smi"]["available"] is True
    assert payload["nvidia_smi"]["detected"] is False
    assert payload["nvidia_smi"]["summary"]["stderr"] == "driver communication failed"
    assert payload["nvidia_smi"]["gpu_query"]["returncode"] is None
    assert "does not prove that no NVIDIA GPU exists" in payload["nvidia_smi"]["interpretation"]


def test_gpu_query_failure_leaves_enumeration_unconfirmed() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        command_runner=nvidia_runner(
            summary_stdout="Driver Version: 590.48.01   CUDA Version: 13.2",
            query_returncode=1,
            query_stdout="",
            query_stderr="query failed",
        ),
    )

    assert payload["candidate_backend"] == "cpu"
    assert payload["nvidia_smi"]["detected"] is False
    assert payload["nvidia_smi"]["gpus"] == []
    assert payload["nvidia_smi"]["gpu_query"]["stderr"] == "query failed"
    assert "enumeration is unconfirmed" in payload["nvidia_smi"]["interpretation"]
    assert "does not prove that no NVIDIA GPU exists" in payload["nvidia_smi"]["interpretation"]
    assert "latest/maximum driver-supported CUDA level" in payload["nvidia_smi"]["interpretation"]
    assert "matching CUDA toolkit" in payload["nvidia_smi"]["interpretation"]


def test_empty_successful_gpu_query_leaves_enumeration_unconfirmed() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        command_runner=nvidia_runner(
            summary_stdout="Driver Version: 590.48.01   CUDA Version: 13.2",
            query_stdout="\n",
        ),
    )

    assert payload["candidate_backend"] == "cpu"
    assert payload["nvidia_smi"]["detected"] is False
    assert payload["nvidia_smi"]["gpus"] == []
    assert "enumeration is unconfirmed" in payload["nvidia_smi"]["interpretation"]


def test_gpu_query_parses_only_stdout_and_preserves_stderr() -> None:
    detector = load_detector()
    payload = detector.detect_environment(
        system="Linux",
        machine="x86_64",
        command_runner=nvidia_runner(
            summary_stdout="Driver Version: 590.48.01   CUDA Version: 13.2",
            query_stdout="NVIDIA RTX 5090\n",
            query_stderr="persistence mode warning\n",
        ),
    )

    assert payload["candidate_backend"] == "cuda"
    assert payload["nvidia_smi"]["detected"] is True
    assert payload["nvidia_smi"]["gpus"] == ["NVIDIA RTX 5090"]
    assert payload["nvidia_smi"]["gpu_query"]["stderr"] == "persistence mode warning\n"


def test_run_command_separates_stdout_and_stderr() -> None:
    detector = load_detector()

    result = detector.run_command(
        sys.executable,
        ["-c", "import sys; print('standard output'); print('standard error', file=sys.stderr)"],
    )

    assert result == command_result(stdout="standard output", stderr="standard error")


def test_run_command_reports_a_missing_executable() -> None:
    detector = load_detector()

    result = detector.run_command("template-python-pixi-command-that-does-not-exist", [])

    assert result == unavailable_result()


def test_run_command_reports_a_timeout_without_a_return_code(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = load_detector()

    def time_out(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd=["probe"], timeout=5)

    monkeypatch.setattr(detector.shutil, "which", lambda _executable: "/fake/probe")
    monkeypatch.setattr(detector.subprocess, "run", time_out)

    result = detector.run_command("probe", ["--version"])

    assert result["available"] is True
    assert result["returncode"] is None
    assert result["timed_out"] is True
    assert result["error"] is not None


def test_run_command_reports_a_launch_error_without_a_return_code(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = load_detector()

    def fail_to_launch(*_args: object, **_kwargs: object) -> None:
        raise OSError("launch failed")

    monkeypatch.setattr(detector.shutil, "which", lambda _executable: "/fake/probe")
    monkeypatch.setattr(detector.subprocess, "run", fail_to_launch)

    result = detector.run_command("probe", [])

    assert result == command_result(returncode=None, error="launch failed")


def assert_command_result_schema(value: object) -> None:
    assert isinstance(value, dict)
    payload = cast(dict[str, object], value)
    assert set(payload) == {"available", "returncode", "stdout", "stderr", "timed_out", "error"}
    assert isinstance(payload["available"], bool)
    assert payload["returncode"] is None or type(payload["returncode"]) is int
    assert isinstance(payload["stdout"], str)
    assert isinstance(payload["stderr"], str)
    assert isinstance(payload["timed_out"], bool)
    assert payload["error"] is None or isinstance(payload["error"], str)


def test_cli_json_contains_the_complete_typed_environment_contract(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        check=False,
        capture_output=True,
        cwd=tmp_path,
        text=True,
    )

    assert result.returncode == 0
    decoded: object = json.loads(result.stdout)
    assert isinstance(decoded, dict)
    payload = cast(dict[str, object], decoded)
    assert set(payload) == {
        "apple_silicon",
        "architecture",
        "candidate_backend",
        "candidate_reason",
        "nvidia_smi",
        "nvtop",
        "os",
        "python_version",
        "verification_required",
    }
    assert isinstance(payload["apple_silicon"], bool)
    assert isinstance(payload["architecture"], str)
    assert isinstance(payload["candidate_backend"], str)
    assert payload["candidate_backend"] in {"cpu", "cuda", "mps"}
    assert isinstance(payload["candidate_reason"], str)
    assert isinstance(payload["os"], str)
    assert isinstance(payload["python_version"], str)
    assert payload["verification_required"] is True

    nvidia_value = payload["nvidia_smi"]
    assert isinstance(nvidia_value, dict)
    nvidia = cast(dict[str, object], nvidia_value)
    assert set(nvidia) == {
        "available",
        "detected",
        "driver_cuda_max",
        "driver_version",
        "gpu_query",
        "gpus",
        "interpretation",
        "summary",
    }
    assert isinstance(nvidia["available"], bool)
    assert isinstance(nvidia["detected"], bool)
    assert nvidia["driver_cuda_max"] is None or isinstance(nvidia["driver_cuda_max"], str)
    assert nvidia["driver_version"] is None or isinstance(nvidia["driver_version"], str)
    assert isinstance(nvidia["gpus"], list)
    assert all(isinstance(gpu, str) for gpu in cast(list[object], nvidia["gpus"]))
    assert isinstance(nvidia["interpretation"], str)
    assert_command_result_schema(nvidia["summary"])
    assert_command_result_schema(nvidia["gpu_query"])
    assert_command_result_schema(payload["nvtop"])
