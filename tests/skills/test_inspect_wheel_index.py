from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY_ROOT / ".agents/skills/install-torch/scripts/inspect-wheel-index.py"
PUBLIC_VERSIONS = {
    "torch": "2.11.0",
    "torchvision": "0.26.0",
    "torchaudio": "2.11.0",
}


def write_index(directory: Path, package: str, filenames: list[str]) -> None:
    links = "\n".join(f'<a href="{filename}">{filename}</a>' for filename in filenames)
    (directory / f"{package}.html").write_text(links)


def write_trio(
    directory: Path,
    *,
    python_tag: str = "cp313",
    abi_tag: str = "cp313",
    platform_tag: str = "manylinux_2_28_x86_64",
    versions: dict[str, str] | None = None,
) -> None:
    selected_versions = versions or {package: f"{version}+cu130" for package, version in PUBLIC_VERSIONS.items()}
    for package, version in selected_versions.items():
        write_index(
            directory,
            package,
            [f"{package}-{version}-{python_tag}-{abi_tag}-{platform_tag}.whl"],
        )


def run_inspector(
    directory: Path | None,
    *,
    index_url: str = "https://download.pytorch.org/whl/cu130",
    platform: str = "linux-64",
    versions: dict[str, str] | None = None,
    json_output: bool = True,
) -> subprocess.CompletedProcess[str]:
    selected_versions = versions or PUBLIC_VERSIONS
    command = [
        sys.executable,
        str(SCRIPT),
        "--index-url",
        index_url,
        "--python-version",
        "3.13",
        "--platform",
        platform,
        "--torch-version",
        selected_versions["torch"],
        "--torchvision-version",
        selected_versions["torchvision"],
        "--torchaudio-version",
        selected_versions["torchaudio"],
    ]
    if json_output:
        command.append("--json")
    if directory is not None:
        command.extend(["--html-dir", str(directory)])
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        cwd=REPOSITORY_ROOT,
        text=True,
    )


def test_reports_a_complete_python_313_linux_trio(tmp_path: Path) -> None:
    write_index(tmp_path, "torch", ["torch-2.11.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl"])
    write_index(tmp_path, "torchvision", ["torchvision-0.26.0%2Bcu130-cp313-cp313-linux_x86_64.whl"])
    write_index(tmp_path, "torchaudio", ["torchaudio-2.11.0%2Bcu130-cp313-cp313-linux_x86_64.whl"])

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["compatible"] is True
    assert payload["selected_channel"] == "cu130"
    assert payload["channel_issue"] is None
    assert set(payload["matches"]) == {"torch", "torchvision", "torchaudio"}


def test_rejects_a_trio_when_torchaudio_has_no_matching_wheel(tmp_path: Path) -> None:
    write_index(tmp_path, "torch", ["torch-2.11.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl"])
    write_index(tmp_path, "torchvision", ["torchvision-0.26.0%2Bcu130-cp313-cp313-linux_x86_64.whl"])
    write_index(tmp_path, "torchaudio", ["torchaudio-2.11.0%2Bcu130-cp312-cp312-linux_x86_64.whl"])

    result = run_inspector(tmp_path)

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["compatible"] is False
    assert payload["missing"] == ["torchaudio"]


def test_rejects_wheels_for_the_wrong_platform(tmp_path: Path) -> None:
    write_index(tmp_path, "torch", ["torch-2.11.0-cp313-none-macosx_11_0_arm64.whl"])
    write_index(tmp_path, "torchvision", ["torchvision-0.26.0-cp313-none-macosx_11_0_arm64.whl"])
    write_index(tmp_path, "torchaudio", ["torchaudio-2.11.0-cp313-none-macosx_11_0_arm64.whl"])

    result = run_inspector(tmp_path)

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torch", "torchaudio", "torchvision"]


@pytest.mark.parametrize(
    ("python_tag", "abi_tag"),
    [
        ("cp313", "cp312"),
        ("cp313t", "cp313t"),
        ("cp313", "cp313d"),
        ("cp313", "garbage"),
    ],
)
def test_rejects_incompatible_python_abi_pairs(
    tmp_path: Path,
    python_tag: str,
    abi_tag: str,
) -> None:
    write_trio(tmp_path, python_tag=python_tag, abi_tag=abi_tag)

    result = run_inspector(tmp_path)

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torch", "torchaudio", "torchvision"]


@pytest.mark.parametrize("abi_tag", ["abi3", "none"])
def test_accepts_stable_or_abi_independent_wheels(tmp_path: Path, abi_tag: str) -> None:
    write_trio(tmp_path, abi_tag=abi_tag)

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_accepts_a_compatible_pair_from_compressed_tags(tmp_path: Path) -> None:
    write_trio(tmp_path, python_tag="cp312.cp313", abi_tag="cp312.cp313")

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_rejects_an_explicit_local_version_mismatch(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+cpu",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0+cu130",
    }
    requested_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0+cu130",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(tmp_path, versions=requested_versions)

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torch"]


def test_rejects_a_local_version_for_the_wrong_official_channel(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+cpu",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0+cu130",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(tmp_path)

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torch"]


def test_normalizes_local_version_separators_and_case(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+BUILD_one",
        "torchvision": "0.26.0+build.one",
        "torchaudio": "2.11.0+Build_One",
    }
    requested_versions = {
        "torch": "2.11.0+build-one",
        "torchvision": "0.26.0+BUILD-one",
        "torchaudio": "2.11.0+build-one",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(
        tmp_path,
        index_url="https://example.invalid/whl/custom",
        versions=requested_versions,
    )

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_allows_an_unlabelled_wheel_on_an_official_channel(tmp_path: Path) -> None:
    write_trio(tmp_path, versions=PUBLIC_VERSIONS)

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_rejects_conflicting_explicit_local_versions(tmp_path: Path) -> None:
    write_trio(tmp_path)
    requested_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cpu",
        "torchaudio": "2.11.0+cu130",
    }

    result = run_inspector(tmp_path, versions=requested_versions)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "index inspection failed: conflicting local version labels" in result.stderr


def test_rejects_a_mixed_channel_trio_from_a_custom_index(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+cpu",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0+rocm7.1",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(tmp_path, index_url="https://example.invalid/whl/custom")

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["compatible"] is False
    assert payload["missing"] == []
    assert all(payload["matches"].values())
    assert payload["selected_channel"] is None
    assert "no common local version channel" in payload["channel_issue"]

    text_result = run_inspector(
        tmp_path,
        index_url="https://example.invalid/whl/custom",
        json_output=False,
    )

    assert text_result.returncode == 1
    assert "channel incompatibility:" in text_result.stdout
    assert "MISSING" not in text_result.stdout


def test_rejects_multiple_complete_channels_without_an_explicit_target(tmp_path: Path) -> None:
    for package, version in PUBLIC_VERSIONS.items():
        write_index(
            tmp_path,
            package,
            [
                f"{package}-{version}+cpu-cp313-cp313-manylinux_2_28_x86_64.whl",
                f"{package}-{version}+cu130-cp313-cp313-manylinux_2_28_x86_64.whl",
            ],
        )

    result = run_inspector(tmp_path, index_url="https://example.invalid/whl/custom")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "multiple compatible local version channels" in result.stderr
    assert "specify one explicit +local target" in result.stderr


def test_rejects_channel_ambiguity_created_by_unlabelled_wildcards(tmp_path: Path) -> None:
    write_index(
        tmp_path,
        "torch",
        [
            "torch-2.11.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torch-2.11.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl",
        ],
    )
    write_index(
        tmp_path,
        "torchvision",
        ["torchvision-0.26.0-cp313-cp313-manylinux_2_28_x86_64.whl"],
    )
    write_index(
        tmp_path,
        "torchaudio",
        [
            "torchaudio-2.11.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torchaudio-2.11.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl",
        ],
    )

    result = run_inspector(tmp_path, index_url="https://example.invalid/whl/custom")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "multiple compatible local version channels" in result.stderr


def test_a_single_explicit_local_version_propagates_to_the_trio(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0",
    }
    requested_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0",
        "torchaudio": "2.11.0",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(
        tmp_path,
        index_url="https://example.invalid/whl/custom",
        versions=requested_versions,
    )

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_a_propagated_local_version_rejects_another_package_channel(tmp_path: Path) -> None:
    candidate_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cpu",
        "torchaudio": "2.11.0+cu130",
    }
    requested_versions = {
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0",
        "torchaudio": "2.11.0",
    }
    write_trio(tmp_path, versions=candidate_versions)

    result = run_inspector(
        tmp_path,
        index_url="https://example.invalid/whl/custom",
        versions=requested_versions,
    )

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torchvision"]


def test_rejects_a_conflict_between_explicit_local_and_index_channel(tmp_path: Path) -> None:
    write_trio(tmp_path)
    requested_versions = {
        "torch": "2.11.0+cpu",
        "torchvision": "0.26.0",
        "torchaudio": "2.11.0",
    }

    result = run_inspector(tmp_path, versions=requested_versions)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "conflicts with index channel cu130" in result.stderr


def test_selects_a_common_channel_when_custom_index_candidates_coexist(tmp_path: Path) -> None:
    candidates = {
        "torch": ["2.11.0+cpu", "2.11.0+cu130", "2.11.0"],
        "torchvision": ["0.26.0+cu130", "0.26.0+rocm7.1"],
        "torchaudio": ["2.11.0+xpu", "2.11.0+cu130"],
    }
    for package, versions in candidates.items():
        write_index(
            tmp_path,
            package,
            [f"{package}-{version}-cp313-cp313-manylinux_2_28_x86_64.whl" for version in versions],
        )

    result = run_inspector(tmp_path, index_url="https://example.invalid/whl/custom")

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["compatible"] is True
    assert payload["selected_channel"] == "cu130"
    assert payload["channel_issue"] is None
    assert all(
        matches and all("+cu130-" in filename or "+" not in filename for filename in matches)
        for matches in payload["matches"].values()
    )
    assert any("+" not in filename for matches in payload["matches"].values() for filename in matches)


def test_accepts_an_all_unlabelled_custom_trio_without_selecting_a_channel(tmp_path: Path) -> None:
    write_trio(tmp_path, versions=PUBLIC_VERSIONS)

    result = run_inspector(tmp_path, index_url="https://example.invalid/whl/custom")

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["compatible"] is True
    assert payload["selected_channel"] is None
    assert payload["channel_issue"] is None


@pytest.mark.parametrize("platform_tag", ["musllinux_1_2_x86_64", "notlinux_x86_64"])
def test_rejects_non_manylinux_linux_lookalikes(tmp_path: Path, platform_tag: str) -> None:
    write_trio(tmp_path, platform_tag=platform_tag)

    result = run_inspector(tmp_path)

    assert result.returncode == 1
    assert json.loads(result.stdout)["missing"] == ["torch", "torchaudio", "torchvision"]


def test_accepts_a_compound_manylinux_platform_tag(tmp_path: Path) -> None:
    write_trio(tmp_path, platform_tag="manylinux_2_28_x86_64.linux_x86_64")

    result = run_inspector(tmp_path)

    assert result.returncode == 0


@pytest.mark.parametrize(
    "platform_tag",
    [
        "macosx_11_0_arm64",
        "macosx_11_0_universal2",
        "macosx_10_9_x86_64.macosx_11_0_arm64",
    ],
)
def test_accepts_valid_macos_arm_platform_tags(tmp_path: Path, platform_tag: str) -> None:
    write_trio(tmp_path, platform_tag=platform_tag, versions=PUBLIC_VERSIONS)

    result = run_inspector(tmp_path, platform="osx-arm64")

    assert result.returncode == 0


def test_rejects_a_malformed_macos_platform_tag(tmp_path: Path) -> None:
    write_trio(tmp_path, platform_tag="macosx_bad_arm64", versions=PUBLIC_VERSIONS)

    result = run_inspector(tmp_path, platform="osx-arm64")

    assert result.returncode == 1


def test_accepts_win_amd64_from_a_compound_platform_tag(tmp_path: Path) -> None:
    write_trio(tmp_path, platform_tag="win32.win_amd64", versions=PUBLIC_VERSIONS)

    result = run_inspector(tmp_path, platform="win-64")

    assert result.returncode == 0


def test_accepts_an_optional_numeric_wheel_build_tag(tmp_path: Path) -> None:
    for package, version in PUBLIC_VERSIONS.items():
        write_index(
            tmp_path,
            package,
            [f"{package}-{version}+cu130-1-cp313-cp313-manylinux_2_28_x86_64.whl"],
        )

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


@pytest.mark.parametrize("build_tag", ["1.foo", "1+foo"])
def test_accepts_extended_wheel_build_tags(tmp_path: Path, build_tag: str) -> None:
    for package, version in PUBLIC_VERSIONS.items():
        write_index(
            tmp_path,
            package,
            [f"{package}-{version}+cu130-{build_tag}-cp313-cp313-manylinux_2_28_x86_64.whl"],
        )

    result = run_inspector(tmp_path)

    assert result.returncode == 0
    assert json.loads(result.stdout)["compatible"] is True


def test_help_documents_socket_timeout_and_response_limit() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        check=False,
        capture_output=True,
        cwd=REPOSITORY_ROOT,
        text=True,
    )

    assert result.returncode == 0
    assert "30-second socket inactivity timeout" in result.stdout
    assert "16 MiB response limit" in result.stdout
    assert "not a wall-clock deadline" in result.stdout


def run_against_http_handler(
    handler: type[BaseHTTPRequestHandler],
) -> subprocess.CompletedProcess[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        return run_inspector(None, index_url=f"http://127.0.0.1:{port}/whl/cpu")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_reports_a_truncated_http_response_as_an_inspection_error() -> None:
    class TruncatedResponseHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b"<a href='torch.whl'>torch.whl</a>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body) + 100))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    result = run_against_http_handler(TruncatedResponseHandler)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "index inspection failed:" in result.stderr
    assert "Traceback" not in result.stderr


def test_rejects_an_index_larger_than_the_response_limit() -> None:
    class OversizedResponseHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(16 * 1024 * 1024 + 1))
            self.end_headers()
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    result = run_against_http_handler(OversizedResponseHandler)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "index response exceeds 16777216 bytes" in result.stderr
    assert "Traceback" not in result.stderr
