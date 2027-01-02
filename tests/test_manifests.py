"""Tests for versions.json and patches/series.json manifests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from glimmer_turbo_xt import manifests
from glimmer_turbo_xt.exceptions import ConfigError
from glimmer_turbo_xt.manifests import (
    DEFAULT_MODEL_SET,
    LlamaCppPin,
    ModelFile,
    ModelSet,
    PatchOrigin,
    ReleaseAsset,
    ReleaseManifest,
    VersionsManifest,
    find_repo_root,
    load_patch_series,
    load_versions_manifest,
    match_prebuilt_asset,
)

SHA_A = "a" * 64
SHA_B = "B" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]


def _model_file(filename: str = "model.gguf", sha256: str = SHA_A) -> dict[str, str]:
    return {"filename": filename, "sha256": sha256}


def _versions_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "llama_cpp": {
            "repository": "https://github.com/ggml-org/llama.cpp",
            "commit": "e922afc6eaafefa3aafe1ef5a806643171b46841",
        },
        "models": {
            DEFAULT_MODEL_SET: {
                "repository": "meta-models/Muse-Glimmer",
                "revision": "main",
                "files": {
                    "target": _model_file("target.gguf"),
                    "draft": _model_file("draft.gguf", SHA_B),
                },
            }
        },
    }


def _write_versions(root: Path, payload: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "versions.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_series(root: Path, payload: Any) -> None:
    (root / "patches").mkdir(parents=True, exist_ok=True)
    (root / "patches" / "series.json").write_text(json.dumps(payload), encoding="utf-8")


def _patch_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "patches": [
            {
                "path": "patches/a.patch",
                "sha256": SHA_A,
                "purpose": "first patch",
                "origin": {"repository": "https://example.com/upstream", "commit": "abc123"},
            },
            {
                "path": "patches/b.patch",
                "sha256": SHA_B,
            },
        ],
    }


def _first_asset(manifest: VersionsManifest) -> ReleaseAsset:
    releases = manifest.releases
    assert releases is not None
    return releases.assets[0]


def _asset(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "platform": "linux",
        "arch": "x86_64",
        "url": "https://example.com/releases/tool-1.0.0.tar.gz",
        "sha256": SHA_A,
    }
    payload.update(overrides)
    return payload


def test_find_repo_root_from_directory_file_and_nested_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    _write_versions(root, _versions_payload())
    _write_series(root, _patch_payload())
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    file_path = nested / "file.txt"
    file_path.write_text("x", encoding="utf-8")

    assert find_repo_root(root) == root.resolve()
    assert find_repo_root(nested) == root.resolve()
    assert find_repo_root(file_path) == root.resolve()

    monkeypatch.chdir(nested)
    assert find_repo_root() == root.resolve()


def test_find_repo_root_requires_both_manifests(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not find the glimmer-turbo-xt repository root"):
        find_repo_root(tmp_path)

    (tmp_path / "versions.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not find"):
        find_repo_root(tmp_path)


def test_load_versions_manifest_full(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["models"][DEFAULT_MODEL_SET]["repository"] = "meta-models/Muse-Glimmer///"
    payload["models"][DEFAULT_MODEL_SET]["files"]["mmproj"] = _model_file("mmproj.gguf", SHA_B)
    payload["releases"] = {
        "tag": "v1.0.0",
        "assets": [_asset(archive="TAR.GZ")],
    }
    _write_versions(tmp_path, payload)

    manifest = load_versions_manifest(tmp_path)

    assert manifest.schema_version == 1
    assert manifest.llama_cpp == LlamaCppPin(
        repository="https://github.com/ggml-org/llama.cpp",
        commit="e922afc6eaafefa3aafe1ef5a806643171b46841",
    )
    model = manifest.models[DEFAULT_MODEL_SET]
    assert model.repository == "meta-models/Muse-Glimmer"
    assert model.revision == "main"
    assert model.target.filename == "target.gguf"
    assert model.draft.sha256 == SHA_B.lower()
    assert model.mmproj is not None
    assert model.mmproj.filename == "mmproj.gguf"
    assert manifest.releases is not None
    assert manifest.releases.tag == "v1.0.0"
    assert manifest.releases.assets[0].archive == "tar.gz"
    assert manifest.releases.assets[0].filename == "tool-1.0.0.tar.gz"


def test_repository_versions_manifest_pins_gsq_rco_iq3_xxs_and_preserves_int4() -> None:
    manifest = load_versions_manifest(REPO_ROOT)

    assert DEFAULT_MODEL_SET == "muse-glimmer-1.5-int4"
    int4 = manifest.models[DEFAULT_MODEL_SET]
    assert int4.repository == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert int4.revision == "916bf4e6737f6e99751310a7d4c569f21da516aa"
    assert int4.target.filename == "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert int4.target.sha256 == "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
    assert int4.draft.filename == "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert int4.draft.sha256 == "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
    assert int4.mmproj is None

    gsq = manifest.models["muse-glimmer-1.5-gsq-rco-iq3-xxs"]
    assert gsq.repository == "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
    assert gsq.revision == "910b6e20c9764098ef08b708df2e2be98a3c8394"
    assert set(gsq.files) == {"target", "draft", "mmproj"}
    assert gsq.target.filename == "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
    assert gsq.target.sha256 == "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"
    assert gsq.draft.filename == "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
    assert gsq.draft.sha256 == "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745"
    assert gsq.mmproj is not None
    assert gsq.mmproj.filename == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    assert gsq.mmproj.sha256 == "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107"


def test_load_versions_manifest_defaults_models_and_releases(tmp_path: Path) -> None:
    payload = _versions_payload()
    del payload["models"]
    _write_versions(tmp_path, payload)

    manifest = load_versions_manifest(tmp_path)

    assert manifest.models == {}
    assert manifest.releases is None


def test_load_versions_manifest_schema_version_defaults_to_one(tmp_path: Path) -> None:
    payload = _versions_payload()
    del payload["schema_version"]
    _write_versions(tmp_path, payload)

    assert load_versions_manifest(tmp_path).schema_version == 1


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.update(schema_version=True), "schema_version must be an integer"),
        (lambda d: d.update(schema_version="1"), "schema_version must be an integer"),
        (lambda d: d.update(schema_version=2), "unsupported schema_version 2"),
        (lambda d: d.update(llama_cpp=[]), "'llama_cpp' must be an object"),
        (
            lambda d: d["llama_cpp"].pop("repository"),
            "versions.json.llama_cpp: 'repository' must be a non-empty string",
        ),
        (
            lambda d: d["llama_cpp"].update(commit=" "),
            "versions.json.llama_cpp: 'commit' must be a non-empty string",
        ),
        (lambda d: d.update(models=[]), "'models' must be an object"),
        (lambda d: d["models"].update(bad="x"), "must be an object"),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET].update(repository=" "),
            "'repository' must be a non-empty string",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET].update(files=[]),
            "files must be an object",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET]["files"].update(extra="bad"),
            "files.extra must be an object",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET]["files"]["target"].pop("filename"),
            "files.target: 'filename' must be a non-empty string",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET]["files"]["target"].update(sha256="xyz"),
            "sha256 must be 64 hexadecimal characters",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET]["files"].pop("target"),
            "files must define a 'target' entry",
        ),
        (
            lambda d: d["models"][DEFAULT_MODEL_SET]["files"].pop("draft"),
            "files must define a 'draft' entry",
        ),
        (lambda d: d.update(releases="bad"), "'releases' must be an object or list"),
        (lambda d: d["releases"].update(tag=1), "'tag' must be a string"),
        (
            lambda d: d.update(releases={"assets": "bad"}),
            "releases.assets must be a list or object",
        ),
    ],
)
def test_load_versions_manifest_rejects_invalid_documents(
    tmp_path: Path,
    mutator: Any,
    match: str,
) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": []}
    mutator(payload)
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match=match):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{", "is not valid JSON"),
        ("[]", "must contain a JSON object"),
    ],
)
def test_load_versions_manifest_rejects_unreadable_json(
    tmp_path: Path,
    content: str,
    match: str,
) -> None:
    (tmp_path / "versions.json").write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match=match):
        load_versions_manifest(tmp_path)


def test_load_versions_manifest_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not read"):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize(
    "filename",
    [
        ".",
        "..",
        "a:b.gguf",
        "/absolute.gguf",
        "dir/file.gguf",
        r"dir\file.gguf",
        "trailing.",
        "bad\x01name",
        "bad*name",
        'bad"name',
        "bad<name",
        "bad|name",
        "bad?name",
        "CON",
        "con.txt",
        "NUL.gguf",
        "COM1.gguf",
        "LPT9.gguf",
    ],
)
def test_model_filename_validation_rejects_unsafe_names(
    tmp_path: Path,
    filename: str,
) -> None:
    payload = _versions_payload()
    payload["models"][DEFAULT_MODEL_SET]["files"]["target"]["filename"] = filename
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match="filename must be a plain file name"):
        load_versions_manifest(tmp_path)


def test_model_filename_validation_rejects_empty_string(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["models"][DEFAULT_MODEL_SET]["files"]["target"]["filename"] = ""
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match="'filename' must be a non-empty string"):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize("filename", ["", " leading.gguf", "trailing "])
def test_validate_filename_rejects_untrimmed_or_empty(filename: str) -> None:
    with pytest.raises(ConfigError, match="filename must be a plain file name"):
        manifests._validate_filename(filename, context="test")


@pytest.mark.parametrize(
    "filename",
    ["model.gguf", "dflash-model_Q4_K.gguf", "nul_model.bin", "model..gguf"],
)
def test_model_filename_validation_accepts_safe_names(tmp_path: Path, filename: str) -> None:
    payload = _versions_payload()
    payload["models"][DEFAULT_MODEL_SET]["files"]["target"]["filename"] = filename
    _write_versions(tmp_path, payload)

    manifest = load_versions_manifest(tmp_path)

    assert manifest.models[DEFAULT_MODEL_SET].target.filename == filename


def test_model_set_properties_require_target_and_draft() -> None:
    only_target = ModelSet(
        name="set",
        repository="repo",
        revision="rev",
        files={"target": ModelFile("target.gguf", SHA_A)},
    )
    assert only_target.target.filename == "target.gguf"
    assert only_target.mmproj is None
    with pytest.raises(ConfigError, match="does not define a 'draft' file"):
        _ = only_target.draft

    empty = ModelSet(name="empty", repository="repo", revision="rev", files={})
    with pytest.raises(ConfigError, match="does not define a 'target' file"):
        _ = empty.target


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("tool.zip", "zip"),
        ("tool.tar.gz", "tar.gz"),
        ("tool.TGZ", "tgz"),
        ("tool.tar.xz", "tar.xz"),
        ("tool.txz", "txz"),
        ("tool.tar", "tar"),
    ],
)
def test_release_archive_inference(tmp_path: Path, filename: str, expected: str) -> None:
    payload = _versions_payload()
    payload["releases"] = {
        "assets": [
            {
                "platform": "linux",
                "url": f"https://example.com/downloads/{filename}",
                "sha256": SHA_A,
            }
        ]
    }
    _write_versions(tmp_path, payload)

    asset = _first_asset(load_versions_manifest(tmp_path))

    assert asset.filename == filename
    assert asset.archive == expected
    assert asset.arch == ""


def test_release_archive_inference_rejects_unknown_extension(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": [_asset(filename="tool.bin")]}
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match="could not infer archive type"):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize(
    ("archive", "expected"),
    [
        ("ZIP", "zip"),
        (" tar ", "tar"),
        ("tar.gz", "tar.gz"),
        ("tgz", "tgz"),
        ("tar.xz", "tar.xz"),
        ("txz", "txz"),
        ("tar.bz2", "tar.bz2"),
    ],
)
def test_release_explicit_archive_aliases(
    tmp_path: Path,
    archive: str,
    expected: str,
) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": [_asset(archive=archive)]}
    _write_versions(tmp_path, payload)

    assert _first_asset(load_versions_manifest(tmp_path)).archive == expected


@pytest.mark.parametrize("archive", ["rar", "7z", ""])
def test_release_explicit_archive_rejects_unknown(tmp_path: Path, archive: str) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": [_asset(archive=archive)]}
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match="unsupported release archive type"):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("linux", ("linux", None)),
        ("  WINDOWS  ", ("windows", None)),
        ("linux-x86_64", ("linux", "x86_64")),
        ("windows_amd64", ("windows", "x86_64")),
        ("darwin/arm64", ("darwin", "arm64")),
        ("mac-aarch64", ("darwin", "arm64")),
        ("linux-", ("linux", None)),
        ("linux-special", ("linux", "special")),
        ("solaris", (None, None)),
        ("solaris-x86_64", (None, None)),
    ],
)
def test_split_platform_key(key: str, expected: tuple[str | None, str | None]) -> None:
    assert manifests._split_platform_key(key) == expected


def test_parse_releases_list_shorthand(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = [_asset(), _asset(platform="windows", arch="")]
    _write_versions(tmp_path, payload)

    releases = load_versions_manifest(tmp_path).releases

    assert releases is not None
    assert releases.tag is None
    assert [asset.platform for asset in releases.assets] == ["linux", "windows"]


def test_parse_releases_dict_assets_shapes(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {
        "assets": {
            "linux": [_asset(platform="linux", arch="x86_64"), _asset(platform="linux", arch="")],
            "windows-x86_64": [
                {
                    "url": "https://example.com/windows-x86_64/tool.zip",
                    "sha256": SHA_A,
                }
            ],
            "darwin": [
                {
                    "url": "https://example.com/darwin/universal.tar.gz",
                    "sha256": SHA_B,
                }
            ],
            "windows": {
                "arm64": {
                    "url": "https://example.com/windows-arm64/tool.zip",
                    "sha256": SHA_A,
                }
            },
        }
    }
    _write_versions(tmp_path, payload)

    releases = load_versions_manifest(tmp_path).releases
    assert releases is not None
    assets = releases.assets
    assert len(assets) == 5
    assert (assets[0].platform, assets[0].arch) == ("linux", "x86_64")
    assert (assets[1].platform, assets[1].arch) == ("linux", "")
    assert (assets[2].platform, assets[2].arch) == ("windows", "x86_64")
    assert assets[2].filename == "tool.zip"
    assert (assets[3].platform, assets[3].arch) == ("darwin", "")
    assert (assets[4].platform, assets[4].arch) == ("windows", "arm64")


def test_parse_releases_dict_asset_with_explicit_platform_field(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {
        "assets": {
            "ignored-key": _asset(platform="linux", arch="arm64"),
        }
    }
    _write_versions(tmp_path, payload)

    asset = _first_asset(load_versions_manifest(tmp_path))

    assert (asset.platform, asset.arch) == ("linux", "arm64")


def test_parse_releases_nested_arch_respects_key_arch(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {
        "assets": {
            "linux-x86_64": {
                "ignored": {
                    "url": "https://example.com/tool.tar.gz",
                    "sha256": SHA_A,
                }
            }
        }
    }
    _write_versions(tmp_path, payload)

    asset = _first_asset(load_versions_manifest(tmp_path))

    assert (asset.platform, asset.arch) == ("linux", "x86_64")


@pytest.mark.parametrize(
    ("assets", "match"),
    [
        ({"linux": "bad"}, "must be an object or list"),
        ({"linux": {"arm64": "bad"}}, "must be an object"),
        ([_asset(platform=None)], "'platform' must be a non-empty string"),
        ([_asset(platform="solaris")], "unsupported platform"),
        ([_asset(arch=123)], "'arch' must be a string when present"),
        ([_asset(url="ftp://example.com/tool.zip")], "'url' must be an http or https URL"),
        ([_asset(url="https:///tool.zip")], "'url' must be an http or https URL"),
        ([_asset(url=None)], "'url' must be a non-empty string"),
        ([_asset(url="https://example.com/", filename=None)], "filename must be a plain"),
        (
            [_asset(url="https://example.com/dir/", filename=None)],
            "could not infer archive type",
        ),
        ([_asset(filename=123)], "'filename' must be a string"),
        ([_asset(archive=123)], "'archive' must be a string"),
        ([_asset(sha256="bad")], "sha256 must be 64 hexadecimal characters"),
        ("not-a-container", "must be a list or object"),
    ],
)
def test_release_asset_validation_errors(
    tmp_path: Path,
    assets: Any,
    match: str,
) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": assets}
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match=match):
        load_versions_manifest(tmp_path)


def test_release_asset_rejects_non_object_entry(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": ["not-an-object"]}
    _write_versions(tmp_path, payload)

    with pytest.raises(ConfigError, match="must be an object"):
        load_versions_manifest(tmp_path)


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        (None, ""),
        ("", ""),
        ("*", ""),
        ("   ", ""),
        ("AMD64", "x86_64"),
    ],
)
def test_release_asset_arch_normalization(
    tmp_path: Path,
    arch: Any,
    expected: str,
) -> None:
    payload = _versions_payload()
    payload["releases"] = {"assets": [_asset(arch=arch)]}
    _write_versions(tmp_path, payload)

    assert _first_asset(load_versions_manifest(tmp_path)).arch == expected


def test_load_patch_series_full(tmp_path: Path) -> None:
    _write_series(tmp_path, _patch_payload())

    series = load_patch_series(tmp_path)

    assert series.schema_version == 1
    assert len(series.patches) == 2
    first, second = series.patches
    assert first.path == "patches/a.patch"
    assert first.sha256 == SHA_A
    assert first.purpose == "first patch"
    assert first.origin == PatchOrigin(
        repository="https://example.com/upstream",
        commit="abc123",
    )
    assert second.sha256 == SHA_B.lower()
    assert second.purpose is None
    assert second.origin is None


def test_load_patch_series_defaults_schema_version(tmp_path: Path) -> None:
    payload = _patch_payload()
    del payload["schema_version"]
    _write_series(tmp_path, payload)

    assert load_patch_series(tmp_path).schema_version == 1


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.update(schema_version=True), "schema_version must be an integer"),
        (lambda d: d.update(schema_version=3), "unsupported schema_version 3"),
        (lambda d: d.update(patches={}), "'patches' must be a list"),
        (lambda d: d["patches"].append("bad"), "must be an object"),
        (lambda d: d["patches"][0].pop("path"), "'path' must be a non-empty string"),
        (lambda d: d["patches"][0].update(path="/abs.patch"), "must be relative"),
        (lambda d: d["patches"][0].update(path="../escape.patch"), "must be relative"),
        (lambda d: d["patches"][0].update(sha256="bad"), "sha256 must be 64 hex"),
        (lambda d: d["patches"][0].update(purpose=1), "'purpose' must be a string"),
        (lambda d: d["patches"][0].update(origin="upstream"), "origin must be an object"),
        (lambda d: d["patches"][0]["origin"].update(repository=1), "'repository' must be a string"),
        (lambda d: d["patches"][0]["origin"].update(commit=1), "'commit' must be a string"),
    ],
)
def test_load_patch_series_rejects_invalid_documents(
    tmp_path: Path,
    mutator: Any,
    match: str,
) -> None:
    payload = _patch_payload()
    mutator(payload)
    _write_series(tmp_path, payload)

    with pytest.raises(ConfigError, match=match):
        load_patch_series(tmp_path)


def test_load_patch_series_reports_unreadable_json(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not read"):
        load_patch_series(tmp_path)

    (tmp_path / "patches").mkdir()
    (tmp_path / "patches" / "series.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ConfigError, match="is not valid JSON"):
        load_patch_series(tmp_path)


def test_match_prebuilt_asset_exact_and_wildcard() -> None:
    exact = ReleaseAsset("linux", "x86_64", "exact.tar.gz", "https://e/x", SHA_A, "tar.gz")
    wildcard = ReleaseAsset("linux", "", "any.tar.gz", "https://e/a", SHA_B, "tar.gz")
    windows = ReleaseAsset("windows", "x86_64", "win.zip", "https://e/w", SHA_A, "zip")
    releases = ReleaseManifest(tag="v1", assets=(wildcard, exact, windows))

    assert match_prebuilt_asset(releases, platform="linux", arch="x86_64") is exact
    assert match_prebuilt_asset(releases, platform="linux", arch="arm64") is wildcard
    assert match_prebuilt_asset(releases, platform="windows", arch="amd64") is windows
    assert match_prebuilt_asset(releases, platform="linux", arch="") is wildcard
    assert match_prebuilt_asset(releases, platform="darwin", arch="x86_64") is None
    assert match_prebuilt_asset(None, platform="linux", arch="x86_64") is None


def test_match_prebuilt_asset_defaults_to_current_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(manifests, "current_platform", lambda: "linux")
    monkeypatch.setattr(manifests, "current_arch", lambda: "x86_64")
    exact = ReleaseAsset("linux", "x86_64", "exact.tar.gz", "https://e/x", SHA_A, "tar.gz")
    releases = ReleaseManifest(tag=None, assets=(exact,))

    assert match_prebuilt_asset(releases) is exact
    assert match_prebuilt_asset(releases, platform="linux", arch="unknown") is None


def test_release_manifest_payload_is_not_mutated_by_parse(tmp_path: Path) -> None:
    payload = _versions_payload()
    payload["releases"] = {"tag": "v1.0.0", "assets": [_asset()]}
    original = copy.deepcopy(payload)
    _write_versions(tmp_path, payload)

    load_versions_manifest(tmp_path)

    assert payload == original
