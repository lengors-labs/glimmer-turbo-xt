"""Repository manifests: ``versions.json`` and ``patches/series.json``.

The optional ``releases`` section of ``versions.json`` describes prebuilt
release assets. The preferred structure is::

    "releases": {
      "tag": "v1.0.0",
      "assets": [
        {
          "platform": "linux",
          "arch": "x86_64",
          "filename": "glimmer-turbo-1.0.0-linux-cu13-sm89.tar.gz",
          "url": "https://github.com/.../releases/download/v1.0.0/file.tar.gz",
          "sha256": "<64 hex characters>",
          "archive": "tar.gz"
        }
      ]
    }

``assets`` may also be a mapping keyed by platform (optionally with an
architecture suffix such as ``windows-x86_64``) and points to an asset or a
mapping of architectures to assets. ``arch`` is optional and acts as a wildcard
when omitted; ``filename`` defaults to the URL basename and ``archive`` is
inferred from the filename when omitted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from glimmer_turbo_xt.exceptions import ConfigError
from glimmer_turbo_xt.platforms import (
    current_arch,
    current_platform,
    normalize_arch,
    normalize_platform,
)

__all__ = [
    "DEFAULT_MODEL_SET",
    "LlamaCppPin",
    "ModelFile",
    "ModelSet",
    "PatchEntry",
    "PatchOrigin",
    "PatchSeries",
    "ReleaseAsset",
    "ReleaseManifest",
    "VersionsManifest",
    "find_repo_root",
    "load_patch_series",
    "load_versions_manifest",
    "match_prebuilt_asset",
]

DEFAULT_MODEL_SET = "muse-glimmer-1.5-int4"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    "CLOCK$",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One pinned model file."""

    filename: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelSet:
    """A named model set from ``versions.json``."""

    name: str
    repository: str
    revision: str
    files: dict[str, ModelFile]

    @property
    def target(self) -> ModelFile:
        """Return the target model file pin."""
        return self._require("target")

    @property
    def draft(self) -> ModelFile:
        """Return the draft model file pin."""
        return self._require("draft")

    @property
    def mmproj(self) -> ModelFile | None:
        """Return the optional multimodal projector pin."""
        return self.files.get("mmproj")

    def _require(self, role: str) -> ModelFile:
        file = self.files.get(role)
        if file is None:
            raise ConfigError(f"model set {self.name!r} does not define a {role!r} file")
        return file


@dataclass(frozen=True, slots=True)
class LlamaCppPin:
    """Pinned upstream llama.cpp repository and commit."""

    repository: str
    commit: str


@dataclass(frozen=True, slots=True)
class ReleaseAsset:
    """One prebuilt release asset entry."""

    platform: str
    arch: str
    filename: str
    url: str
    sha256: str
    archive: str


@dataclass(frozen=True, slots=True)
class ReleaseManifest:
    """Optional prebuilt release information."""

    tag: str | None
    assets: tuple[ReleaseAsset, ...]


@dataclass(frozen=True, slots=True)
class VersionsManifest:
    """Parsed ``versions.json``."""

    schema_version: int
    llama_cpp: LlamaCppPin
    models: dict[str, ModelSet]
    releases: ReleaseManifest | None


@dataclass(frozen=True, slots=True)
class PatchOrigin:
    """Optional upstream origin metadata for a patch."""

    repository: str | None
    commit: str | None


@dataclass(frozen=True, slots=True)
class PatchEntry:
    """One ordered patch entry from ``patches/series.json``."""

    path: str
    sha256: str
    purpose: str | None
    origin: PatchOrigin | None


@dataclass(frozen=True, slots=True)
class PatchSeries:
    """Parsed ``patches/series.json``."""

    schema_version: int
    patches: tuple[PatchEntry, ...]


def find_repo_root(start: Path | None = None) -> Path:
    """Find the repository root containing both manifest files.

    Args:
        start: Starting directory; defaults to the current working directory.

    Returns:
        Resolved repository root path.

    Raises:
        ConfigError: If no ancestor contains both manifests.
    """
    initial = (start if start is not None else Path.cwd()).resolve()
    current = initial.parent if initial.is_file() else initial
    for candidate in (current, *current.parents):
        if (candidate / "versions.json").is_file() and (
            candidate / "patches" / "series.json"
        ).is_file():
            return candidate
    raise ConfigError(
        "could not find the glimmer-turbo-xt repository root: expected versions.json and "
        f"patches/series.json in {initial} or one of its parents"
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return data


def _require_string(mapping: dict[str, Any], key: str, *, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}: {key!r} must be a non-empty string")
    return str(value).strip()


def _optional_string(mapping: dict[str, Any], key: str, *, context: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{context}: {key!r} must be a string")
    return value


def _require_schema_version(data: dict[str, Any], *, context: str) -> int:
    value = data.get("schema_version", 1)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{context}: schema_version must be an integer")
    if value != 1:
        raise ConfigError(f"{context}: unsupported schema_version {value}; expected 1")
    return value


def _validate_sha256(value: str, *, context: str) -> str:
    if not _SHA256_RE.fullmatch(value):
        raise ConfigError(f"{context}: sha256 must be 64 hexadecimal characters")
    return value.lower()


def _validate_filename(value: str, *, context: str) -> str:
    candidate = value.strip()
    pure = PurePosixPath(candidate.replace("\\", "/"))
    reserved_stem = candidate.split(".", 1)[0].upper()
    if (
        not candidate
        or candidate != value
        or candidate in {".", ".."}
        or ":" in candidate
        or pure.is_absolute()
        or len(pure.parts) != 1
        or ".." in pure.parts
        or candidate.endswith((" ", "."))
        or any(ord(char) < 32 or char in '<>"|?*' for char in candidate)
        or reserved_stem in _WINDOWS_RESERVED_NAMES
    ):
        raise ConfigError(f"{context}: filename must be a plain file name, got {value!r}")
    return candidate


def _parse_model_files(raw: Any, *, context: str) -> dict[str, ModelFile]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{context}: files must be an object")
    files: dict[str, ModelFile] = {}
    for role, entry in raw.items():
        role_name = str(role)
        entry_context = f"{context}.files.{role_name}"
        if not isinstance(entry, dict):
            raise ConfigError(f"{entry_context} must be an object")
        filename = _validate_filename(
            _require_string(entry, "filename", context=entry_context),
            context=entry_context,
        )
        sha256 = _validate_sha256(
            _require_string(entry, "sha256", context=entry_context),
            context=entry_context,
        )
        files[role_name] = ModelFile(filename=filename, sha256=sha256)
    for required in ("target", "draft"):
        if required not in files:
            raise ConfigError(f"{context}: files must define a {required!r} entry")
    return files


def _parse_models(raw: Any) -> dict[str, ModelSet]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("versions.json: 'models' must be an object")
    models: dict[str, ModelSet] = {}
    for name, entry in raw.items():
        model_name = str(name)
        context = f"versions.json.models.{model_name}"
        if not isinstance(entry, dict):
            raise ConfigError(f"{context} must be an object")
        repository = _require_string(entry, "repository", context=context).strip("/")
        revision = _require_string(entry, "revision", context=context)
        files = _parse_model_files(entry.get("files"), context=context)
        models[model_name] = ModelSet(
            name=model_name,
            repository=repository,
            revision=revision,
            files=files,
        )
    return models


def _infer_archive_name(filename: str, *, context: str) -> str:
    lower = filename.lower()
    if lower.endswith(".zip"):
        return "zip"
    if lower.endswith(".tar.gz"):
        return "tar.gz"
    if lower.endswith(".tgz"):
        return "tgz"
    if lower.endswith(".tar.xz"):
        return "tar.xz"
    if lower.endswith(".txz"):
        return "txz"
    if lower.endswith(".tar"):
        return "tar"
    raise ConfigError(
        f"{context}: could not infer archive type from {filename!r}; set 'archive' explicitly"
    )


def _normalize_release_archive(value: str) -> str:
    normalized = value.strip().lower()
    aliases = {
        "zip": "zip",
        "tar": "tar",
        "tar.gz": "tar.gz",
        "tgz": "tgz",
        "tar.xz": "tar.xz",
        "txz": "txz",
        "tar.bz2": "tar.bz2",
    }
    if normalized not in aliases:
        raise ConfigError(f"unsupported release archive type {value!r}")
    return aliases[normalized]


def _split_platform_key(key: str) -> tuple[str | None, str | None]:
    normalized_key = key.strip().lower()
    platform = normalize_platform(normalized_key)
    if platform is not None:
        return platform, None
    for separator in ("-", "_", "/"):
        if separator in normalized_key:
            prefix, _, suffix = normalized_key.partition(separator)
            platform = normalize_platform(prefix)
            if platform is not None:
                arch = normalize_arch(suffix) if suffix else None
                return platform, arch
    return None, None


def _coerce_release_asset(
    raw: Any,
    *,
    context: str,
    default_platform: str | None = None,
    default_arch: str | None = None,
) -> ReleaseAsset:
    if not isinstance(raw, dict):
        raise ConfigError(f"{context} must be an object")
    raw_platform = raw.get("platform", default_platform)
    if not isinstance(raw_platform, str) or not raw_platform.strip():
        raise ConfigError(f"{context}: 'platform' must be a non-empty string")
    platform = normalize_platform(raw_platform)
    if platform is None:
        raise ConfigError(f"{context}: unsupported platform {raw_platform!r}")

    raw_arch = raw.get("arch", default_arch)
    if raw_arch is None or (isinstance(raw_arch, str) and raw_arch.strip() in {"", "*"}):
        arch = ""
    elif isinstance(raw_arch, str):
        normalized_arch = normalize_arch(raw_arch)
        arch = normalized_arch if normalized_arch is not None else ""
    else:
        raise ConfigError(f"{context}: 'arch' must be a string when present")

    url = _require_string(raw, "url", context=context)
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ConfigError(f"{context}: 'url' must be an http or https URL")

    raw_filename = raw.get("filename")
    if raw_filename is None:
        filename = PurePosixPath(parsed_url.path).name
    elif isinstance(raw_filename, str):
        filename = raw_filename
    else:
        raise ConfigError(f"{context}: 'filename' must be a string")
    filename = _validate_filename(filename, context=context)

    sha256 = _validate_sha256(
        _require_string(raw, "sha256", context=context),
        context=context,
    )

    raw_archive = raw.get("archive")
    if raw_archive is None:
        archive = _infer_archive_name(filename, context=context)
    elif isinstance(raw_archive, str):
        archive = _normalize_release_archive(raw_archive)
    else:
        raise ConfigError(f"{context}: 'archive' must be a string")

    return ReleaseAsset(
        platform=platform,
        arch=arch,
        filename=filename,
        url=url,
        sha256=sha256,
        archive=archive,
    )


def _iter_release_asset_specs(
    raw: Any,
) -> Iterator[tuple[Any, str | None, str | None]]:
    if isinstance(raw, list):
        for item in raw:
            yield item, None, None
        return
    if not isinstance(raw, dict):
        raise ConfigError("versions.json.releases.assets must be a list or object")
    for key, value in raw.items():
        key_name = str(key)
        if isinstance(value, list):
            default_platform, default_arch = _split_platform_key(key_name)
            for item in value:
                yield item, default_platform, default_arch
        elif isinstance(value, dict):
            if any(field in value for field in ("url", "sha256", "filename")):
                default_platform, default_arch = _split_platform_key(key_name)
                yield value, default_platform, default_arch
            else:
                default_platform, default_arch = _split_platform_key(key_name)
                for arch_key, arch_value in value.items():
                    if not isinstance(arch_value, dict):
                        raise ConfigError(
                            f"versions.json.releases.assets.{key_name}.{arch_key} must be an object"
                        )
                    arch = normalize_arch(str(arch_key)) if default_arch is None else default_arch
                    yield arch_value, default_platform, arch
        else:
            raise ConfigError(f"versions.json.releases.assets.{key_name} must be an object or list")


def _parse_releases(raw: Any) -> ReleaseManifest | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        tag: str | None = None
        raw_assets: Any = raw
    elif isinstance(raw, dict):
        tag = _optional_string(raw, "tag", context="versions.json.releases")
        raw_assets = raw.get("assets", [])
    else:
        raise ConfigError("versions.json: 'releases' must be an object or list")

    assets: list[ReleaseAsset] = []
    for index, (item, default_platform, default_arch) in enumerate(
        _iter_release_asset_specs(raw_assets)
    ):
        assets.append(
            _coerce_release_asset(
                item,
                context=f"versions.json.releases.assets[{index}]",
                default_platform=default_platform,
                default_arch=default_arch,
            )
        )
    return ReleaseManifest(tag=tag, assets=tuple(assets))


def load_versions_manifest(root: Path) -> VersionsManifest:
    """Load and validate ``versions.json``.

    Args:
        root: Repository root containing ``versions.json``.

    Returns:
        Parsed versions manifest.

    Raises:
        ConfigError: If the manifest is missing or malformed.
    """
    path = root / "versions.json"
    data = _read_json_object(path)
    schema_version = _require_schema_version(data, context="versions.json")

    llama_raw = data.get("llama_cpp")
    if not isinstance(llama_raw, dict):
        raise ConfigError("versions.json: 'llama_cpp' must be an object")
    llama_cpp = LlamaCppPin(
        repository=_require_string(llama_raw, "repository", context="versions.json.llama_cpp"),
        commit=_require_string(llama_raw, "commit", context="versions.json.llama_cpp"),
    )
    models = _parse_models(data.get("models"))
    releases = _parse_releases(data.get("releases"))
    return VersionsManifest(
        schema_version=schema_version,
        llama_cpp=llama_cpp,
        models=models,
        releases=releases,
    )


def _parse_patch_origin(raw: Any, *, context: str) -> PatchOrigin | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{context}: origin must be an object")
    return PatchOrigin(
        repository=_optional_string(raw, "repository", context=context),
        commit=_optional_string(raw, "commit", context=context),
    )


def load_patch_series(root: Path) -> PatchSeries:
    """Load and validate ``patches/series.json``.

    Args:
        root: Repository root containing ``patches/series.json``.

    Returns:
        Parsed patch series.

    Raises:
        ConfigError: If the manifest is missing or malformed.
    """
    path = root / "patches" / "series.json"
    data = _read_json_object(path)
    schema_version = _require_schema_version(data, context="patches/series.json")

    raw_patches = data.get("patches")
    if not isinstance(raw_patches, list):
        raise ConfigError("patches/series.json: 'patches' must be a list")

    patches: list[PatchEntry] = []
    for index, entry in enumerate(raw_patches):
        context = f"patches/series.json.patches[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{context} must be an object")
        relative = _require_string(entry, "path", context=context)
        pure = PurePosixPath(relative.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts:
            raise ConfigError(f"{context}: path must be relative to the repository root")
        sha256 = _validate_sha256(
            _require_string(entry, "sha256", context=context),
            context=context,
        )
        purpose = _optional_string(entry, "purpose", context=context)
        origin = _parse_patch_origin(entry.get("origin"), context=context)
        patches.append(
            PatchEntry(
                path=relative,
                sha256=sha256,
                purpose=purpose,
                origin=origin,
            )
        )
    return PatchSeries(schema_version=schema_version, patches=tuple(patches))


def match_prebuilt_asset(
    releases: ReleaseManifest | None,
    *,
    platform: str | None = None,
    arch: str | None = None,
) -> ReleaseAsset | None:
    """Select the prebuilt asset matching the current or supplied platform.

    Args:
        releases: Parsed releases manifest, if present.
        platform: Canonical platform override; defaults to the current platform.
        arch: Canonical architecture override; defaults to the current machine.

    Returns:
        Matching asset, preferring an exact architecture match over a wildcard.
    """
    if releases is None:
        return None
    target_platform = normalize_platform(platform) if platform is not None else current_platform()
    target_arch = normalize_arch(arch) if arch is not None else current_arch()
    wildcard_match: ReleaseAsset | None = None
    for asset in releases.assets:
        if asset.platform != target_platform:
            continue
        if asset.arch == target_arch:
            return asset
        if not asset.arch and wildcard_match is None:
            wildcard_match = asset
    return wildcard_match
