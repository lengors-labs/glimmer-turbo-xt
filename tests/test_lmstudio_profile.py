"""Tests for the LM Studio profile and its local JSON Schema mirror."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

from glimmer_turbo_xt.manifests import DEFAULT_MODEL_SET, load_versions_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "lmstudio" / "profile.json"
SCHEMA_PATH = REPO_ROOT / "lmstudio" / "profile.schema.json"

REQUIRED_OVERRIDES = {
    "--cache-type-k": "q8_0",
    "--cache-type-v": "q8_0",
    "--parallel": "1",
    "--ctx-size": "262144",
    "--batch-size": "1536",
    "--flash-attn": "on",
}

REQUIRED_ADDITIONAL_ARGS = [
    ["--spec-type", "draft-dflash"],
    ["--model-draft", "<absolute path to draft GGUF>"],
    ["--spec-draft-n-max", "15"],
    ["--spec-tree-n", "32"],
    ["--spec-tree-grow", "0.01,0.5,0.8,0.1"],
    ["--n-gpu-layers-draft", "999"],
]

FORBIDDEN_PROFILE_FIELDS = ("env", "replaceArgs", "extraArgs", "draftModel")

LM_STUDIO_OWNED_FLAGS = {
    "-m",
    "--model",
    "--host",
    "--port",
    "--api-key",
    "--api-key-file",
}

MMAP_OPTIONS = {"-lm", "--load-mode"}


def _load_json(path: Path) -> dict[str, Any]:
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _profile() -> dict[str, Any]:
    return _load_json(PROFILE_PATH)


def _validator() -> Validator:
    schema = _load_json(SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_profile_and_schema_files_exist() -> None:
    assert PROFILE_PATH.is_file()
    assert SCHEMA_PATH.is_file()


def test_profile_validates_against_local_schema() -> None:
    profile = _profile()
    validator = _validator()
    errors = list(validator.iter_errors(profile))
    assert errors == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schemaVersion", 2),
        ("env", {"SPEC_TREE_N": "16"}),
        ("replaceArgs", []),
        ("extraArgs", ["--foo"]),
        ("draftModel", "draft.gguf"),
    ],
)
def test_schema_rejects_invalid_top_level_fields(key: str, value: Any) -> None:
    profile = _profile()
    profile[key] = value
    assert not _validator().is_valid(profile)


def test_schema_rejects_invalid_nested_values() -> None:
    validator = _validator()
    base = _profile()

    uppercase_sha = copy.deepcopy(base)
    uppercase_sha["modelHints"]["sha256"] = uppercase_sha["modelHints"]["sha256"].upper()
    assert not validator.is_valid(uppercase_sha)

    short_sha = copy.deepcopy(base)
    short_sha["modelHints"]["sha256"] = "abc123"
    assert not validator.is_valid(short_sha)

    empty_arg_group = copy.deepcopy(base)
    empty_arg_group["lmstudioOverride"]["additionalArgs"] = [["--spec-type"], []]
    assert not validator.is_valid(empty_arg_group)

    non_string_override = copy.deepcopy(base)
    non_string_override["lmstudioOverride"]["overrides"]["--parallel"] = 1
    assert not validator.is_valid(non_string_override)

    missing_note = copy.deepcopy(base)
    del missing_note["lmstudioOverride"]["note"]
    assert not validator.is_valid(missing_note)

    empty_note = copy.deepcopy(base)
    empty_note["lmstudioOverride"]["note"] = ""
    assert not validator.is_valid(empty_note)

    wrong_setting_type = copy.deepcopy(base)
    wrong_setting_type["recommendedLoadSettings"]["flashAttention"] = "yes"
    assert not validator.is_valid(wrong_setting_type)


def test_profile_model_hints_match_versions_default_model_set() -> None:
    hints = _profile()["modelHints"]
    assert isinstance(hints, dict)
    versions = load_versions_manifest(REPO_ROOT)
    model_set = versions.models[DEFAULT_MODEL_SET]
    assert hints["filename"] == model_set.target.filename
    assert hints["draftFilename"] == model_set.draft.filename
    assert hints["sha256"] == model_set.target.sha256


def test_profile_override_preset_contract() -> None:
    override = _profile()["lmstudioOverride"]
    assert isinstance(override, dict)
    overrides = override["overrides"]
    assert isinstance(overrides, dict)
    for flag, expected in REQUIRED_OVERRIDES.items():
        assert overrides.get(flag) == expected
    assert override["additionalArgs"] == REQUIRED_ADDITIONAL_ARGS
    note = override["note"]
    assert isinstance(note, str)
    assert note.strip() != ""


def test_profile_has_no_forbidden_fields_or_lm_studio_owned_flags() -> None:
    profile = _profile()
    for field in FORBIDDEN_PROFILE_FIELDS:
        assert field not in profile

    override = profile["lmstudioOverride"]
    assert isinstance(override, dict)
    overrides = override["overrides"]
    assert isinstance(overrides, dict)
    assert LM_STUDIO_OWNED_FLAGS.isdisjoint(overrides)

    additional_args = override["additionalArgs"]
    assert isinstance(additional_args, list)
    for group in additional_args:
        assert isinstance(group, list)
        assert group
        assert group[0] not in LM_STUDIO_OWNED_FLAGS

    for flag in MMAP_OPTIONS:
        if flag in overrides:
            assert isinstance(overrides[flag], str)
            assert overrides[flag].lower() != "none"
        else:
            assert overrides.get(flag) is None
    for group in additional_args:
        assert isinstance(group, list)
        if group[0] in MMAP_OPTIONS:
            assert len(group) >= 2
            assert isinstance(group[1], str)
            assert group[1].lower() != "none"


def test_profile_recommended_load_settings() -> None:
    assert _profile()["recommendedLoadSettings"] == {
        "parallel": 1,
        "contextLength": 262144,
        "flashAttention": True,
        "kvUnified": True,
    }
