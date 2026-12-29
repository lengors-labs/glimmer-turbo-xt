"""Tests for the ordered patch series manifest."""

from __future__ import annotations

from pathlib import Path

from glimmer_turbo_xt.hashing import sha256_file
from glimmer_turbo_xt.manifests import load_patch_series
from glimmer_turbo_xt.patches import verify_patch_series

REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_PATCH = "patches/glimmer-turbo/glimmer-spec-tree-args.patch"


def test_patch_series_includes_verified_spec_tree_args_patch() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {item.path: item for item in series.patches}
    assert NEW_PATCH in entries

    entry = entries[NEW_PATCH]
    assert entry.sha256 == sha256_file(REPO_ROOT / NEW_PATCH)
    assert entry.purpose is not None
    assert "local glimmer-turbo-xt patch" in entry.purpose.lower()
    assert entry.origin is not None
    assert entry.origin.repository == "https://github.com/lengors-labs/glimmer-turbo-xt"
    assert entry.origin.commit is None

    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == [item.path for item in series.patches]
    verified_by_path = {patch.relative_path: patch for patch in verified}
    assert verified_by_path[NEW_PATCH].sha256 == entry.sha256


def test_spec_tree_args_patch_declares_the_new_flags() -> None:
    patch_text = (REPO_ROOT / NEW_PATCH).read_text(encoding="utf-8")
    assert '"--spec-tree-n"' in patch_text
    assert '"--spec-tree-grow"' in patch_text
    assert "common_draft_tree_parse_grow" in patch_text
    assert "common_speculative_apply_tree_params" in patch_text
