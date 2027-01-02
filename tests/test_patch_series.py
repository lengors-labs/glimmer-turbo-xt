"""Tests for the ordered patch series manifest."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from glimmer_turbo_xt.hashing import sha256_file
from glimmer_turbo_xt.manifests import load_patch_series, load_versions_manifest
from glimmer_turbo_xt.patches import verify_patch_series

REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_PATCH = "patches/glimmer-turbo/glimmer-spec-tree-args.patch"
SM89_PATCHES = [
    "patches/sm89/glimmer-v030-longctx.patch",
    "patches/sm89/glimmer-nothink-parser.patch",
    "patches/sm89/glimmer-v040-1m-concurrency-sm86.patch",
    "patches/sm89/glimmer-v041-compact-mask-guards.patch",
    "patches/sm89/glimmer-sm89-4090.patch",
    "patches/sm89/glimmer-opt2-4090.patch",
    "patches/sm89/glimmer-q4u-unsloth.patch",
    "patches/sm89/glimmer-opt3-prefill-4090.patch",
    "patches/sm89/glimmer-runtime-flags.patch",
]
RUNTIME_FLAGS_PATCH = "patches/sm89/glimmer-runtime-flags.patch"
WINDOWS_PATCH = "patches/windows/glimmer-windows-mmap.patch"
WINDOWS_PATCHES = [WINDOWS_PATCH]
GSQ_PATCHES = [
    "patches/gsq/glimmer-iq1m-mmq.patch",
    "patches/gsq/glimmer-iq-sm89-tuning.patch",
    "patches/gsq/glimmer-w16-prefill-fill.patch",
]
EXPECTED_PATCHES = [
    "patches/glimmer-turbo/glimmer-turbo.patch",
    "patches/glimmer-turbo/glimmer-w8-attn.patch",
    "patches/glimmer-turbo/glimmer-mask-free-attn.patch",
    "patches/glimmer-turbo/glimmer-chat-cache.patch",
    NEW_PATCH,
    *SM89_PATCHES,
    *WINDOWS_PATCHES,
    *GSQ_PATCHES,
]
PINNED_LLAMA_CPP_COMMIT = "e922afc6eaafefa3aafe1ef5a806643171b46841"
UPSTREAM_REPOSITORY = "https://github.com/NevermindNilas/glimmer-turbo"
UPSTREAM_COMMIT = "d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98"
LOCAL_REPOSITORY = "https://github.com/lengors-labs/glimmer-turbo-xt"
APATHETIC_REPOSITORY = "https://github.com/ApatheticMioz/glimmer-turbo-win"
APATHETIC_V030_COMMIT = "385d64bfa4605c51ccf90bac3214314465fc6e7e"
APATHETIC_NOTHINK_COMMIT = "fa8c71fd54c5833b0afe13af3a20e5df98ae17fc"
APATHETIC_V040_COMMIT = "59f69ad84397816b1b932f7d756305080c5b4f1f"
APATHETIC_V041_COMMIT = "b26003c4924ec573f81baf79c0a346ebad95e20d"
SHAN_MX_REPOSITORY = "https://github.com/shan-mx/glimmer-turbo-4090"
SHAN_MX_SM89_INTRO_COMMIT = "92334ba8514120624969b58f644aea8389cd9213"
SHAN_MX_SM89_COMMIT = "2f07608d776947fb14ed6dfea3a62c715f2f37ad"
SHAN_MX_OPT2_COMMIT = "8aec2b6576c722cf3105211bb72829ca58b9a14c"
SHAN_MX_Q4U_COMMIT = "7ffd54a96d6b1e6b7e730c85d6fe561ef0d517a0"
SHAN_MX_HEAD_COMMIT = "77aa2ca757e5f76edbc91a015b326fbed3ae46d0"
SM89_PATCH_ORIGINS = {
    "patches/sm89/glimmer-v030-longctx.patch": (APATHETIC_REPOSITORY, APATHETIC_V030_COMMIT),
    "patches/sm89/glimmer-nothink-parser.patch": (APATHETIC_REPOSITORY, APATHETIC_NOTHINK_COMMIT),
    "patches/sm89/glimmer-v040-1m-concurrency-sm86.patch": (
        APATHETIC_REPOSITORY,
        APATHETIC_V040_COMMIT,
    ),
    "patches/sm89/glimmer-v041-compact-mask-guards.patch": (
        APATHETIC_REPOSITORY,
        APATHETIC_V041_COMMIT,
    ),
    "patches/sm89/glimmer-sm89-4090.patch": (SHAN_MX_REPOSITORY, SHAN_MX_SM89_COMMIT),
    "patches/sm89/glimmer-opt2-4090.patch": (SHAN_MX_REPOSITORY, SHAN_MX_OPT2_COMMIT),
    "patches/sm89/glimmer-q4u-unsloth.patch": (SHAN_MX_REPOSITORY, SHAN_MX_Q4U_COMMIT),
    "patches/sm89/glimmer-opt3-prefill-4090.patch": (SHAN_MX_REPOSITORY, SHAN_MX_HEAD_COMMIT),
    RUNTIME_FLAGS_PATCH: (LOCAL_REPOSITORY, None),
}
WINDOWS_PATCH_ORIGINS = {
    WINDOWS_PATCH: (APATHETIC_REPOSITORY, APATHETIC_V030_COMMIT),
}


def test_patch_series_includes_verified_spec_tree_args_patch() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {item.path: item for item in series.patches}
    assert NEW_PATCH in entries

    entry = entries[NEW_PATCH]
    assert entry.sha256 == sha256_file(REPO_ROOT / NEW_PATCH)
    assert entry.purpose is not None
    assert "local glimmer-turbo-xt patch" in entry.purpose.lower()
    assert entry.origin is not None
    assert entry.origin.repository == LOCAL_REPOSITORY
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


def test_patch_series_manifest_is_complete_and_ordered() -> None:
    series = load_patch_series(REPO_ROOT)

    assert series.schema_version == 1
    assert [entry.path for entry in series.patches] == EXPECTED_PATCHES
    assert len({entry.path for entry in series.patches}) == len(EXPECTED_PATCHES)


def test_every_patch_file_matches_manifest_hash_and_origin() -> None:
    raw_versions = json.loads((REPO_ROOT / "versions.json").read_text(encoding="utf-8"))
    pinned = load_versions_manifest(REPO_ROOT)
    series = load_patch_series(REPO_ROOT)

    assert pinned.llama_cpp.commit == PINNED_LLAMA_CPP_COMMIT
    assert raw_versions["glimmer_turbo"]["repository"] == UPSTREAM_REPOSITORY
    assert raw_versions["glimmer_turbo"]["commit"] == UPSTREAM_COMMIT

    for entry in series.patches:
        patch_path = REPO_ROOT / entry.path
        assert patch_path.is_file()
        assert entry.sha256 == sha256_file(patch_path)
        assert entry.purpose is not None
        assert entry.purpose.strip()
        assert entry.origin is not None
        assert entry.origin.repository is not None
        assert entry.origin.repository != ""
        patch_text = patch_path.read_text(encoding="utf-8")
        assert patch_text.startswith("diff --git ")
        if entry.path == NEW_PATCH or entry.path in GSQ_PATCHES:
            assert entry.origin.repository == LOCAL_REPOSITORY
            assert entry.origin.commit is None
        elif entry.path in SM89_PATCH_ORIGINS or entry.path in WINDOWS_PATCH_ORIGINS:
            expected_repository, expected_commit = {
                **SM89_PATCH_ORIGINS,
                **WINDOWS_PATCH_ORIGINS,
            }[entry.path]
            assert entry.origin.repository == expected_repository
            assert entry.origin.commit == expected_commit
        else:
            assert entry.origin.repository == raw_versions["glimmer_turbo"]["repository"]
            assert entry.origin.commit == raw_versions["glimmer_turbo"]["commit"]

    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == EXPECTED_PATCHES
    assert [patch.sha256 for patch in verified] == [entry.sha256 for entry in series.patches]


def test_no_extra_patch_files_are_left_unreferenced() -> None:
    series = load_patch_series(REPO_ROOT)
    referenced = {entry.path for entry in series.patches}
    discovered = {
        path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "patches").rglob("*.patch")
    }

    assert discovered == referenced


def test_sm89_evaluation_patches_are_appended_in_order_with_origins() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {entry.path: entry for entry in series.patches}

    assert [entry.path for entry in series.patches][5 : 5 + len(SM89_PATCHES)] == SM89_PATCHES
    for path in SM89_PATCHES:
        entry = entries[path]
        assert entry.purpose is not None
        assert entry.purpose.strip()
        assert entry.origin is not None
        expected_repository, expected_commit = SM89_PATCH_ORIGINS[path]
        assert entry.origin.repository == expected_repository
        assert entry.origin.commit == expected_commit
        assert entry.sha256 == sha256_file(REPO_ROOT / path)


def test_windows_mmap_patch_is_appended_with_origin_and_limited_scope() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {entry.path: entry for entry in series.patches}
    assert [entry.path for entry in series.patches][
        -len(WINDOWS_PATCHES) - len(GSQ_PATCHES) : -len(GSQ_PATCHES)
    ] == WINDOWS_PATCHES

    entry = entries[WINDOWS_PATCH]
    assert entry.purpose is not None
    assert "mmap" in entry.purpose.lower()
    assert entry.origin is not None
    expected_repository, expected_commit = WINDOWS_PATCH_ORIGINS[WINDOWS_PATCH]
    assert entry.origin.repository == expected_repository
    assert entry.origin.commit == expected_commit
    assert entry.sha256 == sha256_file(REPO_ROOT / WINDOWS_PATCH)

    raw_series = json.loads((REPO_ROOT / "patches/series.json").read_text(encoding="utf-8"))
    raw_entry = next(item for item in raw_series["patches"] if item["path"] == WINDOWS_PATCH)
    assert raw_entry["may_conflict_with"] == ["src/llama-model.cpp"]

    patch_text = (REPO_ROOT / WINDOWS_PATCH).read_text(encoding="utf-8")
    files = [line[6:].strip() for line in patch_text.splitlines() if line.startswith("+++ b/")]
    assert files == ["src/llama-model.cpp"]
    assert len([line for line in patch_text.splitlines() if line.startswith("@@ ")]) == 3
    for marker in (
        "bool has_mapped_host_tensor = false;",
        "prefer_no_host_mapping = act_gpu_layers >= n_layer_all + 1",
        "for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; "
        "t = ggml_get_next_tensor(ctx, t))",
        "ctx_bytes <= 4ull*1024*1024*1024",
        "if (has_mapped_host_tensor) {",
        "ml.mappings.clear();",
        "releasing %zu mmap mappings, all tensors are in device buffers",
    ):
        assert marker in patch_text
    assert "type_k_swa" not in patch_text
    assert "create_memory" not in patch_text


def _added_text(*paths: str) -> str:
    chunks: list[str] = []
    for path in paths:
        chunks.extend(
            line[1:]
            for line in (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
    return "\n".join(chunks)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _added_code(*paths: str) -> str:
    """Added lines with // comments stripped and whitespace squashed."""
    chunks: list[str] = []
    for path in paths:
        chunks.extend(
            line[1:].split("//", 1)[0]
            for line in (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
    return _squash(" ".join(chunks))


def _slice(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def test_sm89_evaluation_patches_declare_runtime_toggles() -> None:
    patch_text = "\n".join((REPO_ROOT / path).read_text(encoding="utf-8") for path in SM89_PATCHES)
    expected_toggles = {
        "GLIMMER_LONGCTX",
        "GLIMMER_Q8_ATTN",
        "GLIMMER_Q8_W16",
        "GLIMMER_MASKFREE_SKIP",
        "GLIMMER_S1_ATTN",
        "GLIMMER_NOTHINK_PARSER",
        "GLIMMER_CONCURRENCY",
        "GLIMMER_SM89_U4",
        "GLIMMER_SM89_ATTN",
        "GLIMMER_U4_CS",
        "GLIMMER_U4_SWIGLU",
        "GLIMMER_U4_LORA",
        "GLIMMER_U4_SMALL",
        "GLIMMER_OPT2",
        "GLIMMER_DFLASH_CONV_Q",
        "GLIMMER_DFLASH_NORM_ROWS",
        "GLIMMER_DFLASH_PARTIAL_MAX",
        "GLIMMER_KV_PAD",
        "GGML_CUDA_GRAPH_EVICT_SEC",
        "GLIMMER_U4_S8",
        "GLIMMER_U4_P2",
        "LLAMA_Q4U_UNSLOTH",
    }
    missing = sorted(toggle for toggle in expected_toggles if toggle not in patch_text)
    assert not missing


def test_sm89_selector_checks_active_device_and_cs_toggle_covers_all_branches() -> None:
    code = _added_code("patches/sm89/glimmer-sm89-4090.patch")
    raw = _squash(_added_text("patches/sm89/glimmer-sm89-4090.patch"))

    sm89 = _slice(code, "static bool u4_sm89_enabled", "static u4_kernel<3> u4_select_sm89_p3")
    assert 'getenv("GLIMMER_SM89_U4")' in sm89
    # unset/empty defaults to on for an active sm_89; 0 disables; auto/nonzero enable
    assert "if (e == nullptr || !e[0]) { return 1; }" in sm89
    assert "return atoi(e) != 0 ? 1 : 0;" in sm89
    assert "if (mode == 0) { return false; }" in sm89
    assert "if (device < 0 || device >= info.device_count) { return false; }" in sm89
    assert "return dev.cc == GGML_CUDA_CC_ADA_LOVELACE && dev.nsm > 0;" in sm89

    selector = _slice(
        code,
        "static u4_kernel<3> u4_select_sm89_p3",
        "static u4_kernel<P> u4_select(const ggml_cuda_u4_plan & plan, const int device)",
    )
    assert 'u4_env_int("GLIMMER_U4_LORA", 2)' in selector
    assert 'u4_env_int("GLIMMER_U4_CS", 1)' in selector
    assert selector.count("if (use_cs) { switch (c) {") == 7
    assert selector.count("switch (c) {") == 14
    kernels = re.findall(r"u4_get_kernel<([^>]*)>\(\)", selector)
    assert len(kernels) == 68
    cs_kernels = [
        tuple(arg.strip() for arg in args.split(","))
        for args in kernels
        if len(args.split(",")) == 10
    ]
    non_cs_kernels = [
        tuple(arg.strip() for arg in args.split(","))
        for args in kernels
        if len(args.split(",")) != 10
    ]
    assert len(cs_kernels) == 34
    assert len(non_cs_kernels) == 34
    assert all(args[-2:] == ("false", "true") for args in cs_kernels)
    assert all(len(args) in (8, 9) for args in non_cs_kernels)
    assert (
        "GLIMMER_U4_CS=0 selects the matching non-.cs schedule in every branch (ncg==2,3,4)" in raw
    )
    assert "Evaluation default is on for active sm_89 devices" in raw
    assert "GLIMMER_SM89_U4=0 to disable" in raw
    assert "GLIMMER_SM89_U4=1 on an sm_89 device" not in raw
    assert "if (u4_sm89_enabled(device) && plan.ncol <= 32)" in code
    assert code.count('getenv("GLIMMER_SM89_ATTN")') == 2
    assert code.count("return e == nullptr || !e[0] || atoi(e) != 0;") == 2
    assert "measured default: on" in raw
    assert (
        "return u4_select_sm89_p3(plan.ncol, plan.swiglu, plan.lora_a != nullptr, total_tiles);"
        in code
    )
    assert "const auto & device_info = ggml_cuda_info();" in code
    assert (
        "const bool device_ok = ctx.device >= 0 && ctx.device < device_info.device_count;" in code
    )
    assert (
        "const int device_nsm = device_ok && "
        "device_info.devices[ctx.device].cc == GGML_CUDA_CC_ADA_LOVELACE ? "
        "device_info.devices[ctx.device].nsm : 0;"
    ) in code
    assert "int device = -1" in code
    assert "return e && e[0] ? atoi(e) : -1;" in code
    assert (
        "const int target = target_env >= 0 ? target_env : (use_device_nsm ? 8*nsm : 656);"
    ) in code
    assert "target_env > 0" not in code
    assert "explicit value (including 0) overrides it" in raw
    assert (
        "so_attn_chunks(const int n_rows, const int n_batches, const int attn_w, "
        "const int device_nsm = 0)"
    ) in code
    assert "so_s1_chunks(const int n_rows, const int n_batches, const int device_nsm = 0)" in code
    assert "so_attn_chunks(n_rows, n_batches, attn_w, device_nsm)" in code
    assert "so_s1_chunks(n_rows, n_batches, device_nsm)" in code
    assert code.count("so_attn_chunks(") == 2
    assert code.count("so_s1_chunks(") == 2


def test_sm89_longctx_and_v040_gate_q4_1_and_opt_in_features() -> None:
    longctx = _added_code("patches/sm89/glimmer-v030-longctx.patch")
    raw_longctx = (REPO_ROOT / "patches/sm89/glimmer-v030-longctx.patch").read_text(
        encoding="utf-8"
    )
    v040 = _added_code("patches/sm89/glimmer-v040-1m-concurrency-sm86.patch")
    raw_v040 = _squash(_added_text("patches/sm89/glimmer-v040-1m-concurrency-sm86.patch"))
    v041 = _added_code("patches/sm89/glimmer-v041-compact-mask-guards.patch")
    v041_raw = (REPO_ROOT / "patches/sm89/glimmer-v041-compact-mask-guards.patch").read_text(
        encoding="utf-8"
    )

    # The long-context port must not reintroduce the removed draft-tree history shortcut.
    assert "common/spec-tree.cpp" not in raw_longctx
    assert "set_history" not in raw_longctx

    q8 = _slice(longctx, "static bool so_device_is_sm89", "static bool so_q4_1_enabled")
    assert "static bool so_device_is_sm89(const int device)" in q8
    assert "return device >= 0 && device < info.device_count" in q8
    assert "info.devices[device].cc == GGML_CUDA_CC_ADA_LOVELACE;" in q8
    assert "so_q8_attn_enabled(const bool kq4, const int device)" in q8
    assert 'getenv("GLIMMER_Q8_ATTN")' in q8
    assert "if (!e || !e[0]) { return so_device_is_sm89(device); }" in q8
    assert 'if (strcmp(e, "auto") == 0) { return kq4 || so_device_is_sm89(device); }' in q8
    assert "return kq4;" not in q8
    assert "return false;" not in q8
    assert 'auto" enables on sm_89 or with Q4_1 KV' in raw_longctx
    assert "so_q8_attn_enabled(kq4, ctx.device)" in longctx
    assert "so_q8_attn_enabled(K->type == GGML_TYPE_Q4_1, ctx.device)" in longctx
    assert "so_q8_attn_enabled(kq4, ctx.device)" in v040

    w16_line = (
        'const bool w16_enabled = [] { const char * e = getenv("GLIMMER_Q8_W16"); '
        "return e != nullptr && e[0] && atoi(e) != 0; }();"
    )
    assert w16_line in longctx
    assert "GLIMMER_Q8_W16 defaults off; explicit nonzero enables W=16." in raw_longctx
    assert "return !e || atoi(e) != 0;" not in raw_longctx
    v040_patch_text = (REPO_ROOT / "patches/sm89/glimmer-v040-1m-concurrency-sm86.patch").read_text(
        encoding="utf-8"
    )
    assert (
        "GLIMMER_Q8_W16 defaults off on measured sm_89; explicit nonzero enables W=16." in raw_v040
    )
    old_w16_line = (
        'const bool w16_enabled = [] { const char * e = getenv("GLIMMER_Q8_W16"); '
        "return !e || atoi(e) != 0; }();"
    )
    assert old_w16_line not in v040_patch_text
    assert w16_line in v040_patch_text

    so_q4 = _slice(longctx, "static bool so_q4_1_enabled", "ggml_type type_k, type_v;")
    assert 'getenv("GLIMMER_LONGCTX")' in so_q4
    assert 'getenv("GLIMMER_CONCURRENCY")' in so_q4
    assert "q4 && !so_q4_1_enabled()" in longctx
    assert longctx.count("q4 && !so_q4_1_enabled()") == 2

    q4_kv = _slice(longctx, "static bool glimmer_q4_1_enabled", "(type_k() == GGML_TYPE_Q8_0")
    assert 'getenv("GLIMMER_LONGCTX")' in q4_kv
    assert 'getenv("GLIMMER_CONCURRENCY")' in q4_kv
    assert (
        "type_k() == GGML_TYPE_Q8_0 || (glimmer_q4_1_enabled() && type_k() == GGML_TYPE_Q4_1)"
    ) in longctx
    assert (
        "type_v() == GGML_TYPE_Q8_0 || (glimmer_q4_1_enabled() && type_v() == GGML_TYPE_Q4_1)"
    ) in longctx

    # v0.4.1 compact-mask guard: non-empty GPU layers, device-resident KV, and gated Q4_1 only.
    assert "if (layers.empty()) { return false; }" in v041
    assert "ggml_backend_buffer_is_host(layer.k->buffer)" in v041_raw
    assert "ggml_backend_buffer_is_host(layer.v->buffer)" in v041_raw
    assert "const bool q4_1_allowed = glimmer_q4_1_enabled();" in v041
    assert "q4_1_allowed && layer.k->type == GGML_TYPE_Q4_1" in v041
    assert "q4_1_allowed && layer.v->type == GGML_TYPE_Q4_1" in v041

    # v0.4.0 defaults: skip heuristic and S1 attention off, S8 strict parse off by default.
    skip = _slice(v040, "static int so_maskfree_skip_mode", "static bool so_w16_dbuf_enabled")
    assert 'getenv("GLIMMER_MASKFREE_SKIP")' in skip
    assert "return 0;" in skip
    s1 = _slice(v040, "static bool so_s1_attn_enabled", "static int so_s1_batch")
    assert 'getenv("GLIMMER_S1_ATTN")' in s1
    assert "return e != nullptr && atoi(e) != 0;" in s1
    assert "process-global __device__ scratch" in raw_v040
    assert "single serialized CUDA context/stream" in raw_v040
    assert v040.count("static thread_local") >= 3
    assert "if (cgraph != s1_last_cg || i <= s1_last_i)" in v040
    assert "s1_prep_done[0] = s1_prep_done[1] = false;" in v040

    s8 = _slice(v040, "static int u4_s8_threshold", "static bool u4_s8_enabled_for")
    assert 'getenv("GLIMMER_U4_S8")' in s8
    assert "if (e == nullptr || !e[0]) { return INT_MAX; }" in s8
    assert 'if (strcmp(e, "1") == 0 || strcmp(e, "auto") == 0) { return 64; }' in s8
    assert 'if (strcmp(e, "2") == 0) { return 32; }' in s8
    assert 'if (strcmp(e, "3") == 0) { return 16; }' in s8
    assert "return INT_MAX; }();" in s8
    assert "atoi" not in s8

    ncg8 = _slice(v040, "static int u4_ncg8_force", "static int u4_s8_threshold")
    assert 'getenv("GLIMMER_U4_NCG8")' in ncg8
    assert 'if (strcmp(e, "auto") == 0 || strcmp(e, "1") == 0) { return 1; }' in ncg8
    assert 'if (strcmp(e, "2") == 0) { return 2; }' in ncg8
    assert "return 0; }();" in ncg8
    assert "atoi" not in ncg8

    s8_ncg = _slice(v040, "static int u4_s8_ncg_pref", "static int u4_s8_ncg(const int ncol)")
    assert 'getenv("GLIMMER_U4_S8_NCG")' in s8_ncg
    assert (
        'if (e == nullptr || !e[0] || strcmp(e, "0") == 0 || strcmp(e, "auto") == 0) { return 0; }'
        in s8_ncg
    )
    assert 'if (strcmp(e, "4") == 0) { return 4; }' in s8_ncg
    assert 'if (strcmp(e, "8") == 0) { return 8; }' in s8_ncg
    assert "return 0; }();" in s8_ncg
    assert "atoi" not in s8_ncg

    assert "loses its draft KV/state" in v040
    assert "resume speculation until a new prompt" in v040
    assert "pending drafts still verify" in v040


def test_opt2_overrides_are_gated_parsed_strictly_and_clamped() -> None:
    code = _added_code("patches/sm89/glimmer-opt2-4090.patch")
    raw = _squash(_added_text("patches/sm89/glimmer-opt2-4090.patch"))

    partial = _slice(code, "static const int64_t partial_max_tokens", "const bool partial =")
    assert 'getenv("GLIMMER_OPT2")' in partial
    assert "const bool opt2 = o != nullptr && atoi(o) != 0;" in partial
    assert "if (!opt2) { return (int64_t) 16; }" in partial
    assert 'getenv("GLIMMER_DFLASH_PARTIAL_MAX")' in partial
    assert "if (e == nullptr || !e[0]) { return (int64_t) 64; }" in partial
    assert "const long v = strtol(e, &end, 10);" in partial
    assert "if (end == e || *end != '\\0' || errno == ERANGE) { return (int64_t) 64; }" in partial
    assert "if (v < 0) { return (int64_t) 0; }" in partial
    assert "if (v > 64) { return (int64_t) 64; }" in partial

    norm = _slice(code, "static const int64_t max_rows", "const ggml_tensor * w = n % 64")
    assert 'getenv("GLIMMER_OPT2")' in norm
    assert "if (!opt2) { return (int64_t) 16; }" in norm
    assert 'getenv("GLIMMER_DFLASH_NORM_ROWS")' in norm
    assert "if (e == nullptr || !e[0]) { return (int64_t) 64; }" in norm
    assert "if (v < 16) { return (int64_t) 16; }" in norm
    assert "if (v > 64) { return (int64_t) 64; }" in norm

    kv_pad = _slice(code, "static uint32_t glimmer_kv_pad", "const uint32_t n_pad = glimmer_kv_pad")
    assert "static const bool opt2 = glimmer_opt2_enabled();" in kv_pad
    assert "if (!opt2) {" in kv_pad
    assert "return (ggml_loopopt() & 16) && used > 4096 ? 512u : 256u;" in kv_pad
    assert 'getenv("GLIMMER_KV_PAD")' in kv_pad
    assert "if (e == nullptr || !e[0]) { return 1; }" in kv_pad
    assert "const long v = strtol(e, &end, 10);" in kv_pad
    assert "if (v <= 0) { return 0; }" in kv_pad
    assert "if (v < 256) { return 1; }" in kv_pad
    assert "if (v > 65536) { return 65536; }" in kv_pad
    assert "const uint32_t n_pad = glimmer_kv_pad(cells.used_max_p1(), cells.size());" in code
    assert (
        "const uint32_t n_pad_cur = glimmer_opt2_enabled() ? "
        "glimmer_kv_pad(n_max, get_size()) : 256u;"
    ) in code
    assert "get_n_kv_rows keeps its fixed 256 padding" in raw
    assert "DFlash2 fused conv+norm path from <=16 to <=64 rows" in raw
    assert "standalone BF16 norm/matmul stays <=16" in raw
    assert "64 with GLIMMER_OPT2=1" in raw
    assert "quantized conv_proj type" in raw

    evict = _slice(code, "static const int64_t evict_us", "if (!cuda_graphs.empty()")
    assert 'getenv("GLIMMER_OPT2")' in evict
    assert "if (!opt2) { return (int64_t) 10 * 1'000'000; }" in evict
    assert 'getenv("GGML_CUDA_GRAPH_EVICT_SEC")' in evict
    assert "int64_t sec = 600;" in evict
    assert "const long v = strtol(e, &end, 10);" in evict
    assert "if (end != e && *end == '\\0' && errno != ERANGE)" in evict
    assert "if (v < 5) { sec = 5; }" in evict
    assert "else if (v > 86400) { sec = 86400; }" in evict

    conv_q = _slice(code, "static ggml_type dflash_conv_quant_type", "const ggml_type conv_qt")
    assert 'getenv("GLIMMER_DFLASH_CONV_Q")' in conv_q
    assert (
        'if (!env || !env[0] || strcmp(env, "0") == 0 || strcmp(env, "bf16") == 0 || '
        'strcmp(env, "off") == 0) { return GGML_TYPE_BF16; }'
    ) in conv_q
    assert "return GGML_TYPE_BF16; }();" in conv_q
    assert "only honored with opt2 on" in raw.lower()


def test_opt3_prefill_paths_guard_active_sm89_device() -> None:
    code = _added_code("patches/sm89/glimmer-opt3-prefill-4090.patch")
    raw = _squash(_added_text("patches/sm89/glimmer-opt3-prefill-4090.patch"))

    assert "#include <cerrno>" in code
    p2 = _slice(code, "static int u4_p2_min_ncol", "static bool u4_p2_chain_enabled")
    assert 'getenv("GLIMMER_U4_P2")' in p2
    assert "if (e == nullptr || !e[0]) { return 65; }" in p2
    assert 'if (strcmp(e, "0") == 0) { return INT_MAX; }' in p2
    assert 'if (strcmp(e, "auto") == 0 || strcmp(e, "1") == 0) { return 65; }' in p2
    assert 'if (strcmp(e, "2") == 0) { return 64; }' in p2
    assert "if (e[0] < '3' || e[0] > '9')" not in p2
    assert "if (e[0] == '0') { return INT_MAX; }" in p2
    assert "for (const char * p = e; *p; ++p)" in p2
    assert "if (*p < '0' || *p > '9') { return INT_MAX; }" in p2
    assert "const long v = strtol(e, &end, 10);" in p2
    assert (
        "if (end == e || *end != '\\0' || errno == ERANGE || v <= 2 || v > INT_MAX) "
        "{ return INT_MAX; }"
    ) in p2
    assert "atoi" not in p2
    assert 'unset/empty defaults to "auto" on active sm_89' in raw
    assert "measured default: auto on active sm_89" in raw
    assert "values >2 must be positive decimals" in raw
    assert "leading-zero, signed, suffixed, nonnumeric and overflowing values stay off" in raw

    guard = _slice(code, "static bool u4_p2_device_ok", "static bool u4_p2_wants")
    assert "if (device < 0 || device >= info.device_count) { return false; }" in guard
    assert "return info.devices[device].cc == GGML_CUDA_CC_ADA_LOVELACE;" in guard
    assert "bool ggml_cuda_u4_p2_wants(const ggml_cuda_u4_plan & plan, const int device)" in code
    assert "plan.ncol >= u4_p2_min_ncol() && u4_p2_device_ok(device)" in code
    assert (
        "static bool u4_p2_wants(const ggml_cuda_u4_plan & plan, "
        "const ggml_cuda_u4_source * source, const int device)"
    ) in code
    assert "return source == nullptr && ggml_cuda_u4_p2_wants(plan, device);" in code
    assert (
        "u4_p2_match_ffn_down(const ggml_cgraph * cgraph, "
        "const ggml_cuda_u4_plan & plan_sw, ggml_cuda_u4_plan & plan_down, const int device)"
    ) in code
    assert "ggml_cuda_u4_p2_wants(plan_down, device)" in code
    assert "u4_p2_match_ffn_down(cgraph, plan, plan_down, ctx.device)" in code
    assert code.count("u4_p2_wants(plan, source, ctx.device)") == 2
    assert "const int device)" in code
    assert "ggml_cuda_u4_p2_wants(plan, device)" in code
    assert "ggml_cuda_u4_p2_wants(plan, ctx.device)" in code
    assert "so_plan_weights(cgraph, m.last, m.out, plan, ctx.device)" in code


def test_runtime_flags_patch_maps_cli_flags_to_environment_toggles() -> None:
    path = RUNTIME_FLAGS_PATCH
    patch_text = (REPO_ROOT / path).read_text(encoding="utf-8")
    code = _added_code(path)
    raw = _squash(_added_text(path))

    files = [line[6:].strip() for line in patch_text.splitlines() if line.startswith("+++ b/")]
    assert files == ["common/arg.cpp"]
    assert "#include <cstdlib>" not in patch_text
    assert "_putenv_s" not in code
    assert "setenv" not in code
    assert "glimmer_setenv" not in code
    assert "#ifdef _WIN32" not in patch_text
    assert "common_set_env(" in code

    option_names = (
        "--glimmer-u4-p2",
        "--glimmer-q8-attn",
        "--glimmer-q8-w16",
        "--glimmer-sm89-u4",
        "--glimmer-sm89-attn",
        "--glimmer-longctx",
        "--glimmer-kv-mode",
    )
    for option in option_names:
        assert f'"{option}"' in code
        assert code.count(f'"{option}"') == 1

    assert "LM Studio 0.4.24+" in raw
    assert "per-model" in raw
    assert "app-wide fallback" in raw
    assert "CLI flags accept words" in raw
    assert "environment variables use numeric 0/1" in raw
    assert "before model/context init" in raw
    assert "in-process repeated parsing/preset maps/static caching unsupported" in raw
    assert "CLI: auto/on/off/N" in raw
    assert "env GLIMMER_U4_P2: auto/0/1/N" in raw
    assert "auto enables on sm_89 or with Q4_1 KV" in raw

    assert 'common_set_env("GLIMMER_U4_P2", "auto");' in code
    assert 'common_set_env("GLIMMER_U4_P2", "0");' in code
    assert 'common_set_env("GLIMMER_U4_P2", value);' in code
    for environment, values in (
        ("GLIMMER_Q8_ATTN", ("auto", "1", "0")),
        ("GLIMMER_Q8_W16", ("1", "0")),
        ("GLIMMER_SM89_U4", ("auto", "1", "0")),
        ("GLIMMER_SM89_ATTN", ("1", "0")),
        ("GLIMMER_LONGCTX", ("1", "0")),
    ):
        for value in values:
            assert f'common_set_env("{environment}", "{value}");' in code

    # Strict positive-decimal parsing for --glimmer-u4-p2 N.
    assert "value[0] < '1' || value[0] > '9'" in code
    assert "c < '0' || c > '9'" in code
    assert "n = n * 10 + (c - '0');" in code
    assert "if (n > INT_MAX)" in code
    assert 'throw std::invalid_argument("invalid value");' in code
    assert code.count('throw std::invalid_argument("invalid value");') == 9

    # --glimmer-kv-mode longctx sets env + cache type params; default only sets mode 0.
    assert 'value == "longctx"' in code
    assert 'value == "default"' in code
    assert "params.cache_type_k = GGML_TYPE_Q4_1;" in code
    assert "params.cache_type_v = GGML_TYPE_Q4_1;" in code
    assert "params.cache_type_k_swa = GGML_TYPE_Q8_0;" in code
    assert "params.cache_type_v_swa = GGML_TYPE_Q8_0;" in code
    assert "explicit later" in raw.lower()
    kv_mode = code[code.index('{"--glimmer-kv-mode"}') :]
    assert 'if (value == "default") { common_set_env("GLIMMER_LONGCTX", "0"); } else' in kv_mode
    default_branch = kv_mode[kv_mode.index('value == "default"') :]
    assert "GGML_TYPE" not in default_branch

    series = load_patch_series(REPO_ROOT)
    entry = {item.path: item for item in series.patches}[path]
    assert entry.origin is not None
    assert entry.origin.repository == LOCAL_REPOSITORY
    assert entry.origin.commit is None
    assert entry.purpose is not None
    assert "local" in entry.purpose.lower()
    assert entry.sha256 == sha256_file(REPO_ROOT / path)


def test_nothink_and_q4u_toggles_are_default_off() -> None:
    nothink = _added_code("patches/sm89/glimmer-nothink-parser.patch")
    assert 'getenv("GLIMMER_NOTHINK_PARSER")' in nothink
    assert (
        "const bool no_think_enabled = [] { const char * e = "
        'getenv("GLIMMER_NOTHINK_PARSER"); return e != nullptr && atoi(e) != 0; }();'
    ) in nothink
    assert 'no_think_gen = "<|start|>assistant to=user<|message|>"' in nothink
    assert (
        "prompt_str.compare(prompt_str.size() - no_think_gen.size(), "
        "no_think_gen.size(), no_think_gen) == 0"
    ) in nothink

    q4u = _added_code("patches/sm89/glimmer-q4u-unsloth.patch")
    helper = _slice(q4u, "static inline bool q4u_unsloth_enabled", "const uint8_t * s = data")
    assert 'getenv("LLAMA_Q4U_UNSLOTH")' in helper
    assert "return e != nullptr && atoi(e) != 0;" in helper
    assert "if (sc != 1 && !q4u_unsloth_enabled()) { ok = false; }" in q4u


def test_evaluation_toggle_documentation_and_notice_credit_ported_sources() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "RTX 4090" in readme
    documented_toggles = {
        "GLIMMER_SM89_U4",
        "GLIMMER_SM89_ATTN",
        "GLIMMER_U4_CS",
        "GLIMMER_U4_SWIGLU",
        "GLIMMER_U4_LORA",
        "GLIMMER_U4_SMALL",
        "GLIMMER_SM86_CHUNKS",
        "GLIMMER_SM86_PREFILL_CHUNKS",
        "GLIMMER_S1_CHUNKS",
        "GLIMMER_S1_TARGET",
        "SPEC_TREE_GROW",
        "GLIMMER_LONGCTX",
        "GLIMMER_Q8_ATTN",
        "GLIMMER_Q8_W16",
        "GLIMMER_Q8_W16_MIN_ROWS",
        "GLIMMER_W16_DBUF",
        "GLIMMER_W16_PREFILL_FILL",
        "GLIMMER_IQ1M_MMQ",
        "GLIMMER_IQ_TUNING",
        "GLIMMER_MASKFREE_SKIP",
        "GLIMMER_S1_ATTN",
        "GLIMMER_S1_BATCH",
        "GLIMMER_CONCURRENCY",
        "GLIMMER_DRAFT_NP",
        "GLIMMER_SPEC_BUSY_MAX",
        "GLIMMER_NOTHINK_PARSER",
        "GLIMMER_OPT2",
        "GLIMMER_DFLASH_NORM_ROWS",
        "GLIMMER_DFLASH_PARTIAL_MAX",
        "GLIMMER_KV_PAD",
        "GGML_CUDA_GRAPH_EVICT_SEC",
        "GLIMMER_DFLASH_CONV_Q",
        "GLIMMER_U4_S8",
        "GLIMMER_U4_S8_NCG",
        "GLIMMER_U4_NCG8",
        "GLIMMER_U4_P2",
        "GLIMMER_U4_P2_CHAIN",
        "LLAMA_Q4U_UNSLOTH",
    }
    missing_docs = sorted(toggle for toggle in documented_toggles if toggle not in readme)
    assert not missing_docs
    assert "All added optimizations are opt-in" not in readme
    assert "no measured RTX 4090 tuning results are claimed" not in readme
    assert "Non-lossy opt-2 bundle" not in readme
    assert "20.67" not in readme
    assert "`auto` follows Q4_1 KV" not in readme
    for flag in (
        "--glimmer-u4-p2",
        "--glimmer-q8-attn",
        "--glimmer-q8-w16",
        "--glimmer-sm89-u4",
        "--glimmer-sm89-attn",
        "--glimmer-longctx",
        "--glimmer-kv-mode",
    ):
        assert flag in readme
    for snippet in (
        "--stock",
        "patched-only flags",
        "`--spec-tree-n`/`--spec-tree-grow`",
        "On an **active sm_89 device**",
        "measured `comb-final-stack`",
        "`GLIMMER_U4_P2` on (`auto`, >64 columns)",
        "`GLIMMER_Q8_W16` off",
        "`GLIMMER_SM89_ATTN` on",
        "`GLIMMER_SM89_U4` on",
        "Non-sm89 devices",
        "keep the previous behavior until #10",
        "`GLIMMER_LONGCTX` and Q4_1 KV remain opt-in",
        "LM Studio 0.4.24+",
        "overrideParameters",
        "no per-model",
        "environment-variable",
        "mechanism in LM Studio",
        "requires the patched server (stock rejects it)",
        "CLI flags accept words",
        "environment variables accept",
        "numeric `0`/`1`",
        "not `on`/`off`",
        "apply per llama-server process before",
        "one server process per model",
        "in-process repeated parsing, preset maps, and static caching are",
        "`auto` enables on active sm_89 or with Q4_1 KV",
        "explicit `0` yields 1 chunk",
        "llama-server",
        "llama-cli",
        "llama-perplexity",
        "all `--glimmer-*` flags including `--glimmer-kv-mode`",
        "locally measured, unverified",
        "evaluation build `a293a6f`",
        "Raw JSON remains untracked",
        "`bench/results/`",
        "loses its draft KV/state and does not resume speculation until a new prompt",
        "DFlash2 conv+norm fusion up to 64 rows (standalone BF16 matmul/norm remains <=16)",
        "partial LM-head up to 64 tokens (approximate draft-logits path; "
        "target verification remains exact)",
        "Opt-2 bundle without lossy weight/activation quantization",
        "with OPT2 on: empty/invalid -> heuristic; <=0 -> off/baseline; 1..255 -> heuristic; "
        "256..65536 -> fixed padding rounded up; >65536 clamped to 65536 then rounded; "
        "without OPT2 ignored",
        "process-global `__device__` scratch",
        "single serialized CUDA context/stream",
        "Only active on an sm_89 active device",
        "requires `GLIMMER_LONGCTX=1` or `GLIMMER_CONCURRENCY=1`",
        "Overrides below require `GLIMMER_OPT2=1`",
        "small-column (`ncol <= 32`)",
        "removed; the baseline full-prefix history compare is kept",
        "patches/windows/glimmer-windows-mmap.patch",
        "patches/gsq/glimmer-w16-prefill-fill.patch",
        "patches/gsq/glimmer-iq1m-mmq.patch",
        "patches/gsq/glimmer-iq-sm89-tuning.patch",
        "-DLLAMA_OPENSSL=OFF",
        "HTTPS/TLS features",
        "HTTP/local use is unaffected",
        "<CUDA_HOME>/bin/x64",
        "portable AVX2 flags",
        "GGML_AVX=ON",
        "GGML_AVX2=ON",
        "not yet validated",
        "Manual Windows validation checklist",
        "uv run glimmer-turbo-xt --from-source",
        r"dist\llama-server.exe --version",
        r"dist\llama-server.exe --list-devices",
        "--load-mode mmap",
        "--spec-type draft-dflash",
        "Q4_U",
        "WorkingSet",
        "ApatheticMioz/glimmer-turbo-win",
    ):
        assert snippet in readme
    assert "Native Windows 11 builds are supported" not in readme
    assert "Windows mmap/WorkingSet piece (#9)" not in readme

    for value in (
        "4183",
        "5804",
        "5807",
        "3365",
        "4452",
        "2651",
        "3377",
        "2921",
        "3774",
        "3765",
        "21.68",
        "20.52",
        "20.57",
        "20186",
        "19938",
        "19344",
        "3.0561",
        "0.10166",
        "3.0602",
        "0.10192",
        "2.7155",
        "0.04632",
        "2.7177",
        "2.7194",
        "3.5856",
        "3.5866",
        "3.5860",
        "0.06852",
        "Windows 11",
        "24,564",
        "621.47",
        "CUDA 13.5",
        "MSVC 19.52",
        "e922afc6",
        "d5837e4",
    ):
        assert value in readme

    notice = (REPO_ROOT / "NOTICE.md").read_text(encoding="utf-8")
    assert "shan-mx/glimmer-turbo-4090" in notice
    assert "ApatheticMioz/glimmer-turbo-win" in notice
    assert "lengors-labs/glimmer-turbo-xt" in notice
    assert "adapted local ports" in notice
    assert "glimmer-runtime-flags.patch" in notice
    assert "measured defaults" in notice
    assert "default-off runtime switches" not in notice
    assert "unverified" in notice
    assert "all runtime toggles are available via environment variables" in notice
    assert "primary sm_89 tuning and KV-mode overrides also have CLI flags" in notice
    assert "not every experimental" in notice
    assert "toggle has a CLI flag" in notice
    assert "patches/windows/glimmer-windows-mmap.patch" in notice
    assert "adapted **directly** from the" in notice
    assert "Windows mmap/WorkingSet reduction hunk" in notice
    assert "adapted local ports of the ApatheticMioz patches vendored" in notice
    assert "not via `shan-mx/glimmer-turbo-4090`" in notice
    assert "-DLLAMA_OPENSSL=OFF" in notice
    assert "HTTPS/TLS features" in notice
    assert "bin/x64" in notice
    assert "mmap/WorkingSet piece (#9)" not in notice
    assert "v0.4.1 Windows build fixes" not in notice
    for commit in (
        APATHETIC_V030_COMMIT,
        APATHETIC_NOTHINK_COMMIT,
        APATHETIC_V040_COMMIT,
        APATHETIC_V041_COMMIT,
        SHAN_MX_SM89_INTRO_COMMIT,
        SHAN_MX_SM89_COMMIT,
        SHAN_MX_OPT2_COMMIT,
        SHAN_MX_Q4U_COMMIT,
        SHAN_MX_HEAD_COMMIT,
        UPSTREAM_COMMIT,
        PINNED_LLAMA_CPP_COMMIT,
    ):
        assert commit in notice
    for path in (*SM89_PATCHES, *WINDOWS_PATCHES):
        assert path in notice


def test_gsq_rco_iq3_xxs_documentation_and_notice_attribution() -> None:
    manifest = load_versions_manifest(REPO_ROOT)
    gsq = manifest.models["muse-glimmer-1.5-gsq-rco-iq3-xxs"]
    assert gsq.mmproj is not None

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("## Model sets")
    next_heading = readme.index("\n## ", start + 1)
    section = readme[start:next_heading]
    for role in ("target", "draft", "mmproj"):
        spec = getattr(gsq, role)
        assert spec is not None
        assert spec.filename in section
        assert spec.sha256 in section
    for value in (
        "muse-glimmer-1.5-gsq-rco-iq3-xxs",
        gsq.repository,
        gsq.revision,
        "12,627,774,976",
        "1,883,988,992",
        "2,055,298,080",
        "16.57 GB",
        "~34 GB",
        "muse-glimmer-1.5-int4",
        "Apache-2.0",
        "Usage policy",
        "61/313",
        "IQ4_XS",
        "non-uniform",
        "LLAMA_Q4U_UNSLOTH",
        "~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k",
        "~5.8k/4.45k/3.38k",
        "further optimization is required",
        "evaluation plan",
        "gsq-stock",
        "gsq-patched",
        "512/4096/16384",
        "llama-perplexity",
    ):
        assert value.lower() in section.lower()
    for snippet in (
        "IQ1_M",
        "MMQ",
        "SM89",
        "GLIMMER_IQ_TUNING",
        "GLIMMER_W16_PREFILL_FILL",
        "W16 prefill",
        "--model muse-glimmer-1.5-gsq-rco-iq3-xxs --with-mmproj --run",
        "--model muse-glimmer-1.5-int4",
    ):
        assert snippet.lower() in section.lower()

    notice = (REPO_ROOT / "NOTICE.md").read_text(encoding="utf-8")
    for role in ("target", "draft", "mmproj"):
        spec = getattr(gsq, role)
        assert spec is not None
        assert spec.filename in notice
    for snippet in (
        "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
        gsq.revision,
        "2604.18556",
        "2605.00649",
        "IST-DASLab/GSQ",
        "IST-DASLab/RCO",
        "Apache-2.0",
        "usage policy",
        "No model weights are included",
        "DASLab",
        "IST-DASLab",
    ):
        assert snippet.lower() in notice.lower()


def test_gsq_patches_are_appended_with_local_origins_and_hashes() -> None:
    series = load_patch_series(REPO_ROOT)
    entries = {entry.path: entry for entry in series.patches}
    assert len(series.patches) == 18
    assert len(GSQ_PATCHES) == 3
    assert [entry.path for entry in series.patches][-len(GSQ_PATCHES) :] == GSQ_PATCHES
    for path in GSQ_PATCHES:
        entry = entries[path]
        assert entry.purpose is not None
        assert "default off" in entry.purpose.lower()
        assert entry.origin is not None
        assert entry.origin.repository == LOCAL_REPOSITORY
        assert entry.origin.commit is None
        assert entry.sha256 == sha256_file(REPO_ROOT / path)
        assert (REPO_ROOT / path).read_text(encoding="utf-8").startswith("diff --git ")
        raw_series = json.loads((REPO_ROOT / "patches/series.json").read_text(encoding="utf-8"))
        raw_entry = next(item for item in raw_series["patches"] if item["path"] == path)
        assert raw_entry["may_conflict_with"]
        assert all(
            item.startswith(("ggml/", "src/", "tests/")) for item in raw_entry["may_conflict_with"]
        )

    fill_path = "patches/gsq/glimmer-w16-prefill-fill.patch"
    fill_entry = entries[fill_path]
    assert fill_entry.purpose is not None
    assert "GLIMMER_W16_PREFILL_FILL=1" in fill_entry.purpose
    assert "default off" in fill_entry.purpose.lower()
    assert "so_attn_chunks" in fill_entry.purpose
    assert "patches/sm89/glimmer-sm89-4090.patch" in fill_entry.purpose
    assert "only affects W16 prefill n_rows>=256" in fill_entry.purpose
    assert "__syncwarp()" in fill_entry.purpose
    assert "so_attn_q8blk_w16_impl" in fill_entry.purpose
    assert "no W4/W8 change" in fill_entry.purpose
    raw_series = json.loads((REPO_ROOT / "patches/series.json").read_text(encoding="utf-8"))
    raw_entry = next(item for item in raw_series["patches"] if item["path"] == fill_path)
    assert raw_entry["may_conflict_with"] == ["ggml/src/ggml-cuda/smallops-fattn.cuh"]


def test_gsq_patches_declare_default_off_runtime_toggles_and_scope() -> None:
    patch_text = "\n".join((REPO_ROOT / path).read_text(encoding="utf-8") for path in GSQ_PATCHES)
    expected_toggles = {
        "GLIMMER_IQ1M_MMQ",
        "GLIMMER_IQ_TUNING",
        "GLIMMER_W16_PREFILL_FILL",
    }
    missing = sorted(toggle for toggle in expected_toggles if toggle not in patch_text)
    assert not missing
    assert patch_text.count("getenv(") >= 4
    assert patch_text.count('getenv("GLIMMER_IQ1M_MMQ")') == 1
    assert patch_text.count('getenv("GLIMMER_IQ_TUNING")') == 1
    assert patch_text.count('getenv("GLIMMER_W16_PREFILL_FILL")') == 1
    assert "default off" in patch_text.lower()
    assert "PR #36331" in patch_text
    assert "PR #36354" in patch_text
    assert "PR #304" in patch_text

    iq1m = _added_code("patches/gsq/glimmer-iq1m-mmq.patch")
    assert "GGML_TYPE_IQ1_M" in iq1m
    assert "mul_mat_q_case<GGML_TYPE_IQ1_M" in iq1m
    assert "ggml_cuda_iq1m_mmq_enabled" in iq1m
    assert "MMQ_Q8_1_DS_LAYOUT_D4" in patch_text
    assert "ggml_cuda_mmq_load_tiles_iq1_m" in iq1m
    assert "ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a" in iq1m
    assert "ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma" in iq1m
    assert "mmq-instance-iq1_m.cu" in patch_text
    assert "DECL_MMQ_CASE(GGML_TYPE_IQ1_M);" in patch_text
    assert '"GGML_TYPE_IQ1_S", "GGML_TYPE_IQ1_M"' in patch_text
    assert "iq1s_grid_gpu nibbles are {0, 1, 2}" in patch_text
    assert "8*nibble - 7" in patch_text
    assert "8*nibble - 9" in patch_text
    assert "open source but you must link" not in iq1m.lower()

    iq = _added_code("patches/gsq/glimmer-iq-sm89-tuning.patch")
    assert 'getenv("GLIMMER_IQ_TUNING")' in iq
    assert "cc != GGML_CUDA_CC_ADA_LOVELACE" in iq
    for type_name in (
        "GGML_TYPE_IQ2_XXS",
        "GGML_TYPE_IQ2_XS",
        "GGML_TYPE_IQ2_S",
        "GGML_TYPE_IQ3_XXS",
    ):
        assert type_name in iq
    assert "mmq_few_vec_dot_iq2_xxs" in iq
    assert "mmq_few_vec_dot_iq2_xs" in iq
    assert "mmq_few_vec_dot_iq2_s" in iq
    assert "mmq_few_vec_dot_iq3_xxs" in iq
    assert "mmq_few_apply_signs4_iq" in iq
    assert "case GGML_TYPE_IQ3_XXS: return 5;" in iq
    assert "GLIMMER_IQ_TUNING=1" in patch_text

    fill_patch_path = "patches/gsq/glimmer-w16-prefill-fill.patch"
    fill_patch_text = (REPO_ROOT / fill_patch_path).read_text(encoding="utf-8")
    fill = _added_code(fill_patch_path)
    assert [
        line[6:].strip() for line in fill_patch_text.splitlines() if line.startswith("+++ b/")
    ] == ["ggml/src/ggml-cuda/smallops-fattn.cuh"]
    assert "GLIMMER_W16_PREFILL_FILL=1" in fill_patch_text
    assert 'getenv("GLIMMER_W16_PREFILL_FILL")' in fill
    assert "return e != nullptr && e[0] && atoi(e) != 0;" in fill
    assert "const int max_chunks = std::min(n_batches, 8);" in fill
    assert "(groups + nsm - 1)/nsm" in fill
    assert "(groups*c + nsm - 1)/nsm" in fill
    assert "if (waves*best_chunks < best_waves*c)" in fill
    assert "return std::max(1, std::min(n_batches, best_chunks));" in fill
    assert "prefill_chunks" in fill_patch_text
    assert 'getenv("GLIMMER_SM86_PREFILL_CHUNKS")' in fill_patch_text
    assert "if (prefill_chunks > 0)" in fill_patch_text
    assert "__global__" not in fill
    assert "__syncwarp();" in fill
    assert fill.count("__syncwarp();") == 1
    assert len([line for line in fill_patch_text.splitlines() if line.startswith("@@ ")]) == 2
    sync_hunk = fill_patch_text[: fill_patch_text.index("static int so_attn_chunks")]
    assert "so_attn_q8blk_w16_impl" in sync_hunk
    assert "+    __syncwarp();" in sync_hunk
    sync_index = sync_hunk.index("+    __syncwarp();")
    read_index = sync_hunk.index(" const float2 vm = s_vmax[warp][lane >> 2];", sync_index)
    assert sync_index < read_index
    assert sync_hunk.rfind("if (!active) {", 0, sync_index) != -1
    assert fill_patch_text.count("const float2 vm = s_vmax[warp][lane >> 2];") == 1


def test_gsq_spec_readme_and_notice_document_the_plan_and_provenance() -> None:
    spec = (REPO_ROOT / "docs/gsq-rco-iq3-xxs-spec.md").read_text(encoding="utf-8")
    for snippet in (
        "muse-glimmer-1.5-gsq-rco-iq3-xxs",
        "910b6e20c9764098ef08b708df2e2be98a3c8394",
        "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762",
        "e922afc6eaafefa3aafe1ef5a806643171b46841",
        "GLIMMER_IQ1M_MMQ",
        "GLIMMER_IQ_TUNING",
        "GLIMMER_W16_PREFILL_FILL",
        "GLIMMER_Q8_W16",
        "patches/gsq/glimmer-iq1m-mmq.patch",
        "patches/gsq/glimmer-iq-sm89-tuning.patch",
        "patches/gsq/glimmer-w16-prefill-fill.patch",
        "turing_mma_available",
        "IQ1_M",
        "SM89",
        "PR #36331",
        "PR #36354",
        "PR #304",
        "DFlash2",
        "IQ4_XS",
        "SPEC_TREE_N",
        "SPEC_TREE_GROW",
        "server",
        "KV",
        "VRAM",
        "gsq-stock",
        "gsq-patched",
        "keep only measured wins",
        "Not performed here",
        "manual test matrix",
        "ne11 < 64",
        "ne11 >= 64",
        "~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k",
        "~5.8k/4.45k/3.38k",
        "further optimization is required",
        "load smoke",
        "default INT4 regression",
        "single-toggle status",
        "unmeasured candidate to revisit it",
    ):
        assert snippet.lower() in spec.lower()
    spec_flat = _squash(spec).lower()
    for snippet in (
        "three retained gsq opt-in patches",
        "15 existing patches followed by three `patches/gsq/` patches",
        "all 18 must apply and reverse cleanly",
        "all three are local",
        "turing_mma_available` before the `ne11 < 64` fallback rule",
        "dense large prefill `ne11 >= 64` uses mmq too",
        "the `ne11 < 64` limitation applies only in non-turing fallback paths",
        "the three patches are static-reviewed and patch-chain-checked",
        "~-8% at 128k, ~-14% at 262k",
        "the w16 prefill fill patch combines the default-off chunk schedule",
        "`__syncwarp()` final `s_vmax` read fix",
        "the `__syncwarp()` fix applies whenever the w16 opt-in path is active "
        "(`glimmer_q8_w16=1`), even with `glimmer_w16_prefill_fill` unset/off",
        "with the fill toggle off the chunk schedule is unchanged",
        "w4/w8/non-w16 paths are unchanged",
        "verify non-w16/default paths unchanged, with `glimmer_q8_w16=1` and fill off "
        "the chunk schedule is unchanged but the w16 `__syncwarp()` fix is active",
        "header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel)",
        "2 chunks/128 blocks instead of 1 chunk/64 blocks",
        "e.g. at `n_rows=512`/`nsm=82` it selects 5 chunks",
        "`glimmer_sm89_attn` enabled (default) uses the actual sm count (`device_nsm`)",
        "non-sm89 or `glimmer_sm89_attn=0` keeps baseline `nsm=82`",
        "so_attn_chunks",
        "so_attn_q8blk_w16_impl",
        "patches/sm89/glimmer-sm89-4090.patch",
    ):
        assert snippet in spec_flat
    for stale in (
        "seven new `patches/gsq/` patches",
        "all 22 must apply and reverse cleanly",
        "seven new opt-in patches",
        "all seven are local",
        "the seventh gsq patch",
        "the sixth gsq patch",
        "deferred optimization backlog",
    ):
        assert stale not in spec.lower()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for snippet in (
        "docs/gsq-rco-iq3-xxs-spec.md",
        "patches/gsq/",
        "18-patch series",
        "GLIMMER_IQ1M_MMQ",
        "GLIMMER_IQ_TUNING",
        "GLIMMER_W16_PREFILL_FILL",
        "GLIMMER_Q8_W16",
        "patches/gsq/glimmer-iq1m-mmq.patch",
        "patches/gsq/glimmer-iq-sm89-tuning.patch",
        "patches/gsq/glimmer-w16-prefill-fill.patch",
        "turing_mma_available",
        "PR #36331",
        "PR #36354",
        "ne11 < 64",
        "ne11 >= 64",
        "manual test matrix",
        "~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k",
        "~5.8k/4.45k/3.38k",
        "further optimization is required",
        "unmeasured candidate to revisit",
    ):
        assert snippet in readme
    readme_flat = _squash(readme).lower()
    for snippet in (
        "three independent, default-off `patches/gsq/*.patch` options",
        "all three retained gsq toggles default off",
        "`ggml_cuda_should_use_mmq` already returns true via `turing_mma_available` "
        "before the `ne11 < 64` fallback rule",
        "dense large prefill `ne11 >= 64` uses mmq too once iq1_m is enabled",
        "the `ne11 < 64` limitation applies only in non-turing fallback paths",
        "the patch does not change the mmq-vs-cublas selection policy itself",
        "`__syncwarp()`",
        "s_vmax",
        "the `__syncwarp()` fix applies whenever the w16 opt-in path is active "
        "(`glimmer_q8_w16=1`), even with `glimmer_w16_prefill_fill` unset/off",
        "the chunk schedule is unchanged with fill off",
        "w4/w8/non-w16 paths are unchanged",
        "non-w16/default behavior is unchanged",
        "header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel)",
        "2 chunks/128 blocks instead of 1 chunk/64 blocks",
        "`glimmer_sm86_prefill_chunks=n>0` still overrides",
        "capped at 8 chunks",
        "unmeasured candidate to revisit",
        "`glimmer_sm89_attn` enabled (default) uses the actual sm count (`device_nsm`)",
        "non-sm89 or `glimmer_sm89_attn=0` keeps baseline `nsm=82`",
        "so_attn_chunks",
        "patches/sm89/glimmer-sm89-4090.patch",
    ):
        assert snippet in readme_flat
    for stale in (
        "seven independent, default-off `patches/gsq/*.patch` experiments",
        "all seven new toggles default off",
    ):
        assert stale not in readme_flat

    notice = (REPO_ROOT / "NOTICE.md").read_text(encoding="utf-8")
    for snippet in (
        "patches/gsq/glimmer-iq1m-mmq.patch",
        "patches/gsq/glimmer-iq-sm89-tuning.patch",
        "patches/gsq/glimmer-w16-prefill-fill.patch",
        "form an 18-patch",
        "GLIMMER_W16_PREFILL_FILL=1",
        "GLIMMER_Q8_W16=1",
        "turing_mma_available",
        "llama.cpp/pull/36331",
        "llama.cpp/pull/36354",
        "llama.cpp/pull/304",
        "AGPL-3.0-only",
        "f2d9df75f4d7a26a40f65b5536f0e198a5543bc4",
        "54b9eec909ba1069d04c210bcd65e2bcda9a5ab9",
    ):
        assert snippet in notice
    notice_flat = _squash(notice).lower()
    for snippet in (
        "the three patches under `patches/gsq/`",
        "the three new toggles default off",
        "`ggml_cuda_should_use_mmq` returns true via `turing_mma_available` "
        "before the `ne11 < 64` fallback rule",
        "`ne11 >= 64` uses mmq too once iq1_m is enabled",
        "the `ne11 < 64` limitation applies only in non-turing fallback paths",
        "the patch does not change the mmq-vs-cublas selection policy",
        "`__syncwarp()`",
        "s_vmax[warp][lane >> 2]",
        "applies whenever the w16 opt-in path is active (`glimmer_q8_w16=1`), "
        "even with `glimmer_w16_prefill_fill` unset/off",
        "the chunk schedule is unchanged with fill off",
        "w4/w8/non-w16 paths are unchanged",
        "header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel)",
        "2 chunks/128 blocks instead of 1 chunk/64 blocks",
        "active sm_89 with `glimmer_sm89_attn` enabled (default) uses `device_nsm`",
        "non-sm89 or `glimmer_sm89_attn=0` keeps baseline `nsm=82`",
        "so_attn_q8blk_w16_impl",
        "so_attn_chunks",
        "patches/sm89/glimmer-sm89-4090.patch",
    ):
        assert snippet in notice_flat
    for stale in (
        "the seven patches under `patches/gsq/`",
        "the seven new toggles default off",
    ):
        assert stale not in notice_flat


def _removed_reference_tokens() -> list[str]:
    pieces = (
        ("glimmer-", "q8-", "fused-act.patch"),
        ("glimmer-", "mixed-", "fusion.patch"),
        ("glimmer-", "dflash-", "partial-", "iq4xs.patch"),
        ("glimmer-", "iq3-", "repack.patch"),
        ("GLIMMER_", "Q8_", "FUSION"),
        ("GLIMMER_", "MIXED_", "FUSION"),
        ("GLIMMER_", "DFLASH_", "PARTIAL_", "IQ4XS"),
        ("GLIMMER_", "IQ3_", "REPACK"),
        ("iq3_", "r4"),
        ("IQ3_", "R4"),
    )
    return ["".join(parts) for parts in pieces]


def test_removed_gsq_experiment_references_are_absent() -> None:
    removed = _removed_reference_tokens()
    skipped_dirs = {
        ".git",
        ".venv",
        "bench",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        ".glimmer",
    }
    suffixes = {".md", ".json", ".py", ".patch", ".toml", ".yml", ".yaml", ".txt"}
    checked = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        if any(part in skipped_dirs for part in path.relative_to(REPO_ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        checked += 1
        for token in removed:
            assert token not in text, f"removed reference remains in {path.relative_to(REPO_ROOT)}"
    assert checked > 0
    assert sorted(path.name for path in (REPO_ROOT / "patches/gsq").glob("*.patch")) == sorted(
        Path(path).name for path in GSQ_PATCHES
    )
    series = load_patch_series(REPO_ROOT)
    assert [entry.path for entry in series.patches] == EXPECTED_PATCHES
    assert len(series.patches) == 18


def _git_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
    ):
        environment.pop(name, None)
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    environment["GIT_CONFIG_GLOBAL"] = os.devnull
    return environment


def _run_git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [shutil.which("git") or "git", "-c", "core.autocrlf=false", *args],
        cwd=cwd,
        env=_git_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=300,
    )


def _patch_chain_source_or_skip() -> str:
    for variable in ("GLIMMER_LLAMA_CPP_DIR", "LLAMA_CPP_SOURCE_DIR"):
        value = os.environ.get(variable)
        if value is not None and value.strip():
            return value
    message = (
        "set GLIMMER_LLAMA_CPP_DIR or LLAMA_CPP_SOURCE_DIR to a local llama.cpp "
        "clone containing the pinned commit to run the patch-chain integration test"
    )
    if os.environ.get("GLIMMER_REQUIRE_PATCH_CHAIN") == "1":
        pytest.fail(f"GLIMMER_REQUIRE_PATCH_CHAIN=1 is set but {message}")
    pytest.skip(message)


def test_patch_chain_source_env_prefers_first_non_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GLIMMER_LLAMA_CPP_DIR", "   ")
    monkeypatch.setenv("LLAMA_CPP_SOURCE_DIR", "llama-source")
    monkeypatch.delenv("GLIMMER_REQUIRE_PATCH_CHAIN", raising=False)
    assert _patch_chain_source_or_skip() == "llama-source"

    monkeypatch.setenv("GLIMMER_LLAMA_CPP_DIR", "first-source")
    assert _patch_chain_source_or_skip() == "first-source"


def test_patch_chain_source_env_required_or_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GLIMMER_LLAMA_CPP_DIR", raising=False)
    monkeypatch.delenv("LLAMA_CPP_SOURCE_DIR", raising=False)
    monkeypatch.setenv("GLIMMER_REQUIRE_PATCH_CHAIN", "1")
    with pytest.raises(pytest.fail.Exception, match="GLIMMER_REQUIRE_PATCH_CHAIN=1"):
        _patch_chain_source_or_skip()

    monkeypatch.delenv("GLIMMER_REQUIRE_PATCH_CHAIN")
    with pytest.raises(pytest.skip.Exception, match="GLIMMER_LLAMA_CPP_DIR"):
        _patch_chain_source_or_skip()


@pytest.mark.integration
@pytest.mark.slow
def test_ordered_patch_series_applies_to_pinned_llama_cpp(tmp_path: Path) -> None:
    source_value = _patch_chain_source_or_skip()
    source = Path(source_value).expanduser().resolve()
    if not source.is_dir():
        pytest.fail(f"llama.cpp source directory does not exist: {source}")
    contains_commit = _run_git(
        ["cat-file", "-e", f"{PINNED_LLAMA_CPP_COMMIT}^{{commit}}"],
        cwd=source,
    )
    if contains_commit.returncode != 0:
        pytest.fail(
            f"llama.cpp source at {source} does not contain pinned commit "
            f"{PINNED_LLAMA_CPP_COMMIT}: {contains_commit.stderr.strip()}"
        )

    clone = tmp_path / "llama.cpp"
    cloned = _run_git(
        ["clone", "--quiet", "--no-checkout", str(source), str(clone)],
    )
    assert cloned.returncode == 0, cloned.stderr
    checked_out = _run_git(
        ["-c", "advice.detachedHead=false", "checkout", "--detach", PINNED_LLAMA_CPP_COMMIT],
        cwd=clone,
    )
    assert checked_out.returncode == 0, checked_out.stderr
    head = _run_git(["rev-parse", "HEAD"], cwd=clone)
    assert head.returncode == 0
    assert head.stdout.strip() == PINNED_LLAMA_CPP_COMMIT
    assert (clone / "CMakeLists.txt").is_file()

    series = load_patch_series(REPO_ROOT)
    verified = verify_patch_series(REPO_ROOT, series)
    assert [patch.relative_path for patch in verified] == EXPECTED_PATCHES

    for patch in verified:
        check = _run_git(
            ["apply", "--check", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert check.returncode == 0, (
            f"git apply --check failed for {patch.relative_path}: {check.stderr or check.stdout}"
        )
        applied = _run_git(
            ["apply", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert applied.returncode == 0, (
            f"git apply failed for {patch.relative_path}: {applied.stderr or applied.stdout}"
        )

    arg_cpp = (clone / "common" / "arg.cpp").read_text(encoding="utf-8")
    assert "--spec-tree-n" in arg_cpp
    assert "--spec-tree-grow" in arg_cpp
    marker_files = [
        clone / "src" / "llama-q4u.h",
        clone / "src" / "models" / "muse-glimmer.cpp",
        clone / "common" / "spec-tree.cpp",
    ]
    assert all(path.is_file() for path in marker_files)
    diff = _run_git(["diff", "--name-only"], cwd=clone)
    assert diff.returncode == 0
    assert diff.stdout.strip()

    for patch in reversed(verified):
        reverse_check = _run_git(
            ["apply", "--reverse", "--check", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert reverse_check.returncode == 0, (
            f"applied patch {patch.relative_path} is not cleanly reversible: "
            f"{reverse_check.stderr or reverse_check.stdout}"
        )
        reverse_applied = _run_git(
            ["apply", "--reverse", "--whitespace=nowarn", str(patch.path)],
            cwd=clone,
        )
        assert reverse_applied.returncode == 0, (
            f"reverse apply failed for {patch.relative_path}: "
            f"{reverse_applied.stderr or reverse_applied.stdout}"
        )
    status = _run_git(["status", "--porcelain"], cwd=clone)
    assert status.returncode == 0
    assert status.stdout.strip() == ""
