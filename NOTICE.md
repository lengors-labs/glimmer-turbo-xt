# NOTICE

`glimmer-turbo-xt` is a fork of [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo)
(MIT). The evaluation patches under `patches/sm89/` and the Windows mmap/WorkingSet
patch under `patches/windows/` are **adapted local ports** of cross-platform tuning
additions from the following MIT-licensed sources. They were
rebased onto this repository's pinned llama.cpp and five-patch stack with duplicate
hunks removed and the pieces listed below excluded. On active sm_89 devices the measured defaults
are enabled on the matching paths, while experimental or losing candidates
remain opt-in; all runtime toggles are available via environment variables, and the
primary sm_89 tuning and KV-mode overrides also have CLI flags (not every experimental
toggle has a CLI flag) — see `README.md`. The local
`patches/sm89/glimmer-runtime-flags.patch` is a glimmer-turbo-xt adaptation (not vendored
upstream) that adds LM Studio-facing CLI flags mapped to the same runtime toggles.

## Ported sources and per-patch provenance pins

- [`ApatheticMioz/glimmer-turbo-win`](https://github.com/ApatheticMioz/glimmer-turbo-win)
  - v0.4.1 tag commit: `b26003c4924ec573f81baf79c0a346ebad95e20d`
  - The following patches are adapted local ports of the ApatheticMioz patches vendored
    via `shan-mx/glimmer-turbo-4090`:
    - `patches/sm89/glimmer-v030-longctx.patch` — introduced in
      `385d64bfa4605c51ccf90bac3214314465fc6e7e`
    - `patches/sm89/glimmer-nothink-parser.patch` — introduced in
      `fa8c71fd54c5833b0afe13af3a20e5df98ae17fc`
    - `patches/sm89/glimmer-v040-1m-concurrency-sm86.patch` — introduced in
      `59f69ad84397816b1b932f7d756305080c5b4f1f`
    - `patches/sm89/glimmer-v041-compact-mask-guards.patch` — introduced in
      `b26003c4924ec573f81baf79c0a346ebad95e20d`
  - `patches/windows/glimmer-windows-mmap.patch` — adapted **directly** from the
    Windows mmap/WorkingSet reduction hunk in ApatheticMioz/glimmer-turbo-win commit
    `385d64bfa4605c51ccf90bac3214314465fc6e7e` (not via `shan-mx/glimmer-turbo-4090`)
- [`shan-mx/glimmer-turbo-4090`](https://github.com/shan-mx/glimmer-turbo-4090)
  - Reference HEAD: `77aa2ca757e5f76edbc91a015b326fbed3ae46d0`
  - `patches/sm89/glimmer-sm89-4090.patch` — introduced in
    `92334ba8514120624969b58f644aea8389cd9213`, finalized/tuned in
    `2f07608d776947fb14ed6dfea3a62c715f2f37ad`
  - `patches/sm89/glimmer-opt2-4090.patch` — introduced in
    `8aec2b6576c722cf3105211bb72829ca58b9a14c`
  - `patches/sm89/glimmer-q4u-unsloth.patch` — introduced in
    `7ffd54a96d6b1e6b7e730c85d6fe561ef0d517a0`
  - `patches/sm89/glimmer-opt3-prefill-4090.patch` — introduced in
    `77aa2ca757e5f76edbc91a015b326fbed3ae46d0`
- [`lengors-labs/glimmer-turbo-xt`](https://github.com/lengors-labs/glimmer-turbo-xt)
  - `patches/sm89/glimmer-runtime-flags.patch` — local adaptation adding runtime CLI
    flags for LM Studio per-model argument overrides (no upstream provenance)
- [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo)
  - Upstream pin: `d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98`
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
  - Pinned commit: `e922afc6eaafefa3aafe1ef5a806643171b46841`

The ApatheticMioz patches under `patches/sm89/` are vendored in
`shan-mx/glimmer-turbo-4090` at commit
`d63d137af319dee2ab0bc232d15621fd2d26bf59`; the per-patch commits above record
where each patch was introduced. `patches/windows/glimmer-windows-mmap.patch` is
adapted directly from ApatheticMioz/glimmer-turbo-win commit
`385d64bfa4605c51ccf90bac3214314465fc6e7e`, not via `shan-mx/glimmer-turbo-4090`.
glimmer-turbo-xt also applies portable Windows build settings (`-DLLAMA_OPENSSL=OFF`,
which removes the OpenSSL DLL dependency while disabling HTTPS/TLS features on Windows
with HTTP/local use unaffected; portable AVX2 flags including `GGML_AVX=ON` and
`GGML_AVX2=ON`; and CUDA runtime DLL staging from `bin/x64` then `bin`). Not included in this port:
the Linux `O_DIRECT` loader (`glimmer-dio-q4u.patch`), the long-context draft-tree
history shortcut (dropped to keep the baseline full-prefix history compare), and old
`glimmer-turbo` or ungated `w8` copies. No model weights and no benchmark result files
are copied from the ported sources; benchmark numbers reported in those repositories
have not been reproduced or independently verified here. The measured RTX 4090 results
in `README.md` are from this repository's local runs on the evaluation build and remain
unverified.

## License

MIT. See `LICENSE` and `LICENSE.llama.cpp`.
