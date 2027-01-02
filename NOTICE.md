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

## GSQ-RCO optimization patches

The three patches under `patches/gsq/` are local `glimmer-turbo-xt` additions for the
GSQ-RCO IQ3_XXS support (repository
[`lengors-labs/glimmer-turbo-xt`](https://github.com/lengors-labs/glimmer-turbo-xt),
no upstream commit). Together with the 15 existing patches they form an 18-patch
ordered series:

- `patches/gsq/glimmer-iq1m-mmq.patch` — independent implementation of opt-in IQ1_M
  MMQ (`GLIMMER_IQ1M_MMQ`), adding IQ1_M to the MMQ-supported types/configs. On
  sm_89/Turing-MMA devices `ggml_cuda_should_use_mmq` returns true via
  `turing_mma_available` before the `ne11 < 64` fallback rule, so dense large prefill
  `ne11 >= 64` uses MMQ too once IQ1_M is enabled; the `ne11 < 64` limitation applies
  only in non-Turing fallback paths. The patch does not change the MMQ-vs-cuBLAS
  selection policy. It was written for this repository without copying code from
  [`unslothai/llama.cpp` PR #304](https://github.com/unslothai/llama.cpp/pull/304):
  that PR's body carries an AGPL-3.0-only notice while its changed files are MIT, so
  its license/provenance is ambiguous; the mathematical layout is documented in the
  patch comments and spec instead.
- `patches/gsq/glimmer-iq-sm89-tuning.patch` — local sm_89 IQ few-row MMQ experiment
  (`GLIMMER_IQ_TUNING`) adapted from MIT-licensed
  [`ggml-org/llama.cpp` PR #36331](https://github.com/ggml-org/llama.cpp/pull/36331)
  (reference commit `f2d9df75f4d7a26a40f65b5536f0e198a5543bc4`), with the cheaper IQ
  sign arithmetic associated with
  [`ggml-org/llama.cpp` PR #36354](https://github.com/ggml-org/llama.cpp/pull/36354)
  (reference commit `54b9eec909ba1069d04c210bcd65e2bcda9a5ab9`) folded into the new
  opt-in decoders. The shared default `vecdotq.cuh` path is deliberately unchanged.
- `patches/gsq/glimmer-w16-prefill-fill.patch` — local W16 prefill chunk fill schedule
  and W16-only final `s_vmax` `__syncwarp()` read fix (`GLIMMER_W16_PREFILL_FILL=1`,
  default off; used with the existing `GLIMMER_Q8_W16=1` opt-in toggle), built on the
  `so_attn_chunks` logic from
  `patches/sm89/glimmer-sm89-4090.patch`. The chunk schedule only affects W16 prefill
  `n_rows >= 256` when `GLIMMER_Q8_W16=1` and Q8 attention are active; default off
  returns the existing single-chunk schedule, `GLIMMER_SM86_PREFILL_CHUNKS=N>0` still
  overrides, and it selects the smallest chunk count up to 8 minimizing
  `ceil(groups*chunks/nsm)/chunks` (active sm_89 with `GLIMMER_SM89_ATTN` enabled
  (default) uses `device_nsm`; non-sm89 or `GLIMMER_SM89_ATTN=0` keeps baseline
  `nsm=82`). At `n_rows=512` on an RTX 4090 this is 2 chunks/128 blocks
  instead of 1 chunk/64 blocks. The `__syncwarp()` fix inserts a sync before the final
  `s_vmax[warp][lane >> 2]` read in `so_attn_q8blk_w16_impl` and applies whenever the
  W16 opt-in path is active (`GLIMMER_Q8_W16=1`), even with `GLIMMER_W16_PREFILL_FILL`
  unset/off; the chunk schedule is unchanged with fill off and W4/W8/non-W16 paths are
  unchanged. Header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel);
  manual nvcc compile, PPL/logit parity, and 32k/128k/262k prefill A/B are still
  required.

The three new toggles default off; the repository's automated environment has no CUDA
compiler or GPU, so manual nvcc compile, PPL/quality and benchmark validation remain
required. See `docs/gsq-rco-iq3-xxs-spec.md`.

## Model set attribution

The optional `muse-glimmer-1.5-gsq-rco-iq3-xxs` entry in `versions.json` pins GGUF files
from [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
at revision `910b6e20c9764098ef08b708df2e2be98a3c8394`: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`,
`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, and optional `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
(exact SHA-256 pins in `versions.json`). No model weights are included or copied in this
repository. The quantized weights inherit Apache-2.0 and [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)
from `meta-models/Muse-Glimmer-1.5-30B`. GSQ (Gumbel-Softmax Quantization,
[paper](https://arxiv.org/abs/2604.18556), [code](https://github.com/IST-DASLab/GSQ)) and
RCO (Riemannian Constrained Optimization, [paper](https://arxiv.org/abs/2605.00649),
[code](https://github.com/IST-DASLab/RCO)) were developed by the Deep Algorithms and
Systems Lab (DASLab, GitHub `IST-DASLab`) at the Institute of Science and Technology
Austria (ISTA).

## License

MIT. See `LICENSE` and `LICENSE.llama.cpp`.
