# GSQ-RCO IQ3_XXS optimization and evaluation spec

Status: **the GSQ-RCO IQ3_XXS model set is supported and the three retained GSQ options
are available as default-off `patches/gsq/` patches.** GSQ IQ3_XXS performance is still
far below INT4: current ~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k vs INT4
~5.8k/4.45k/3.38k, and further optimization is required. The repository's automated
authoring/CI environment has no CUDA compiler or GPU, so the three patches are
static-reviewed and patch-chain-checked; keep them opt-in until an RTX 4090 evaluation
(`gsq-stock` vs `gsq-patched`) demonstrates a win without an accuracy or VRAM regression.

## Scope and non-goals

- Preserve the default `muse-glimmer-1.5-int4` model set, existing
  `LLAMA_Q4U_UNSLOTH=1` support, and all 15 existing `patches/` entries unchanged.
- Do not re-quantize or convert the GSQ weights to Q4_U/Q4_K. The target is mixed
  precision (61/313 searched projection tensors IQ3_XXS, alongside IQ3_S, IQ2_S,
  IQ1_M, Q2_K, Q3_K, Q8_0 K/V, F32 norms, BF16 token embeddings, IQ4_XS output head).
- Keep all three retained GSQ optimizations default-off. With its toggle unset, the
  code path must be the baseline path; patch comments state the scope and limitations
  of each change.
- Do not download model files in this repository's test suite.

## Pinned model set and provenance

`muse-glimmer-1.5-gsq-rco-iq3-xxs` is pinned in `versions.json` from
`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` revision
`910b6e20c9764098ef08b708df2e2be98a3c8394`:

| Role | Filename | Bytes | SHA-256 |
|---|---|---:|---|
| target | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 12,627,774,976 | `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762` |
| draft | `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1,883,988,992 | `0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745` |
| mmproj (optional) | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2,055,298,080 | `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` |

Weights inherit Apache-2.0 and [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
GSQ/RCO credit and paper/code links are repeated in `NOTICE.md` and `README.md`.
`NOTICE.md` also records the retained patch references: llama.cpp PR #36331 and #36354
(MIT-licensed sign/few-row arithmetic), and the unslothai/llama.cpp PR #304 caveat.

The pinned llama.cpp commit is
`e922afc6eaafefa3aafe1ef5a806643171b46841`; the ordered series in
`patches/series.json` contains 15 existing patches followed by three `patches/gsq/`
patches, and all 18 must apply and reverse cleanly in series order.

## Applicability matrix of the existing stack

| Existing area | GSQ-RCO IQ3_XXS applicability | Notes |
|---|---|---|
| DFlash2 draft/tree, parser/template, mask-free attention, chat cache, server/loop, Windows mmap | Quantization-agnostic | Expected active subject to the usual sm_89 gates. |
| Q4_U loader/kernels/fusions, `GLIMMER_U4_P2`, `GLIMMER_SM89_U4`, `GLIMMER_U4_S8`, DFlash partial LM-head Q4_U path | **Inactive when the retained GSQ toggles are off** | The target has only four Q4_K tensors and an IQ4_XS output head; the draft is non-uniform Q4_K. `LLAMA_Q4U_UNSLOTH=1` only converts uniform-in-block Q4_K with `sc != 1`. The Q4_U DFlash partial LM-head remains Q4_U-only and its shortlist is not extended to IQ4_XS. |
| `GLIMMER_Q8_ATTN`, `GLIMMER_Q8_W16`, long-context/concurrency/S1, `GLIMMER_LONGCTX` | Quantization-agnostic with Q8_0 K/V | K/V are Q8_0; Q4_1 cache kernels remain opt-in and require `GLIMMER_LONGCTX=1` or `GLIMMER_CONCURRENCY=1`. The retained W16 prefill-fill patch only changes the opt-in `GLIMMER_Q8_W16=1` path. |
| `LLAMA_Q4U_UNSLOTH=1` on the draft | Needs measurement | It may help only if the draft's Q4_K blocks are uniform with `sc != 1`; otherwise it stays on the normal Q4_K path. |

## Three retained GSQ opt-in patches

All three are local `glimmer-turbo-xt` patches (origin repository
`https://github.com/lengors-labs/glimmer-turbo-xt`, no upstream commit) and are
appended after `patches/windows/glimmer-windows-mmap.patch`.

| Patch | Toggle (default off) | Scope and limitations |
|---|---|---|
| `patches/gsq/glimmer-iq1m-mmq.patch` | `GLIMMER_IQ1M_MMQ=1` | Adds IQ1_M to the MMQ-supported types/configs (`mmq.cu`/`mmq.cuh`/`mmq-load-tiles.cuh`/`mmq-config-ampere.cuh`/`mmq-config.cuh`/`quantize.cu`/template instance + generator) for NVIDIA Volta+. `iq1s_grid_gpu` nibbles are `{0,1,2}` (reference grid bytes `-1/0/+1`); folding the ±1/8 delta gives signed int8 `q = 8*nibble - 7` or `8*nibble - 9` in `{-9,-7,-1,1,7,9}` with scale `d*(2*s+1)/8`, reusing the existing q8_0_16 MMQ dot path. It does **not** change the MMQ-vs-cuBLAS selection policy: on sm_89/Turing-MMA devices `ggml_cuda_should_use_mmq` returns true via `turing_mma_available` before the `ne11 < 64` fallback rule, so with IQ1_M enabled dense large prefill (`ne11 >= 64`) uses MMQ too; the `ne11 < 64` limitation applies only in non-Turing fallback paths. Independent implementation: no code copied from unslothai/llama.cpp PR #304 (whose PR body has an AGPL-3.0-only notice while its files are MIT). |
| `patches/gsq/glimmer-iq-sm89-tuning.patch` | `GLIMMER_IQ_TUNING=1` | Adds opt-in sm_89-only few-row MMQ for IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS in `mmq-few.cu`, adapted from llama.cpp PR #36331 (MIT), with the cheaper IQ sign arithmetic associated with PR #36354 folded into the new decoders. Non-sm89 devices and the default path return to the existing selection. PR #36354 is not applied to the shared default `vecdotq.cuh` path because those device dot functions are compile-time-shared with default-off kernels; a runtime-gated full port would require duplicating every IQ kernel. |
| `patches/gsq/glimmer-w16-prefill-fill.patch` | `GLIMMER_Q8_W16=1` + `GLIMMER_W16_PREFILL_FILL=1` | W16 prefill chunk fill schedule in `so_attn_chunks` (`ggml/src/ggml-cuda/smallops-fattn.cuh`), built on the `so_attn_chunks` logic from `patches/sm89/glimmer-sm89-4090.patch` and applied after the `GLIMMER_SM86_PREFILL_CHUNKS` override, plus a W16-only `__syncwarp()` before the final `s_vmax[warp][lane >> 2]` read in `so_attn_q8blk_w16_impl` after the `if (!active)` check (fixes a latent Volta+ independent-thread-scheduling shared-memory race). The chunk schedule only matters when `GLIMMER_Q8_W16=1` (an existing toggle from the base 15-patch stack), Q8 attention is active, and W16 prefill `n_rows >= 256`; default off returns the existing single-chunk W16 schedule, and `GLIMMER_SM86_PREFILL_CHUNKS=N>0` still overrides. Active sm_89 with `GLIMMER_SM89_ATTN` enabled (default) uses the actual SM count (`device_nsm`), while non-sm89 or `GLIMMER_SM89_ATTN=0` keeps baseline `nsm=82`; it selects the smallest chunk count up to 8 minimizing `ceil(groups*chunks/nsm)/chunks`. At `n_rows=512` on an RTX 4090 (`groups=64`, `nsm=128`) this is 2 chunks/128 blocks instead of 1 chunk/64 blocks. The `__syncwarp()` fix applies whenever the W16 opt-in path is active (`GLIMMER_Q8_W16=1`), even with `GLIMMER_W16_PREFILL_FILL` unset/off; with the fill toggle off the chunk schedule is unchanged, and W4/W8/non-W16 paths are unchanged. Header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel); still requires manual nvcc compile, PPL/logit parity, and 32k/128k/262k prefill A/B. |

## Retained options: required verification

### 1. IQ1_M MMQ and prefill/tree verification

The 13 IQ1_M tensors originally use MMVQ and appear absent from the MMQ switch/config.
`GLIMMER_IQ1M_MMQ=1` adds the MMQ loader/config/selection and template instance,
reusing the existing `q8_0_16` dot products and `MMQ_Q8_1_DS_LAYOUT_D4`. On
sm_89/Turing-MMA devices `ggml_cuda_should_use_mmq` returns true via
`turing_mma_available` before the `ne11 < 64` fallback rule, so with IQ1_M enabled
dense large prefill `ne11 >= 64` uses MMQ too; the `ne11 < 64` limitation applies only
in non-Turing fallback paths. The patch does not change the MMQ-vs-cuBLAS selection
policy itself. Verify correctness first with `llama-perplexity`/task checks against
unset, then compare small-batch, prefill, and tree-verification throughput. The
implementation is independent and the #304 license ambiguity is documented in
`NOTICE.md`.

### 2. SM89 IQ3_XXS/IQ tuning

`GLIMMER_IQ_TUNING=1` enables few-row MMQ on active sm_89 (cc == 890) for IQ2_XXS,
IQ2_XS, IQ2_S and IQ3_XXS using the PR #36331 decoders and tile rules, including the
fewer-stage rule for IQ2_XXS/IQ2_S. Compare against default few-row/MMVQ/MMQ selection
on the 61 IQ3_XXS tensors at tree-verification batch sizes. A full #36354 sign-code
port for the shared MMVQ/MMQ `vecdotq.cuh` path is deliberately not wired because it
would change default-off kernels; the cheaper sign arithmetic is used only in the new
opt-in few-row decoders. Treat the PR #36331 measurements on newer GPUs as a starting
hypothesis, not an RTX 4090 result.

### 3. W16 prefill fill (`GLIMMER_Q8_W16=1` + `GLIMMER_W16_PREFILL_FILL=1`)

`GLIMMER_Q8_W16=1` is an existing base-stack opt-in toggle. The retained GSQ patch
`patches/gsq/glimmer-w16-prefill-fill.patch` adds `GLIMMER_W16_PREFILL_FILL=1` to
choose the W16 prefill chunk count in `so_attn_chunks` after the
`GLIMMER_SM86_PREFILL_CHUNKS` override (smallest chunk count up to 8 minimizing
`ceil(groups*chunks/nsm)/chunks`; active sm_89 with `GLIMMER_SM89_ATTN` enabled
(default) uses the actual SM count (`device_nsm`), non-sm89 or
`GLIMMER_SM89_ATTN=0` keeps baseline `nsm=82`; at `n_rows=512` on an RTX 4090 this is
2 chunks/128 blocks instead of 1 chunk/64 blocks; e.g. at `n_rows=512`/`nsm=82` it
selects 5 chunks). It also adds the W16-only `__syncwarp()` fix before the final
`s_vmax[warp][lane >> 2]` read in `so_attn_q8blk_w16_impl` after `if (!active)`.
`GLIMMER_SM86_PREFILL_CHUNKS=N>0` still overrides. The chunk schedule is unchanged
with fill off; the `__syncwarp()` fix is active whenever `GLIMMER_Q8_W16=1`, even with
fill off; W4/W8/non-W16 and non-W16/default behavior are unchanged. Header-only change
(`smallops-fattn.cuh`; no `.cu` file or new kernel). Verify non-W16/default paths
unchanged, with `GLIMMER_Q8_W16=1` and fill off the chunk schedule is unchanged but the
W16 `__syncwarp()` fix is active; still requires manual nvcc compile, PPL/logit parity
and 32k/128k/262k prefill A/B.

## Measured status

The following local RTX 4090 observations are **unverified** and are recorded to guide
follow-up runs, not as tracked benchmark results or runtime claims. Raw benchmark JSON
files remain untracked under `bench/results/`.

- **Single-toggle status:** `GLIMMER_IQ_TUNING=1` and `GLIMMER_IQ1M_MMQ=1` showed strong
  real ms/step wins; target PPL checks for these toggles were within noise. Re-measure
  with the same seed/context/settings before changing defaults.
- **W16 fill status:** `GLIMMER_Q8_W16=1` is rejected/default off for now due to the
  local unverified long-context prefill regression (~-8% at 128k, ~-14% at 262k),
  consistent with the 1-chunk underfill of W16 prefill blocks (64 blocks for 512 rows
  on an RTX 4090 with 128 SMs). The patch's W16-only `__syncwarp()` final `s_vmax`
  read fix is active whenever `GLIMMER_Q8_W16=1` (even with fill off, where the chunk
  schedule is unchanged); `GLIMMER_W16_PREFILL_FILL=1` adds the unmeasured chunk-fill
  schedule and is an unmeasured candidate to revisit it; keep `GLIMMER_Q8_W16` off
  until it is measured (Q8_W16 PPL is also still pending).
- **GSQ-RCO IQ3_XXS overall:** performance is still far below INT4 — current
  ~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k vs INT4 ~5.8k/4.45k/3.38k — and
  further optimization is required. The three retained toggles remain default off;
  keep only measured wins and do not change defaults without accuracy, draft
  acceptance, and VRAM validation.

## Evaluation plan

1. **Load-only smoke test** on RTX 4090 with the pinned target + DFlash-2 draft (and
   optional `--with-mmproj`), `-lm mmap`/`--load-mode mmap`, `-fa on`, q8_0 KV, and
   `--spec-type draft-dflash --spec-draft-n-max 15`; confirm no assert/mis-fuse and
   inspect logs for expected selected paths. Keep each retained toggle off first.
2. **A/B benchmarks** with stock pinned llama.cpp vs patched builds at short, 32k,
   128k and 262k contexts (plus long/1M where feasible). Capture prefill/decode tok/s,
   draft acceptance, and VRAM. Write raw JSON untracked under `bench/results/` labels
   `gsq-stock` / `gsq-patched` (and per-toggle labels), then run
   `scripts/bench.py --compare gsq-stock gsq-patched`.
3. **Toggle matrix** one retained toggle at a time, then combined only when each is
   understood: `GLIMMER_IQ1M_MMQ`, `GLIMMER_IQ_TUNING`, and
   `GLIMMER_Q8_W16=1` + `GLIMMER_W16_PREFILL_FILL=1` (only with Q8 attention active).
   Also check `LLAMA_Q4U_UNSLOTH` on the draft.
4. **Accuracy/quality checks** with `llama-perplexity` (512/4096/16384 contexts,
   repository corpus, `-fa on`, q8_0 KV) and the GSQ card's task checks/acceptance
   comparison; compare against stock and the card's author-reported baseline. Do not
   change defaults without measured acceptance and quality.
5. **VRAM and inactive-path audit** for Q4_U-only paths and default INT4 regression
   checks; keep only measured wins and update measured tables only after runs exist.

## Manual test matrix

Run these manually on the RTX 4090 evaluation host; do not commit model files or raw
result JSON. Use the pinned files/draft/mmproj and a clean build for each row. Record
toolchain, commit, patch hashes, raw logs, and VRAM per run.

| Area | Concrete command / toggles | Acceptance criteria |
|---|---|---|
| Load smoke | `uv run glimmer-turbo-xt --model muse-glimmer-1.5-gsq-rco-iq3-xxs --with-mmproj --run` (or `llama-server -m ... --mmproj ... --load-mode mmap -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-dflash --spec-draft-n-max 15`), all retained toggles unset | Loads target + DFlash2 draft without asserts/OOM; logs show IQ3_XXS/IQ4_XS target, DFlash2 selector/conv, expected attention/tree paths; a short prompt completes. |
| Existing quantization-agnostic patches | Default patched build vs stock at short/32k/128k/262k (`scripts/bench.py` labels `gsq-stock`/`gsq-patched`); enable `GLIMMER_Q8_ATTN`, `GLIMMER_LONGCTX`, `GLIMMER_CONCURRENCY`, chat cache and tree settings individually | Parser/template, mask-free attention, chat cache, server/loop and (on Windows) mmap/WorkingSet work; no crash; record prefill/decode/acceptance/VRAM; keep only measured gains. |
| Q4_U inactive audit | `LLAMA_Q4U_UNSLOTH` unset and `=1`; inspect target tensor types (61/313 IQ3_XXS, IQ4_XS head, four Q4_K tensors) and logs for `GLIMMER_U4_P2`, `GLIMMER_SM89_U4`, `GLIMMER_U4_S8`, `GLIMMER_DFLASH_CONV_Q` | Q4_U-only paths do not trigger for target/draft unless uniform Q4_K rules apply; `LLAMA_Q4U_UNSLOTH=1` is measured on the non-uniform draft (expected no conversion); no assert/mis-fuse. |
| `GLIMMER_IQ1M_MMQ=1` | Run stock vs `=1` with `--spec-draft-n-max 15` at short/tree-verification and prefill batch sizes; `llama-perplexity` 512/4096/16384; optionally compare a separate build made with the compile-time/CMake option `-DGGML_CUDA_FORCE_MMQ=ON` (not an environment variable; checked after `turing_mma_available(cc)`, so a no-op for sm_89 dense IQ paths; MMVQ is still checked before MMQ for `ne11 <= 8`; `GGML_CUDA_FORCE_CUBLAS` is likewise compile-time) | On sm_89/Turing-MMA, both small-batch/tree (`ne11 < 64`) and dense large prefill (`ne11 >= 64`) use MMQ through `turing_mma_available`; the `ne11 < 64` limitation applies only in non-Turing fallback paths. Outputs/PPL match baseline within expected precision; measure prefill/tree tok/s and VRAM. |
| `GLIMMER_IQ_TUNING=1` | On active sm_89 4090 (and confirm 3090/non-sm89 stays unchanged), compare `=1` vs unset on IQ2/IQ3 tensors at tree-verification batches; run PPL and backend-op tests if built | Few-row MMQ is selected only on sm_89 with the toggle; results match baseline; measure decode/tree/prefill tok/s and VRAM; non-sm89/default path unchanged. |
| `GLIMMER_Q8_W16=1 GLIMMER_W16_PREFILL_FILL=1` | On active sm_89 4090, compare `GLIMMER_Q8_W16=1 GLIMMER_W16_PREFILL_FILL=1` against `GLIMMER_Q8_W16=1` and baseline at 32k/128k/262k prefill (`n_rows` 512 typical, e.g. `--batch-size 512`); verify non-W16/default paths unchanged, with `GLIMMER_Q8_W16=1` and fill off the chunk schedule is unchanged but the W16 `__syncwarp()` fix is active; with the fill toggle enabled non-sm89 (or active sm_89 with `GLIMMER_SM89_ATTN=0`) uses baseline `nsm=82` (not unaffected; may choose a different chunk count, e.g. at `n_rows=512`/`nsm=82` it selects 5 chunks), `GLIMMER_SM86_PREFILL_CHUNKS=N` precedence, PPL/logit parity, and `git apply` chain | At `n_rows=512` on RTX 4090, 2 chunks/128 blocks instead of 1 chunk/64 blocks; the W16-only `__syncwarp()` final `s_vmax` read fix is active whenever `GLIMMER_Q8_W16=1` (including with fill off) and requires normal nvcc compile (header-only change, no new `.cu`/kernel); non-W16/default paths and W4/W8 are unchanged, the chunk schedule is unchanged with fill off, non-sm89 (or active sm_89 with `GLIMMER_SM89_ATTN=0`) with toggle enabled keeps baseline `nsm=82`, `GLIMMER_SM86_PREFILL_CHUNKS` still wins; measure prefill tok/s and VRAM; keep off unless measured win. |
| Draft/tree/drafter/OPT2/Unsloth | Sweep `SPEC_TREE_N`/`SPEC_TREE_GROW`/`--spec-draft-n-max` (e.g. 7/15/23); `GLIMMER_OPT2=1` with `GLIMMER_DFLASH_PARTIAL_MAX` 16/64; `LLAMA_Q4U_UNSLOTH=1`; compare `DRAFTOPT=0` and default | Record acceptance vs speed trade-off; no tuning regressions; `DRAFTOPT=0` disables partial/lattice/other draft optimizations as expected; keep only measured defaults. |
| Server/KV/VRAM/longctx/multimodal | Run `-fa on`, q8_0 KV, `-np 2`+`GLIMMER_CONCURRENCY=1`, `GLIMMER_LONGCTX=1` Q4_1 global + q8_0 SWA KV, `GLIMMER_Q8_ATTN`, `GLIMMER_Q8_W16`, `GLIMMER_W16_PREFILL_FILL`, `GLIMMER_W16_DBUF`, `GLIMMER_S1_ATTN`, `GLIMMER_CHAT_CACHE`, `--glimmer-*` flags; multimodal prompt with `--with-mmproj`; measure `nvidia-smi` VRAM | Server stays stable under concurrency/long context; Q4_1 KV only with required toggles; multimodal output correct; compare VRAM and tok/s against baseline and keep only wins. |
| Default INT4 regression + suite | Run existing `muse-glimmer-1.5-int4` benchmark/smoke with all new toggles unset; run `git apply` 18-patch chain check, `uv sync --locked`, ruff, format, ty, pytest, py_compile, remove-checkout-token script | Default INT4 set and 15 existing patches unchanged when toggles are off; three GSQ patches remain default off; all automated gates pass; no model downloads in tests. |

## Validation checklist and known limitations

- `git apply --check` and reverse-check all 18 patches in order against
  `e922afc6eaafefa3aafe1ef5a806643171b46841`.
- `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run ty check`, `uv run pytest --cov --cov-report=term-missing`.
- **Not performed here:** CUDA compilation (`nvcc`/CMake), CUDA runtime execution, GPU
  benchmarks, model loading, perplexity/task accuracy, and real draft acceptance. These
  remain required before keeping any patch enabled by default.
- Static limitations: the #36354 shared-path sign port is documented as not wired to
  preserve default-off identity; the W16 prefill fill patch combines the default-off
  chunk schedule (only W16 prefill `n_rows >= 256` with Q8 attention active, capped at
  8 chunks; existing single-chunk schedule when fill off) with a W16-only `__syncwarp()`
  final `s_vmax` read fix (active whenever `GLIMMER_Q8_W16=1`, even with fill off;
  W4/W8/non-W16 behavior unchanged), still requiring manual nvcc compile and benchmark
  validation; the IQ1_M MMQ patch does not change the MMQ-vs-cuBLAS selection policy
  and leaves non-Turing fallback paths unchanged; overall GSQ-RCO IQ3_XXS performance
  remains far below INT4 and further optimization is required.
