# glimmer-turbo

[![Sponsor](https://img.shields.io/badge/Sponsor-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/NevermindNilas)

Muse Glimmer 1.5 30B on one 24 GB NVIDIA card, 1.7 to 2.1 times as fast as stock llama.cpp, with less VRAM and without
changing what the model says.

It is a patch for a pinned version of [llama.cpp](https://github.com/ggml-org/llama.cpp), an installer and a benchmark
you can run yourself. You get the normal llama.cpp server: web UI and OpenAI-compatible API.

## Benchmarks

> **Provenance:** the inherited tables in this section come from upstream
> [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo) and
> are author-reported or community-reported, not independently verified in this fork.
> They were reported on an RTX 3090, Core i7-13700K, CachyOS Linux with CUDA 13.5.
> This fork pins llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` and upstream
> glimmer-turbo `d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98`, with the ordered patch
> series in `patches/series.json`. Runs recorded by `scripts/bench.py` store the
> GPU/VRAM and driver metadata detected by `nvidia-smi` (first GPU on multi-GPU hosts),
> optional `--cuda-version` and `--toolchain` metadata values supplied by the operator,
> commits and patch hashes, and the server's raw timing counters (including `cache_n`)
> alongside derived speeds in each result JSON file.
>
> **RTX 4090 baseline:** locally measured by the repository owner on 2026-12-30
> (3 seeds per context; not independently verified); results are recorded in the
> RTX 4090 baseline section below. The inherited RTX 3090 tables remain
> author/community-reported and unverified.

### RTX 4090 baseline — locally measured (2026-12-30)

Locally measured by the repository owner on 2026-12-30 with
`uv run scripts/bench.py` on Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64); not
independently verified. Raw result JSON files are untracked and gitignored in
`bench/results/stock.json` and `bench/results/patched.json`. Their metadata records
`attribution: "unverified"`, `verified: false`, and repository commit
`9dffcdf9eaf240ef55334ceb12732dd8ec27bf7a`.

- **Hardware and toolchain:** NVIDIA GeForce RTX 4090 (24,564 MiB, compute capability
  8.9), driver 621.47, CUDA 13.5, MSVC 19.52 with CUDA 13.5.
- **Pins:** llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841`; upstream
  glimmer-turbo `d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98`; the five baseline patches
  in `patches/series.json` at the time of the run (`glimmer-turbo.patch` `44e515ba`,
  `glimmer-w8-attn.patch` `94a7385f`, `glimmer-mask-free-attn.patch` `77a196d3`,
  `glimmer-chat-cache.patch` `6a8cbc4b`, `glimmer-spec-tree-args.patch` `0286530b`).
  The evaluation patches under `patches/sm89/` were added afterwards and were not
  part of this baseline measurement.
- **Settings:** `contexts` suite with nominal `32k`/`128k`/`262k` targets, 262,144-token
  context with q8_0 KV cache; actual `prompt_tokens` per request were 181 (`short`),
  31,467 (`32k`), 128,978 (`128k`) and 259,561 (`262k`). 3 seeds per context, up to
  700 generated tokens, temperature 1.0, top-p 0.95, top-k 64, `cache_prompt=false`.
  Both builds used `--spec-draft-n-max 15`; the patched build used the default tree
  settings `--spec-tree-n 32 --spec-tree-grow 0.01,0.5,0.8,0.1`.
- **Timestamps:** stock `2026-12-30T00:22:34Z`, patched `2026-12-30T00:37:42Z`.

| context (prompt tokens) | metric | stock | patched | patched vs stock |
|---|---|---|---|---|
| short (181 tokens) | prefill tok/s | 1,386 | 2,062 | 1.49× |
| short (181 tokens) | decode tok/s | 90 | 200 | 2.23× |
| short (181 tokens) | draft acceptance | 11.1% | 19.6% | +8.6 pp |
| 32k (31,467 tokens) | prefill tok/s | 3,229 | 4,064 | 1.26× |
| 32k (31,467 tokens) | decode tok/s | 126 | 262 | 2.08× |
| 32k (31,467 tokens) | draft acceptance | 20.9% | 30.0% | +9.1 pp |
| 128k (128,978 tokens) | prefill tok/s | 2,681 | 3,233 | 1.21× |
| 128k (128,978 tokens) | decode tok/s | 114 | 198 | 1.73× |
| 128k (128,978 tokens) | draft acceptance | 21.8% | 35.7% | +13.9 pp |
| 262k (259,561 tokens) | prefill tok/s | 2,139 | 2,540 | 1.19× |
| 262k (259,561 tokens) | decode tok/s | 82 | 208 | 2.54× |
| 262k (259,561 tokens) | draft acceptance | 17.2% | 42.4% | +25.2 pp |
| run (after benchmark) | VRAM used (MiB) | 21,278 | 19,980 | -1,298 MiB (0.94×) |

Speeds are pooled across the 3 seeds per context (total tokens / total time; draft
acceptance is accepted / drafted); `patched vs stock` ratios and percentage-point
changes use unrounded values. VRAM is the run-level `nvidia-smi` value after the
benchmark, not per context. The patched build was faster in both prefill and decode at
every measured context and used 1,298 MiB less VRAM.

RTX 3090, Core i7-13700K, CachyOS Linux, 2026-12-19. The card has a mild tune (custom voltage curve, 365 W limit, memory at
10,126 instead of 9,751 MHz) that was the same in every run, so a stock card will be a little slower in all columns. A desktop
and a browser were open during the public test. All columns use the same llama.cpp commit, the same
official INT4 model and drafter files, 262,144 tokens of context with a q8_0 cache, and the sampling Meta recommends
(temperature 1, top-p 0.95, top-k 64). Speeds are generated tokens per second, without prompt reading.

### Fixed public prompts (`scripts/bench.py`) — author-reported (unverified)

| prompt | no drafter | stock | glimmer-turbo |
|---|---|---|---|
| write code | 46 | 103 | **176** |
| edit code | 46 | 133 | **253** |
| explain code | 45 | 132 | **230** |
| math | 47 | 165 | **301** |
| JSON | 47 | 132 | **221** |
| shell script | 47 | 104 | **158** |
| prose | 47 | 79 | **133** |
| advice | 47 | 81 | **131** |
| long context (about 90,000 characters of C++) | 41 | 156 | **272** |
| **all tokens / all time** | **46** | **113** | **192** |
| median answer | 47 | 128 | 214 |
| tokens per step | 1 | 3.37 | 4.32 |
| milliseconds per step | 21.8 | 29.8 | 22.5 |
| prompt reading (tokens per second) | 1433 | 1393 | 1710 |
| server VRAM (MiB) | 16,940 | 19,150 | 17,688 |

"Stock" uses the drafter with the best setting we found for it (probabilistic drafts of 7 tokens). 3 answers per prompt, up
to 700 tokens each, pooled over 3 runs of glimmer-turbo (200, 178 and 198 tokens per second: an active desktop takes GPU time)
and 2 of stock (113 and 113). The column without a drafter has 1 answer of up to 500 tokens, from an earlier session. Raw numbers were not committed to this repository.

The inherited stock column used the older 7 draft tokens setting. Current
`glimmer-turbo-xt` launches both stock and patched builds with `--spec-draft-n-max 15`,
so stock-versus-patched runs recorded with `scripts/bench.py` are internally consistent
but will not exactly reproduce that inherited stock column.

The VRAM of glimmer-turbo in both tables was measured again on 2026-12-21, after a 20,000 token prompt, because
`GLIMMER_MASK_FREE` lowered it (from 17,882 and 20,178). The speeds are from 2026-12-19. The faster prompt
reading of 2026-12-22 (see below) adds about 30 MiB.

### The same benchmark on someone else's card — community-reported (unverified)

Reported by a user in December 2026: another RTX 3090 in a home server without a desktop (Ryzen 9 7940HS), the benchmark helper
with 3 answers per prompt, and an uncensored INT4 version of the model instead of Meta's file. I did not run or check this myself.

| prompt | table above | their run |
|---|---|---|
| write code | 176 | 184 |
| edit code | 253 | 274 |
| explain code | 230 | 231 |
| math | 301 | 277 |
| JSON | 221 | 241 |
| shell script | 158 | 162 |
| prose | 133 | 122 |
| advice | 131 | 132 |
| long context | 272 | 340 |
| **all tokens / all time** | **192** | **195** |
| median answer | 214 | 226 |
| tokens per step | 4.32 | 4.11 |
| milliseconds per step | 22.5 | 21.1 |
| prompt reading (tokens per second) | 1710 | 1884 |

### Coding agent replay — author-reported (unverified)

24 real turns of one coding agent session, 7,000 to 37,000 tokens of context, 524,288 tokens of cache, top-k 20, with a
small LoRA adapter loaded. The session is private, so you cannot repeat this one.

| | stock (2 runs) | glimmer-turbo (4 runs) |
|---|---|---|
| median turn | 122 | 253 |
| all tokens / all time | 112 | 235 (single runs 228 to 244) |
| milliseconds per step | 30.8 | 22.1 |
| server VRAM (MiB) | 21,446 | 19,456 |

Stock here is the older, slower setting (greedy drafts of 7 tokens), so part of this gain is the better draft setting.

### Long contexts — author-reported (unverified)

Added 2026-12-22, measured on the same card. Before that, everything was tuned at 7,000 to 37,000 tokens.

| | before | now |
|---|---|---|
| writing at 118,000 to 146,000 tokens (tokens per second) | 137 | 150 |
| reading a 118,000 token prompt (tokens per second) | 1363 | 1444 |

Single runs on a private text, with a small LoRA adapter and the image projector loaded. The two writing runs gave different
answers, so the first line is uncertain: a simulation on recorded drafts gives less than +1 % at 65,000, +4 % at 131,000 and
+6 % at 200,000 tokens, and no change at 16,000.

**What to expect:** predictable text (code, edits, tool calls, math) gains most. Stories and open advice are slower on
every setup, because the drafter guesses fewer words correctly. Single runs vary by 5 to 10 %.

## Setup

You need:

- Linux with an NVIDIA card of 24 GB. Tested on the RTX 3090 only. RTX 30 and newer should build, but the kernels are tuned
  for the 3090. AMD and WSL are untested.
  Native Windows 11 support is **not yet validated** for this 15-patch stack. The build configuration includes portable AVX2 flags
  (`GGML_NATIVE=OFF`, `GGML_AVX=ON`, `GGML_AVX2=ON`, AVX512/VBMI/VNNI/BF16 and AVX_VNNI off),
  `-DLLAMA_OPENSSL=OFF` (no OpenSSL DLL dependency; HTTPS/TLS features in llama-server/llama-common are disabled on
  Windows, while HTTP/local use is unaffected), CUDA runtime DLL staging from `<CUDA_HOME>/bin/x64` then
  `<CUDA_HOME>/bin`, and the Windows mmap/WorkingSet reduction in `patches/windows/glimmer-windows-mmap.patch`
  (adapted from ApatheticMioz/glimmer-turbo-win). ApatheticMioz also maintains an unofficial Windows build:
  [glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win).

  Manual Windows validation checklist (pending for this stack):
  1. Build from a clean checkout with `uv run glimmer-turbo-xt --from-source` (or `--from-source --arch 89`).
  2. Check `dist\llama-server.exe --version` and `dist\llama-server.exe --list-devices`.
  3. Load the exact INT4 model and DFlash-2 drafter with `--load-mode mmap`, q8_0 KV cache, and
     `--spec-type draft-dflash`; confirm Q4_U is active in the server logs and WorkingSet is reduced (for example,
     compare `Get-Process llama-server | Select-Object WorkingSet64` or Task Manager).
  For the TITAN RTX (Turing, RTX 20 generation) there is an unofficial, experimental Linux port by munggae-dev:
  [glimmer-turbo-sm75](https://github.com/munggae-dev/glimmer-turbo-sm75). I have not tested it.
- A recent NVIDIA driver and the CUDA toolkit (tested with CUDA 13.5), plus `git`, `cmake`, `curl` and a C++ compiler
  - Arch: `sudo pacman -S --needed cuda cmake git base-devel`
  - Ubuntu: install CUDA from [NVIDIA](https://developer.nvidia.com/cuda-downloads), then `sudo apt install build-essential cmake git curl`
- About 19 GB of disk space for the default INT4 set (the opt-in GSQ-RCO set adds ~16.57 GB; see Model sets)

```bash
git clone https://github.com/NevermindNilas/glimmer-turbo && cd glimmer-turbo
./install.sh     # fetches and patches llama.cpp, builds it (about 6 minutes on a 13700K), downloads 17.6 GB of model files
./run.sh         # starts the server
```

Open http://127.0.0.1:8080 for the chat page. For other programs, use:

- Base URL: `http://127.0.0.1:8080/v1`
- Model: `muse-glimmer-1.5-30b`
- API key: anything

Already have the two model files? `MODELS=/path/to/folder ./install.sh`, and the same for `run.sh`.

### Options

| setting | default | meaning |
|---|---|---|
| `CTX` | 262144 | context size. 524288 also fits in 24 GB (about 19.5 GB for the server). Lower it if VRAM is short |
| `PORT` | 8080 | |
| `TREE` | 1 | 0 uses a plain chain of drafts instead of a tree |
| `MODELS` | `./models` | folder of the model files |
| `GLIMMER_ATTN_W8` | 0 | 1 uses a different attention schedule for long contexts (by ApatheticMioz), same output. Measured 1 to 4 % faster on two other RTX 3090s and 2 to 6 % slower on mine, so try both |
| `GLIMMER_MASK_FREE` | 1 | compares token positions on the GPU instead of storing a large attention mask (by ApatheticMioz), same output. Saves about 700 MB of VRAM at 524288 context, less at smaller sizes. 0 turns it off |
| `GLIMMER_CHAT_CACHE` | 1 | for several chats with a long shared system prompt: keeps them in the prompt cache so that switching between them reads less again. 0 uses llama.cpp's cache rules |

To keep chats over a restart of the server, create a private folder once with `mkdir -p -m 700 ~/.cache/glimmer-prompts`, then use
`./run.sh --cache-disk ~/.cache/glimmer-prompts --cache-disk-max-size 6144`. Stop the server with Ctrl+C (once) and it saves them;
closing the terminal does not. The next start loads them instead of reading them again (42,000 tokens: about 1 instead of 24
seconds). This is an experimental llama.cpp option, off by default because the files hold the text of your chats (about 0.5 to 2 GB
each). They stay there until the size limit removes the oldest ones, so delete them yourself if you do not want them kept. It only
helps on the same day, because the system prompt holds the date.

Anything else goes to llama-server, for example `./run.sh --lora adapter.gguf --host 0.0.0.0`. There is no password by
default, so add `--api-key` before opening it to a network.

### Run the benchmark

The benchmark helper runs against an already running llama-server; it does not start or
configure the server. From the repository checkout, install the locked environment once:

```bash
uv sync --locked
```

On Windows, keep `--work-dir` and `--dist-dir` paths short (for example
`C:\gtx\work` and `C:\gtx\dist`), and pass `--models-dir DIR --yes` to reuse
already-downloaded pinned model files without interactive prompts.

Start the stock server in the first terminal. `uv run glimmer-turbo-xt --stock --run` is
a foreground server that builds or rebuilds the stock build when the mode changes; wait
until the server reports the model loaded:

```bash
uv run glimmer-turbo-xt --stock --run
```

In a second terminal, record the stock baseline. `--cuda-version` and `--toolchain` are
optional metadata flags (they are not detected automatically); GPU, VRAM and driver
metadata is read with `nvidia-smi` (first GPU on multi-GPU hosts; use `--no-nvidia-smi`
or `--gpu-label` to override):

```bash
uv run scripts/bench.py stock \
  --variant stock \
  --cuda-version 13.5 \
  --toolchain "GCC 15, CUDA 13.5"
```

Stop the stock server with Ctrl+C, then start the patched build in the first terminal.
Switching between `--stock` and patched rebuilds the binary and restarts the foreground
server; wait for the model to load again:

```bash
uv run glimmer-turbo-xt --run
```

Record the patched baseline and print the comparison in the second terminal:

```bash
uv run scripts/bench.py patched \
  --variant patched \
  --cuda-version 13.5 \
  --toolchain "GCC 15, CUDA 13.5"
uv run scripts/bench.py --compare stock patched
```

By default the `contexts` suite measures a `short` prompt and prompts sized for `32k`,
`128k` and `262k` context windows. Use `--contexts 32768,131072` (for example) to run a
subset or different context sizes, or `--suite fixed` for the eight static fixed prompts
plus the `long context` prompt when a local `llama.cpp` checkout is present. The helper
looks for `llama.cpp/src/llama-kv-cache.cpp` under `llama.cpp/` and
`.glimmer/work/llama.cpp/`; use `--llama-source-dir DIR` to point at another checkout,
otherwise `long context` is skipped with a warning. Prompts are sized to fit the server
context reported by `/props` while leaving room for `--max-tokens`; targets that do not
fit are skipped with a warning, and each result records the actual `prompt_tokens`
reported by the server. Results are written to `bench/results/<label>.json` (untracked
and gitignored) and include the provenance metadata described above.

### Problems

- **Out of memory at start:** close other programs that use the GPU (games, browsers), or use `CTX=65536 ./run.sh`.
- **nvcc not found:** `NVCC=/path/to/cuda/bin/nvcc ./install.sh`
- **Build fails:** the reason is in `build.log`. With less than 16 GB of RAM use `JOBS=2 ./install.sh`.
- **Download stopped:** run `./install.sh` again, it continues where it left off.

## Model sets

The default model set remains `muse-glimmer-1.5-int4` (Meta INT4 target and DFlash-2
draft), and existing Unsloth Q4_K support via `LLAMA_Q4U_UNSLOTH=1` is unchanged. The
opt-in GSQ-RCO IQ3_XXS set is:

### GSQ-RCO IQ3_XXS (`muse-glimmer-1.5-gsq-rco-iq3-xxs`)

Repository `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`, pinned revision
`910b6e20c9764098ef08b708df2e2be98a3c8394`:

| Role | Filename | Size (bytes) | SHA-256 |
|---|---|---:|---|
| target | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 12,627,774,976 | `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762` |
| draft | `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1,883,988,992 | `0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745` |
| mmproj (optional) | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2,055,298,080 | `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` |

- **License and credit:** the quantized weights inherit Apache-2.0 and
  [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)
  from `Muse-Glimmer-1.5-30B`. GSQ and RCO were developed by the Deep Algorithms and
  Systems Lab (DASLab, GitHub IST-DASLab) at ISTA:
  [GSQ paper](https://arxiv.org/abs/2604.18556) / [code](https://github.com/IST-DASLab/GSQ),
  [RCO paper](https://arxiv.org/abs/2605.00649) / [code](https://github.com/IST-DASLab/RCO).
  Model weights are not included in this repository.
- **Run:** `uv run glimmer-turbo-xt --model muse-glimmer-1.5-gsq-rco-iq3-xxs --with-mmproj --run`
  (omit `--with-mmproj` for text-only use; the Q8_0 mmproj is pinned as the optional
  `mmproj` role).
- **Disk usage:** these three GSQ files add ~16.57 GB (target 12.63 GB + draft 1.88 GB +
  Q8_0 mmproj 2.06 GB) in the same models directory; keeping both INT4 and GSQ sets needs
  ~34 GB, or use `--models-dir`/cleanup to separate them.
- **Model-set reuse:** the last named model set and its `--with-mmproj` choice are
  recorded in state and reused by a bare `--run`; pass `--model muse-glimmer-1.5-int4` to
  switch back to the INT4 set. Pass `--with-mmproj` when selecting a set to include its
  mmproj, or omit it for a text-only selection.
- **Compatibility audit:** both files use the standard `muse-glimmer` architecture and
  DFlash2 drafter supported by the pinned llama.cpp commit, so no patch port is needed
  merely to load them. Most patches are quantization-agnostic. The GSQ target has 61/313
  projection tensors at IQ3_XXS, an IQ4_XS output head, and only 4 Q4_K tensors; the
  separate GSQ draft is a standard **non-uniform** Q4_K quant. The `Q4_U` loader leaves
  both the target's Q4_K tensors and the draft on the normal Q4_K path unless
  `LLAMA_Q4U_UNSLOTH=1` applies (which still requires uniform-in-block Q4_K with
  `sc != 1`). With the retained GSQ toggles off, the Q4_U-only paths (`GLIMMER_U4_P2`,
  `GLIMMER_SM89_U4`, `GLIMMER_U4_S8`, Q4_U fusions) and the Q4_U DFlash partial LM-head
  are inactive. **GSQ-RCO IQ3_XXS performance is still far below INT4: current
  ~3.2k/2.7k/2.25k tok/s prefill at 32k/128k/262k vs INT4 ~5.8k/4.45k/3.38k, and
  further optimization is required.**
- **Evaluation and benchmark plan (RTX 4090):** compare stock versus patched builds at
  short, 32k, 128k and 262k contexts; record prefill, decode, acceptance and VRAM; write
  raw JSON untracked under `bench/results/` with labels such as `gsq-stock` and
  `gsq-patched` for `scripts/bench.py --compare gsq-stock gsq-patched`; run an accuracy
  check with `llama-perplexity` using the same setup as the measured table above
  (512/4096/16384 contexts, repository corpus, `-fa on`, `q8_0` KV); optionally cover long
  context and multimodal (`--with-mmproj`) paths. Keep only measured wins.
- **Optimization spec and retained options:** the full evaluation plan, applicability
  matrix, and manual test matrix are in
  [`docs/gsq-rco-iq3-xxs-spec.md`](docs/gsq-rco-iq3-xxs-spec.md). Three independent,
  default-off `patches/gsq/*.patch` options are appended after the existing 15 patches
  (18-patch series):
  - `GLIMMER_IQ1M_MMQ=1` adds IQ1_M to the MMQ-supported types/configs
    (`patches/gsq/glimmer-iq1m-mmq.patch`). On sm_89/Turing-MMA devices
    `ggml_cuda_should_use_mmq` already returns true via `turing_mma_available` before the
    `ne11 < 64` fallback rule, so dense large prefill `ne11 >= 64` uses MMQ too once
    IQ1_M is enabled; the `ne11 < 64` limitation applies only in non-Turing fallback
    paths. The patch does not change the MMQ-vs-cuBLAS selection policy itself.
  - `GLIMMER_IQ_TUNING=1` enables active sm_89 few-row MMQ for
    IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (`patches/gsq/glimmer-iq-sm89-tuning.patch`); adapted
    from llama.cpp PR #36331, with PR #36354 sign arithmetic folded into the new opt-in
    decoders; non-sm89 and default paths stay unchanged.
  - `GLIMMER_Q8_W16=1` with `GLIMMER_W16_PREFILL_FILL=1` enables the W16 prefill chunk
    fill schedule and the W16-only final `s_vmax` `__syncwarp()` read fix
    (`patches/gsq/glimmer-w16-prefill-fill.patch`) built on the `so_attn_chunks` logic
    from `patches/sm89/glimmer-sm89-4090.patch`. `GLIMMER_Q8_W16` is an existing toggle
    from the base 15-patch stack; the GSQ patch adds the opt-in fill schedule and the
    W16 `__syncwarp()` fix. The chunk schedule only matters with `GLIMMER_Q8_W16=1`, Q8
    attention active, and W16 prefill `n_rows >= 256`; default off returns the existing
    single-chunk W16 schedule, and `GLIMMER_SM86_PREFILL_CHUNKS=N>0` still overrides.
    Active sm_89 with `GLIMMER_SM89_ATTN` enabled (default) uses the actual SM count
    (`device_nsm`); non-sm89 or `GLIMMER_SM89_ATTN=0` keeps baseline `nsm=82`, and it
    selects the smallest chunk count up to 8 minimizing `ceil(groups*chunks/nsm)/chunks`;
    at `n_rows=512` on an RTX 4090 this is 2 chunks/128 blocks instead of 1 chunk/64
    blocks. The `__syncwarp()` fix applies whenever the W16 opt-in path is active
    (`GLIMMER_Q8_W16=1`), even with `GLIMMER_W16_PREFILL_FILL` unset/off; the chunk
    schedule is unchanged with fill off and W4/W8/non-W16 paths are unchanged.
    Header-only change (`smallops-fattn.cuh`; no `.cu` file or new kernel); still
    requires manual nvcc compile, PPL/logit parity, and 32k/128k/262k prefill A/B;
    non-W16/default behavior is unchanged.

  All three retained GSQ toggles default off. Locally, `GLIMMER_IQ_TUNING=1` and
  `GLIMMER_IQ1M_MMQ=1` showed strong real ms/step wins and target PPL checks were within
  noise (unverified local observations; re-measure before changing defaults).
  `GLIMMER_W16_PREFILL_FILL=1` remains an unmeasured candidate to revisit
  `GLIMMER_Q8_W16`, whose local long-context prefill regression (~-8% at 128k,
  ~-14% at 262k) is consistent with 1-chunk underfill; keep `GLIMMER_Q8_W16` off until
  measured. Keep only measured wins on RTX 4090 and do not treat the retained toggles as
  validated until the manual test matrix and evaluation plan have run. Existing stack
  evaluation topics — draft-tree/drafter toggles
  (`SPEC_TREE_N`/`SPEC_TREE_GROW`/`--spec-draft-n-max`/`DRAFTOPT`) and
  server/KV/VRAM experiments (`GLIMMER_LONGCTX`, `GLIMMER_CONCURRENCY`, Q8/Q4_1 KV,
  chat cache, `--glimmer-*` flags) — remain documented in the spec.

## How it works

- **Smaller, faster weights.** Every block of 256 weights in Meta's INT4 file uses a single scale and offset, but the format
  stores eight. The patch checks this while loading, keeps the same values in 133 instead of 144 bytes and multiplies them
  on the GPU's INT4 tensor cores. One pass over 16 tokens drops from 31 to 19 ms, and 1.1 GB of VRAM is freed.
  This works with every `-lm` load mode. Before 2026-12-24, `-lm none`, `mlock` and `dio` turned it off without a warning, so
  update (`git pull`, then `./install.sh`) if you use one of them.
- **A tree of guesses instead of a chain.** The drafter's scores give several likely continuations. The model checks 16
  to 32 of them in one pass (often only 8 at long contexts, where each one costs more) and keeps the longest correct path.
- **Less overhead.** Fused kernels for attention on the q8_0 cache, norms and the drafter, and top-k on the GPU.

## Does it change the output?

It is built not to, and this is what was tested:

- All 113.5 million weight blocks of the model and the drafter were read back from the GPU and match the file exactly.
- Over the whole model, the output is closer to a high-precision reference than stock: average KL divergence 0.00044 against
  0.00104 on one text and 0.00006 against 0.00038 on another. Single values inside a layer can still be less exact than
  stock in rare cases (about 0.5 % of synthetic worst-case columns). `GGML_CUDA_U4_BITS=16` is more exact and about 3 % slower.
- A drafted token is accepted or replaced by a rule that gives exactly the model's own distribution. Statistical tests on
  the real code (up to 200,000 trials per setting) found no difference from plain sampling.

The same seed does not give the same text as stock llama.cpp, because random numbers are used in a different order.

## Data in the patch

Two small tables were tuned on recorded coding agent sessions: how to grow the draft tree, and a shortcut for the drafter's
output layer (averages and six main directions of its hidden state). They contain no text, and they affect speed only.

## Limits

- One request at a time gets the full speed. With `-np 2` or more the server falls back to plain drafts.
- The Q4_U-specific fast paths are written for Muse Glimmer 1.5 INT4 with its DFlash2 drafter and a q8_0 cache; other
  quantizations such as GSQ-RCO IQ3_XXS use the compatible standard paths documented under Model sets.
- Images and video only got a quick test (one image, one short video, both read correctly). They need an `mmproj` file;
  the default INT4 installer does not download Meta's file, while the GSQ-RCO model set can fetch its Q8_0 mmproj with
  `--with-mmproj`. For the INT4 file use `./run.sh --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload`. This reads
  pictures on the CPU, which is slow (20 seconds for one image) but needs no extra VRAM.
- The longest context tested on the real server was about 146,000 tokens.
- 300 tokens per second is reached on some answers, not on average. Reading the weights once takes about 15 ms per step, so
  more needs a drafter that guesses better.

## Draft tree CLI flags

The patched `llama-server` and `llama-cli` expose the draft-tree settings through the common argument parser:

- `--spec-tree-n N`: number of draft tree nodes verified per step. It defaults to `32` when `draft-dflash` speculative
  decoding is active and to `0` otherwise; `0` or `1` disables trees, and values are clamped to `0..64`.
- `--spec-tree-grow a,b,c[,d]`: draft tree growth thresholds for 8, 16 and 24 nodes, with an optional fourth value for
  128k context. It defaults to `0.01,0.5,0.8,0.1`.

The `SPEC_TREE_N` and `SPEC_TREE_GROW` environment variables override the CLI values and defaults. The
`--spec-tree-grow` default applies whenever trees are active, including when trees are enabled only through
`SPEC_TREE_N` (previously an unset grow used zero thresholds). `GLIMMER_*` environment variables are honored by the
patched server.

`glimmer-turbo-xt --run` passes `--batch-size 1536` for every build and passes the tree flags explicitly for patched
builds; stock (`--stock`) builds omit the patched-only tree flags. Passthrough arguments after `--` are appended last, so
a later flag overrides a default; use `-- --batch-size N` to override the batch size. Because `--batch-size 1536` is on
the command line, an inherited `LLAMA_ARG_BATCH` no longer overrides it. The flags were verified against the pinned
llama.cpp commit `e922afc6eaafefa3aafe1ef5a806643171b46841`.

## RTX 4090 (sm_89) evaluation toggles

The patch series also carries adapted local ports of cross-platform evaluation
additions from [`shan-mx/glimmer-turbo-4090`](https://github.com/shan-mx/glimmer-turbo-4090)
and [`ApatheticMioz/glimmer-turbo-win`](https://github.com/ApatheticMioz/glimmer-turbo-win)
(see `NOTICE.md` for per-patch provenance), plus the local
`glimmer-runtime-flags.patch` for LM Studio CLI overrides. All eight existing
adapted patches stay in the series; losing or unmeasured candidates are available as
opt-ins.

On an **active sm_89 device**, the compiled defaults are the measured `comb-final-stack`
defaults: `GLIMMER_U4_P2` on (`auto`, >64 columns), `GLIMMER_Q8_ATTN` on,
`GLIMMER_Q8_W16` off, `GLIMMER_SM89_ATTN` on, and `GLIMMER_SM89_U4` on. Each can be
overridden with its environment variable or new CLI flag. P2 and the SM89 toggles are
device-gated (`cc == 890`), `GLIMMER_Q8_ATTN` defaults on only on an active sm_89
device (off on non-sm89), and `GLIMMER_Q8_W16` is off by default. **Non-sm89 devices
keep the previous behavior until #10.** `GLIMMER_LONGCTX` and Q4_1 KV remain opt-in;
all other added toggles (`GLIMMER_U4_S8`, `GLIMMER_OPT2`, `GLIMMER_DFLASH_CONV_Q`,
draft-tree `SPEC_TREE_GROW` retune, `GLIMMER_MASKFREE_SKIP`, concurrency/S1,
`GLIMMER_NOTHINK_PARSER`, `LLAMA_Q4U_UNSLOTH`, etc.) remain default off.

### Runtime CLI flags (LM Studio per-model overrides)

LM Studio 0.4.24+ per-model **"llama.cpp argument overrides"** pass llama-server CLI
flags, not environment variables. `glimmer-runtime-flags.patch` adds these flags to
`common/arg.cpp`, so `llama-server`, `llama-cli` and `llama-perplexity` accept them.
They map to the same runtime toggles as the `GLIMMER_*` environment variables; an
explicit flag overwrites any preexisting environment value, and environment variables
remain an app-wide fallback. CLI flags accept words (`auto`, `on`, `off`, `N`); direct
environment variables accept numeric `0`/`1` (and `auto` where supported), not `on`/`off`.
CLI flags and process environment variables apply per llama-server process before
model/context initialization and are intended for one server process per model (LM Studio
launches one per model); in-process repeated parsing, preset maps, and static caching are
not supported.

| CLI flag | Values | Runtime toggle mapping |
|---|---|---|
| `--glimmer-u4-p2` | `<auto\|on\|off\|N>` | `auto`/`on` -> `GLIMMER_U4_P2=auto`; `off` -> `0`; positive decimal `N` -> `N` (strict: signed/leading-zero/suffixed/invalid rejected) |
| `--glimmer-q8-attn` | `<auto\|on\|off>` | `auto` -> `auto` (enables on active sm_89 or with Q4_1 KV); `on` -> `1`; `off` -> `0` for `GLIMMER_Q8_ATTN` |
| `--glimmer-q8-w16` | `<on\|off>` | `on` -> `1`; `off` -> `0` for `GLIMMER_Q8_W16` |
| `--glimmer-sm89-u4` | `<auto\|on\|off>` | `auto` -> `auto`; `on` -> `1`; `off` -> `0` for `GLIMMER_SM89_U4` (device gating still applies) |
| `--glimmer-sm89-attn` | `<on\|off>` | `on` -> `1`; `off` -> `0` for `GLIMMER_SM89_ATTN` |
| `--glimmer-longctx` | `<on\|off>` | `on` -> `1`; `off` -> `0` for `GLIMMER_LONGCTX` |
| `--glimmer-kv-mode` | `<default\|longctx>` | `longctx` sets `GLIMMER_LONGCTX=1` and the cache params to Q4_1 global / Q8_0 SWA; `default` sets `GLIMMER_LONGCTX=0` and leaves other cache params unchanged; explicit later `-ctk`/`-ctv`/`-ctks`/`-ctvs` flags can override |

`--glimmer-kv-mode longctx` is the single VRAM-mode flag for LM Studio;
it requires the patched server (stock rejects it). There is no per-model environment-variable
mechanism in LM Studio: use LM Studio's per-model `overrideParameters` JSON for these
key/value pairs, and use environment variables only as an app-wide fallback:

```json
{
  "overrideParameters": {
    "--glimmer-kv-mode": "longctx",
    "--glimmer-u4-p2": "auto"
  }
}
```

Stock caveats and A/B notes:

- `uv run glimmer-turbo-xt --run` now gets the tuned sm_89 defaults above. The A/B
  baseline is obtained by explicitly opting out (for example
  `-- --glimmer-u4-p2 off --glimmer-q8-attn off --glimmer-q8-w16 off --glimmer-sm89-attn off --glimmer-sm89-u4 off`).
- `--stock` builds stock llama.cpp and **does not accept** patched-only flags
  (`-ctks`/`-ctvs`, `--spec-tree-n`/`--spec-tree-grow`, `--spec-draft-n-parallel`,
  `--spec-busy-max`, and all `--glimmer-*` flags including `--glimmer-kv-mode`);
  with `--stock` pass only flags that stock llama.cpp supports.
- The Linux `O_DIRECT` loader (`glimmer-dio-q4u.patch`) and the ported long-context
  draft-tree history shortcut (removed; the baseline full-prefix history compare is kept)
  are not included in this stack. The Windows mmap/WorkingSet reduction is included
  separately in `patches/windows/glimmer-windows-mmap.patch`.
- `glimmer-turbo-xt` CLI/config defaults and the default `SPEC_TREE_GROW` are
  unchanged.

| Primary toggle (default) | What it enables | Secondary toggles / notes |
|---|---|---|
| `GLIMMER_U4_P2` (default `auto` on active sm_89; off on non-sm89) | **Lossy** opt-3 sm_89 W4A8 S8-LOP3 big-tile prefill for Q4_U activations; measured default uses `ncol > 64` (threshold 65). Strict decimal parse: unset/empty -> `auto` (65); `0`/leading-zero/signed/suffixed/nonnumeric/invalid -> off; `auto`/`1` -> 65; `2` -> 64; integer >2 -> explicit min cols. Only active on an sm_89 active device (bounds-checked active `ctx.device`). | `--glimmer-u4-p2`; `GLIMMER_U4_P2_CHAIN=0` disables the fused ffn-down chain; explicit `GLIMMER_U4_P2=0` or `--glimmer-u4-p2 off` disables |
| `GLIMMER_SM89_U4` (default on active sm_89; explicit `0` disables; off on non-sm89) | Sm_89 tuned `u4_select` schedules and `ld.global.cs` evict-first weight loads for **small-column (`ncol <= 32`) Q4_U paths only**; prefill/large-column paths are unaffected. Only active on an sm_89 active device (other devices fall back); schedules target RTX 4090. | `--glimmer-sm89-u4`; `GLIMMER_U4_CS=0` disables `.cs` in all tuned branches (ncg 2/3/4); `GLIMMER_U4_SWIGLU`/`GLIMMER_U4_LORA`/`GLIMMER_U4_SMALL` default `4`/`2`/`2` (unrecognized numeric values use the branch's `default` schedule; negative `GLIMMER_U4_LORA` falls back to `2` on ncg 2 and `3` on ncg 4) |
| `GLIMMER_SM89_ATTN` (default on active sm_89; explicit `0` disables; non-sm89 baseline) | Dynamic attention chunks scaled from the **actual SM count of the active sm_89 device** (non-sm89 `device_nsm=0` keeps baseline 82-SM chunking) | `--glimmer-sm89-attn`; `GLIMMER_SM86_CHUNKS=0` bypasses the W=16 chunk schedule and uses the generic lane formula (still device-SM-scaled when `GLIMMER_SM89_ATTN` is on; only relevant when Q8 attention W=16 is active); `GLIMMER_SM86_PREFILL_CHUNKS=N`; `GLIMMER_S1_CHUNKS=N`, `GLIMMER_S1_TARGET=N` (unset uses the device-based default; explicit `0` yields 1 chunk) |
| `GLIMMER_Q8_ATTN` (default on active sm_89; off on non-sm89; explicit `0` disables) | Blockwise Q8 attention for Q8_0/Q4_1 KV caches; default is device-gated to an active sm_89 device. `auto` enables on active sm_89 or with Q4_1 KV; explicit `1`/nonzero enables on any device. | `--glimmer-q8-attn`; S1 and mask-free skip still require their own opt-in |
| `GLIMMER_Q8_W16` (default off; explicit nonzero enables) | Q8 blockwise W=16 decode schedule (unmeasured/losing candidate on the measured stack; local long-context prefill regression is consistent with 1-chunk underfill, so `GLIMMER_W16_PREFILL_FILL=1` — chunk-fill schedule plus W16 `__syncwarp()` final `s_vmax` read fix — is an unmeasured candidate to revisit it) | `--glimmer-q8-w16`; `GLIMMER_Q8_W16_MIN_ROWS=N`; `GLIMMER_W16_DBUF=1` (only instantiated for Q4_1 K+V; no-op for Q8_0 KV); `GLIMMER_W16_PREFILL_FILL=1` (GSQ patch; default off; chunk schedule only W16 prefill `n_rows >= 256` with Q8 attention active, capped at 8 chunks, `GLIMMER_SM86_PREFILL_CHUNKS` still wins; the W16-only `__syncwarp()` final `s_vmax` read fix applies whenever `GLIMMER_Q8_W16=1`, even with fill off; W4/W8/non-W16 paths unchanged). W=16 requires Q8 attention to be active |
| `GLIMMER_LONGCTX=1` (off) | Hybrid SWA/global KV cache types (`-ctks`/`-ctvs`), multi-sequence compact masks (also enabled by `GLIMMER_CONCURRENCY=1`), and opt-in Q4_1 KV cache support (Q4_1 requires `GLIMMER_LONGCTX=1` or `GLIMMER_CONCURRENCY=1`; an explicit `-ctk/-ctv q4_1` without either keeps the previous Q8_0-only baseline behavior) | `--glimmer-longctx`; `--glimmer-kv-mode longctx` sets `GLIMMER_LONGCTX=1` plus Q4_1 global / Q8_0 SWA cache types; `GLIMMER_MASKFREE_SKIP=1`/`auto` skips fully masked batches; `GLIMMER_S1_ATTN=1` enables S1 sparse decode (also needs Q8 attention + skip + `>=4` sequences); `GLIMMER_S1_BATCH=16\|32` |
| `SPEC_TREE_GROW=0.01,0.03,0.06` (unmeasured retune candidate; not default) | 4090-retuned draft-tree growth; no patch needed | Current runner default remains `0.01,0.5,0.8,0.1` |
| `GLIMMER_CONCURRENCY=1` (off) | Multi-slot speculative concurrency: draft slot cap, busy cutoff, draft sync/invalidation, single-sequence tree guards, prompt-cache atomicity, larger top-k row limit | `--spec-draft-n-parallel N` (`GLIMMER_DRAFT_NP`), `--spec-busy-max N` (`GLIMMER_SPEC_BUSY_MAX`) take effect only when `GLIMMER_CONCURRENCY=1`. When the busy limit is exceeded, a synced generating slot skipped from drafting loses its draft KV/state and does not resume speculation until a new prompt; pending drafts still verify. |
| `GLIMMER_NOTHINK_PARSER=1` (off) | Muse parser uses the user-recipient generation prompt only when the rendered prompt already ends with `<\|start\|>assistant to=user<\|message\|>`; the default Muse jinja template may not exercise this path | Default off preserves baseline parser behavior |
| `GLIMMER_OPT2=1` (off) | Opt-2 bundle without lossy weight/activation quantization: DFlash2 conv+norm fusion up to 64 rows (standalone BF16 matmul/norm remains <=16), partial LM-head up to 64 tokens (approximate draft-logits path; target verification remains exact), KV pad heuristic, graph-slot reuse, CUDA graph eviction 10s -> 600s | Overrides below require `GLIMMER_OPT2=1`: `GLIMMER_DFLASH_NORM_ROWS` (16..64, invalid/empty -> 64; without OPT2 baseline 16; DFlash2 conv+norm fusion path only, standalone BF16 matmul/norm remains <=16), `GLIMMER_DFLASH_PARTIAL_MAX` (strict parse, clamped 0..64; invalid/empty -> 64; 0 disables; without OPT2 baseline 16 and override ignored), `GLIMMER_KV_PAD` (with OPT2 on: empty/invalid -> heuristic; <=0 -> off/baseline; 1..255 -> heuristic; 256..65536 -> fixed padding rounded up; >65536 clamped to 65536 then rounded; without OPT2 ignored), `GGML_CUDA_GRAPH_EVICT_SEC` (5..86400 seconds, invalid -> 600; without OPT2 baseline 10s and override ignored) |
| `GLIMMER_DFLASH_CONV_Q=q8_0` (off) | **Lossy** BF16 `conv_proj` load-time quantization (`q8_0`/`q8`, or `q4u`/`q4`; default off keeps BF16). Explicit opt-in; accuracy caveat. | Invalid/empty/`0`/`bf16`/`off` keeps BF16 |
| `GLIMMER_U4_S8=1` (off) | **Lossy** IMMA S8 prefill for Q4_U activations (strict parse): unset/`0`/invalid -> off; `1`/`auto` -> cols >=64; `2` -> cols >=32; `3` -> cols >=16 | `GLIMMER_U4_S8_NCG=4\|8` (exact values; `0`/empty/`auto`/invalid -> auto/8); `GLIMMER_U4_NCG8=1`/`auto`/`2` opts into the retuned NCG8 schedule (exact values; `0`/unset/invalid -> off) |
| `GLIMMER_U4_P2=1` (see default row above) | Explicit opt-in value for the same opt-3 prefill path; on active sm_89 the default is already `auto` (>64 cols). | `GLIMMER_U4_P2_CHAIN=0` disables the fused ffn-down chain |
| `LLAMA_Q4U_UNSLOTH=1` (off) | Q4_U load support for uniform Q4_K blocks with `sc != 1` (non-Meta GGUFs such as Unsloth UD-Q4_K_XL / DFlash Q4_K_M) | Non-Meta GGUF only: no effect on the pinned Meta INT4 model; leave unset for evaluation |
| `GLIMMER_IQ1M_MMQ=1` (off) | GSQ-RCO option: adds IQ1_M to the MMQ-supported types/configs (`patches/gsq/glimmer-iq1m-mmq.patch`); on sm_89/Turing-MMA dense large prefill uses MMQ too via `turing_mma_available`; does not change the MMQ-vs-cuBLAS selection policy | Default off; baseline IQ1_M behavior unchanged when off; see Model sets and spec |
| `GLIMMER_IQ_TUNING=1` (off) | GSQ-RCO option: active sm_89 few-row MMQ for IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (`patches/gsq/glimmer-iq-sm89-tuning.patch`); adapted from llama.cpp PR #36331 with PR #36354 sign arithmetic in the new opt-in decoders | Default off; non-sm89 and default paths unchanged; see Model sets and spec |

### Measured RTX 4090 results (locally measured, unverified)

These results were measured locally on evaluation build `a293a6f` with the toggle stack
`GLIMMER_U4_P2=1 GLIMMER_Q8_ATTN=1 GLIMMER_Q8_W16=0 GLIMMER_SM89_ATTN=1 GLIMMER_SM89_U4=1`
(`baseline` is the same build with those toggles off; `final-stack-longctx` adds
`GLIMMER_LONGCTX=1` with Q4_1 global / Q8_0 SWA KV cache). Raw JSON remains untracked
in `bench/results/`. Hardware and toolchain are the same as the README RTX 4090 baseline:
Windows 11, RTX 4090 24,564 MiB, driver 621.47, CUDA 13.5, MSVC 19.52; llama.cpp
`e922afc6`, upstream glimmer `d5837e4`.

| Performance metric | baseline | final-stack | final-stack-longctx |
|---|---:|---:|---:|
| prefill 32k (tok/s) | 4183 | 5804 | 5807 |
| prefill 128k (tok/s) | 3365 | 4452 | 4452 |
| prefill 262k (tok/s) | 2651 | 3377 | 3365 |
| all prompt tok/s | 2921 | 3774 | 3765 |
| total ms/step | 21.68 | 20.52 | 20.57 |
| VRAM (MiB) | 20186 | 19938 | 19344 |
| decode total tok/s | 220 | 217 | 220 |
| acceptance (%) | 29.7 | 27.8 | 28.5 |

Prefill improves +29% total and ms/step improves -5.3% on the final stack; decode total
tok/s and acceptance vary with acceptance/token-stream noise. The long-context mode
keeps essentially the same performance at 19344 MiB VRAM.

Accuracy PPL (same repository corpus, `-fa` on, `-ctk/-ctv q8_0` unless longctx uses
Q4_1 global / Q8_0 SWA; local `llama-perplexity` target):

| context | baseline | final-stack | final-stack-longctx |
|---:|---:|---:|---:|
| 512 | 3.0561 +/- 0.10166 | 3.0602 +/- 0.10192 | - |
| 4096 | 2.7155 +/- 0.04632 | 2.7177 +/- 0.04638 | 2.7194 +/- 0.04641 |
| 16384 | 3.5856 +/- 0.06848 | 3.5866 +/- 0.06850 | 3.5860 +/- 0.06852 |

Differences are within standard error; PPL does not exercise draft/server paths.

S1 limitations: `GLIMMER_S1_ATTN=1` uses process-global `__device__` scratch and is
only safe with a single serialized CUDA context/stream (do not combine with
concurrent CUDA contexts/streams). It requires at least 4 concurrent sequences
(`n_seqs_unq >= 4`, e.g. `-np 4 --kv-unified`); the default single-sequence
`scripts/bench.py` sweep will not exercise it — use a concurrent client. Its host
prep cache is thread-local and invalidated when the graph changes or node order
moves backward.

Suggested RTX 4090 runs from one source build:

```bash
# default tuned run on active sm_89 (U4_P2 auto, Q8_ATTN on, Q8_W16 off, SM89_ATTN on, SM89_U4 on)
uv run glimmer-turbo-xt --run

# opt out of the tuned defaults (A/B baseline) with flags or env vars
uv run glimmer-turbo-xt --run -- --glimmer-u4-p2 off --glimmer-q8-attn off --glimmer-q8-w16 off --glimmer-sm89-attn off --glimmer-sm89-u4 off
GLIMMER_U4_P2=0 GLIMMER_Q8_ATTN=0 GLIMMER_Q8_W16=0 GLIMMER_SM89_ATTN=0 GLIMMER_SM89_U4=0 uv run glimmer-turbo-xt --run

# stock llama.cpp comparison (do NOT pass patched-only flags with --stock)
uv run glimmer-turbo-xt --stock --run

# VRAM long-context mode (patched build only): single flag, or equivalent env/cache flags
uv run glimmer-turbo-xt --run -- --glimmer-kv-mode longctx
GLIMMER_LONGCTX=1 uv run glimmer-turbo-xt --run -- -ctk q4_1 -ctv q4_1 -ctks q8_0 -ctvs q8_0

# unmeasured / losing candidates remain opt-in
GLIMMER_U4_S8=1 uv run glimmer-turbo-xt --run
GLIMMER_OPT2=1 uv run glimmer-turbo-xt --run
GLIMMER_OPT2=1 GLIMMER_DFLASH_CONV_Q=q8_0 uv run glimmer-turbo-xt --run
GLIMMER_NOTHINK_PARSER=1 uv run glimmer-turbo-xt --run
SPEC_TREE_GROW=0.01,0.03,0.06 uv run glimmer-turbo-xt --run
GLIMMER_Q8_W16=1 uv run glimmer-turbo-xt --run
GLIMMER_Q8_W16=1 GLIMMER_W16_PREFILL_FILL=1 uv run glimmer-turbo-xt --run
# GSQ-RCO IQ3_XXS retained opt-ins (default off)
GLIMMER_IQ1M_MMQ=1 uv run glimmer-turbo-xt --run
GLIMMER_IQ_TUNING=1 uv run glimmer-turbo-xt --run
GLIMMER_MASKFREE_SKIP=1 uv run glimmer-turbo-xt --run
GLIMMER_CONCURRENCY=1 uv run glimmer-turbo-xt --run -- -np 2 --kv-unified --spec-draft-n-parallel 2 --spec-busy-max 2
# S1 requires >=4 concurrent sequences; single CUDA context/stream only
GLIMMER_LONGCTX=1 GLIMMER_MASKFREE_SKIP=1 GLIMMER_S1_ATTN=1 uv run glimmer-turbo-xt --run -- -np 4 --kv-unified
```

## OpenCode configuration

The root `opencode.jsonc` pins the [cadre](https://github.com/lengors-labs/cadre) OpenCode plugin by release tag
(`github:lengors-labs/cadre#v1.1.0`). When a new cadre version is adopted, bump the tag in a dedicated pull request
(one PR per cadre version). The machine-local `.opencode/opencode.jsonc` override is ignored and never committed.

## Upstream sync

This repository is a fork of [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo).
Upstream changes are synced by merging, not with a dedicated sync script: fetch `upstream`, merge the chosen
upstream commit or `upstream/main` into a branch created from `rc`, and keep the project-specific files (for
example `src/`, `tests/`, `versions.json`, `patches/series.json` and the release workflows). Resolve conflicts
in `patches/glimmer-turbo/`, then update `patches/series.json` (paths, SHA-256, origin commit and
purpose/conflict lists) and `versions.json` (`glimmer_turbo.commit`) to match. Verify the ordered patch series
with `git apply --check` against the pinned llama.cpp commit (`llama_cpp.commit` in `versions.json`), then open
the sync as a pull request.

## Deviations

- **License:** this repository is a fork of the MIT-licensed `glimmer-turbo`; it keeps
  `LICENSE` (MIT) and `LICENSE.llama.cpp` instead of the organization's default The
  Unlicense, and `pyproject.toml` declares `MIT`.
- **Repository-specific directories:** `patches/` and `.github/` (organization
  and release files) sit at the repository root alongside `src/`.
- **Distribution:** prebuilt release artifacts are published via GitHub Releases; the
  package is not published to PyPI or as a container image.
- **Versioning:** package versions are derived at build time from git tags with
  `hatch-vcs` (using the `hatchling` build backend); the release pipeline remains
  tag-only and never commits version bumps. Preview tags are excluded from version
  derivation, so builds at preview commits report a dev version from the last
  non-preview tag.

## License

MIT, like llama.cpp (`LICENSE`, `LICENSE.llama.cpp`). Model weights are not included: the
default set comes from Meta's page and the optional GSQ-RCO IQ3_XXS set from IST-DASLab,
under Apache 2.0 and Meta's usage policy (see Model sets). This project is not affiliated
with Meta, IST-DASLab, or llama.cpp.
