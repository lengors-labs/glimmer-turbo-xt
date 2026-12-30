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
  glimmer-turbo `d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98`; five patches from
  `patches/series.json` (`glimmer-turbo.patch` `44e515ba`, `glimmer-w8-attn.patch`
  `94a7385f`, `glimmer-mask-free-attn.patch` `77a196d3`, `glimmer-chat-cache.patch`
  `6a8cbc4b`, `glimmer-spec-tree-args.patch` `0286530b`).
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
  For native Windows 11 there is an unofficial build by ApatheticMioz:
  [glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win). I have not checked its scripts or binaries.
  For the TITAN RTX (Turing, RTX 20 generation) there is an unofficial, experimental Linux port by munggae-dev:
  [glimmer-turbo-sm75](https://github.com/munggae-dev/glimmer-turbo-sm75). I have not tested it.
- A recent NVIDIA driver and the CUDA toolkit (tested with CUDA 13.5), plus `git`, `cmake`, `curl` and a C++ compiler
  - Arch: `sudo pacman -S --needed cuda cmake git base-devel`
  - Ubuntu: install CUDA from [NVIDIA](https://developer.nvidia.com/cuda-downloads), then `sudo apt install build-essential cmake git curl`
- About 19 GB of disk space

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
- The fast paths are written for Muse Glimmer 1.5 INT4 with its DFlash2 drafter and a q8_0 cache. Other models and settings
  run on normal llama.cpp code.
- Images and video only got a quick test (one image, one short video, both read correctly). They need Meta's `mmproj` file, which
  the installer does not download: `./run.sh --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --no-mmproj-offload`. This reads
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

MIT, like llama.cpp (`LICENSE`, `LICENSE.llama.cpp`). The model is not included: it is downloaded from
[Meta's page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) under Apache 2.0 with Meta's usage policy.
This project is not affiliated with Meta or with llama.cpp.
