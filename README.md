# NemoChonk Nano on AMD Strix Halo (`gfx1151`) via Gufo

This fork adds [experimental HIP masks and prefill graph reuse](docs/prefill.md) behind separate switches. The original performance figures below describe the upstream version.

See [gfx1151 kernel experiments](docs/gfx1151.md) for the optional Lightning Indexer, radix Top-K and masked attention patch, byte comparisons and HTTP benchmark.

A [Gufo](https://github.com/gufo-org/gufo) text-generation extension for Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / ~6.7B active) on AMD Strix Halo (`Ryzen AI MAX+ 395` / `Radeon 8060S` / `gfx1151`, 128 GiB unified LPDDR5X-8000, Fedora 44).

It keeps all 90.2B routed expert parameters in native packed `MXFP4`, quantizes the 4.95B dense linear weights to `Q8_0`, runs a standalone GGML `ROCm0` graph with `ggml-cuda` fusions enabled, adds **MTP depth-3** speculative decoding with 4-slot fused Gated DeltaProduct (GDP) state rollback, and supports the **30-layer Pixtral vision encoder** (`--mmproj`, `BF16`) with lazy encoding and prefix-cache reuse across images.

At 30.6k context, throughput moves from **326 tok/s prefill / 19.8 tok/s decode** (Vulkan `llama.cpp` baseline with BF16 dense weights and unchanged `MXFP4` experts) to **597 tok/s prefill / 41.4 tok/s decode**, peaking at **49.1 tok/s** on 3.2k retrieval. That headline jump combines backend (`Vulkan → ROCm 10.2 HIP`), dense quantization (`BF16 → Q8_0`), GGML kernel fusions, and MTP depth-3; comparing fused `Q8_0` trunk-only (`26.4 tok/s`) against `Q8_0 + MTP-3` (`41.4 tok/s`) isolates the MTP speedup.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bandwidth-and-speedup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/bandwidth-and-speedup-light.svg">
  <img alt="Estimated weight reads per decode token and 30.6k decode throughput on Strix Halo" src="docs/bandwidth-and-speedup-light.svg">
</picture>

---

## Quickstart

### Pinned dependencies

| Component | Source / Revision | Notes |
|---|---|---|
| Model checkpoint | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`9cd610c3f4de49ebdaed5ca745acee74757713d6`) | Text + `mtp_*` weights |
| GGML / converter fork | `fakerybakery/llama.cpp` branch `nemochonk` (`f5881805dfc627e110bec0ace485bb3abc010efb`) | Native Mistral 5 ops & Tekken v15 loader |
| Gufo runtime | `gufo-org/gufo` (`4b866ba6c57a04895e23dd10a449fb7618edc2fb`) + [patches/gufo-nemochonk.patch](patches/gufo-nemochonk.patch) | Adds `GUFO_BUILD_XRT_MODULE` & self-terminating tool syntax |
| ROCm SDK | `rocm==10.2.0` (`rocm-sdk-{core,devel,libraries,device-gfx1151}`) | Isolated Python venv (~1.65 GiB), no host ROCm changes |

### 1. Isolated ROCm 10.2 SDK

```bash
uv venv sdk --python 3.12
uv pip install --python sdk/bin/python rocm==10.2.0 \
  rocm-sdk-core==10.2.0 rocm-sdk-devel==10.2.0 \
  rocm-sdk-libraries==10.2.0 rocm-sdk-device-gfx1151==10.2.0

export ROCM_PATH="$PWD/sdk/lib64/python3.12/site-packages/_rocm_sdk_devel"
export HIP_PATH="$ROCM_PATH" HIP_PLATFORM=amd
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PWD/sdk/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$ROCM_PATH" HIPCXX="$ROCM_PATH/llvm/bin/clang++"
```

### 2. Build `llama.cpp` shared HIP libraries (`libggml.so`, `libllama.so`, `libmtmd.so`)

```bash
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/fakerybakery/llama.cpp f5881805dfc627e110bec0ace485bb3abc010efb
git -C llama.cpp checkout FETCH_HEAD
cmake -G Ninja -S llama.cpp -B hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build hip --target ggml ggml-base llama mtmd -j10
```

### 3. Convert trunk (`MXFP4` + `Q8_0`), export MTP sidecar, and export Pixtral `mmproj` (`BF16`)

```bash
# Trunk: ~53.4 GB (~7 min; repacks 56 MXFP4 expert tensors, quantizes 402 dense tensors to Q8_0)
python3 llama.cpp/convert_hf_to_gguf.py --mistral-format --outtype q8_0 \
  --outfile ~/models/NemoChonk-Nano-MXFP4-Q8_0.gguf \
  ~/models/NemoChonk-Nano-95B-A7B-Preview

# MTP sidecar: 1.80 GB (~2s; 2 MXFP4, 12 Q8_0, 13 F32 tensors)
python3 scripts/export_mtp.py \
  --llama-dir "$PWD/llama.cpp" \
  ~/models/NemoChonk-Nano-95B-A7B-Preview \
  ~/models/NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf

# Pixtral vision sidecar: 3.38 GB (~12s; 277 tensors — MUST use bf16, not f16)
python3 llama.cpp/convert_hf_to_gguf.py --mistral-format --mmproj --outtype bf16 \
  --outfile ~/models/mmproj-NemoChonk-Nano-BF16.gguf \
  ~/models/NemoChonk-Nano-95B-A7B-Preview
```

### 4. Patch and build Gufo with this extension

```bash
git init gufo
git -C gufo fetch --depth 1 https://github.com/gufo-org/gufo 4b866ba6c57a04895e23dd10a449fb7618edc2fb
git -C gufo checkout FETCH_HEAD
git -C gufo apply "$PWD/patches/gufo-nemochonk.patch"

cmake -G Ninja -S gufo -B gufo-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGUFO_EXTENSIONS=nemochonk \
  -DGUFO_EXTENSION_DIRS="$PWD" \
  -DGUFO_EXTENSION_DIR_REVISIONS=unknown \
  -DNEMOCHONK_LLAMA_DIR="$PWD/llama.cpp" \
  -DNEMOCHONK_GGML_LIB_DIR="$PWD/hip/bin" \
  -DBUILD_TESTING=OFF -DGUFO_BUILD_XRT_MODULE=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build gufo-build --target gufo -j10
```

### 5. Serve

```bash
./gufo-build/gufo serve llm \
  -m ~/models/NemoChonk-Nano-MXFP4-Q8_0.gguf \
  --mmproj ~/models/mmproj-NemoChonk-Nano-BF16.gguf \
  --served-model-name nemochonk-nano \
  --host 127.0.0.1 --port 8732 --sessions 1 --context 131072 \
  --speculative mtp --mtp-model ~/models/NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf
```

Omit `--mmproj ...` for text-only serving, or pass `--speculative off` instead of `--speculative mtp --mtp-model ...` to run trunk-only.

---

## Verification

Verification covers numerical parity, greedy speculative equality, and stochastic serving checks. The harnesses live in [tools/](tools/):

1. **Bitwise parity with `llama.cpp` HIP on the same `Q8_0`/`MXFP4` GGUF ([tools/probe.cpp](tools/probe.cpp), [tools/compare.py](tools/compare.py)):**
   - Both unfused (`GGML_CUDA_DISABLE_FUSION=1`) and fused runs match `llama.cpp`'s HIP reference with `cosine = 1.000000000`, `max abs = 0` across all 40 block outputs (`l_out-0..39`) and across 8 checkpoints spanning >2,300 tokens (crossing the `window > 2048` DSA Lightning Indexer threshold).
2. **Greedy speculative equality and full rollback coverage ([tools/probe-mtp.cpp](tools/probe-mtp.cpp)):**
   - Forced acceptance/rejection tests cover all four commit lengths (**`commit(1)`, `commit(2)`, `commit(3)`, and `commit(4)`**) against trunk-only decoding, verifying post-commit logits plus two subsequent `step()` calls on each slot.
   - End-to-end greedy MTP depth-3 generation (`80` tokens) matches trunk-only greedy decoding token for token (`0` mismatches), and `Engine::save()`/`load()` snapshot replay matches before and after reload.
3. **Stochastic speculative serving (`temperature > 0`):**
   - [provider.cpp](provider.cpp) implements standard acceptance/residual speculative sampling via Gufo's `SamplerState::Distribution`, `SampleResidual`, and `DeferSample`. By design, acceptance/residual sampling preserves the target model's sampling distribution (rather than reproducing identical token sequences for a fixed RNG seed). Our test suite exercises this path via end-to-end serving checks at `temperature = 0.7, top_p = 0.95` ([benchmarks/gufo-q8-mtp3/stochastic.json](benchmarks/gufo-q8-mtp3/stochastic.json)); we have not run a formal statistical distribution test.
4. **Pixtral vision parity, MTP-after-vision equality, and cache isolation ([tools/probe-vision.cpp](tools/probe-vision.cpp)):**
   - Feeding a `1320×450` chart (`767` Pixtral tokens after `2×2` patch merging and `[IMG_BREAK]` insertion) into `nano::Engine::step_embd()` matches `llama.cpp` HIP (`llama_decode` with `batch.embd`) bitwise (`cosine = 1.000000000`, `max_abs = 0`, matching argmax).
   - Greedy MTP depth-3 decoding after vision prefill matches trunk-only decoding token for token (`0` mismatches, `57.1%` accept, `38.9 tok/s`).
   - Live OpenAI `/v1/chat/completions` checks verified single-image OCR/chart reading (`43.6 tok/s`), multi-turn RAM prefix-cache hit across the image (`cache_n = 813`, skipping re-encoding, `45.3 tok/s`), SHA-256 cache isolation between same-dimension dark/light images (`cache_n = 0`), and multi-image prompts (`1,739` tokens, `45.1 tok/s`).

---

## Architecture & Engineering Notes

### Why not vLLM on `gfx1151`

NemoChonk Nano's 40 blocks combine six non-standard components:
1. **32× Gated DeltaProduct (GDP)** linear-attention layers with **Householder `P = 3`** interleaved state updates per token, causal depthwise conv1d + SiLU, L2-normalized Q/K, and Mamba2 gated group-RMSNorm.
2. **8× NoPE Sparse MQA + DSA Lightning Indexer** layers (`top_k = 2048`, 1 KV head, head dim 256) with a separate indexer KV cache.
3. **3-stream Wide Residual connections** (`wide_read` / `wide_write` with learned retention and `max_forget = 0.1`).
4. **28× Latent Shortcut MoE layers** (`3072 → 768` latent projection, 512 routed experts in native packed `MXFP4`, top-10 sigmoid routing with score biases and `3.16×` scale, Clamped ReLU² `c = 16`, plus a dense shared expert). Routed experts read the pre-mixer wide residual stream; the shared expert reads post-mixer.
5. **Tekken v15** tokenizer and tool syntax (`[TOOL_CALLS]name[ARGS]{...}`, self-terminating with no closing tag).
6. **1-layer MTP depth-3** head (`mtp_layers.0`: Sparse MQA + Latent Shortcut MoE, single residual stream, no GDP).

Testing Mistral's vLLM PR ([#75326](https://github.com/vllm-project/vllm/pull/75326) at `57966bc`, under `vllm/models/mistral/mistral_large5/nvidia/`) against ROCm `gfx1151` showed three hard CUDA gates:
- `RocmPlatform.supported_quantization` rejects `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`.
- `MistralSparseMQABackend.supports_compute_capability` accepts only `capability.major in (9, 10)` (`gfx1151` reports `11.5`).
- GDP, MoE, and wide-residual kernels depend on NVIDIA FlashInfer / CuTe-DSL (`flashinfer.cake_gdp`, `flashinfer.fused_moe.cute_dsl_fused_moe`, `cuda.bindings.driver`).

Rather than rewriting those kernels in Gufo from scratch, this extension links `libggml.so` (built for `gfx1151` on ROCm 10.2) and owns the forward graph directly in [nano.cpp](nano.cpp)—no `llama_context` or `llama_decode`—while Gufo owns the HTTP server, Tekken v15 tool grammar, and `component-cache-v1` RAM prefix caching.

### Bandwidth accounting: total parameters vs. estimated weight reads per token

Looking at the BF16-dense GGUF (`58.0 GB`, BF16 dense weights + native `MXFP4` experts) tensor inventory explains why the Vulkan baseline stalled at ~20 tok/s:
- **94.7% of total parameters (`90.19B`)** are the 512 routed `MXFP4` experts across 28 MoE layers (`47.92 GB` on disk). At top-10 routing (`10 / 512`), each decode token reads an estimated **0.94 GB** of routed experts.
- **5.2% of total parameters (`4.95B`)** are the dense projections, shared experts, embeddings, and LM head (`9.90 GB` in BF16). Excluding `token_embd` (single-row lookup), **8.29 GB** of BF16 dense weights are read on **every decode token**—**88% of estimated weight traffic** (`8.29 / 9.42 GB`).
- **0.05% (`0.047B`)** are `F32` norms, routers, biases, conv1d, and wide-residual logits (`0.19 GB/token`).

These figures cover model weight reads only; KV and DSA indexer cache reads, GDP recurrent state updates, activations, and scratch buffers also consume memory bandwidth. Even from weights alone, at ~200 GB/s practical LPDDR5X bandwidth on Strix Halo, `200 / 9.42 ≈ 21.2 tok/s`—so Vulkan (`19.8–20.4 tok/s`) was already near the memory wall for BF16 dense weights. Quantizing only the 402 dense 2D tensors to `Q8_0` (every one has `dim[0] % 32 == 0`) drops estimated weight reads per token from **9.42 GB → 5.53 GB/token** (`-41%`) in a `53.4 GB` GGUF, while leaving all 90.2B expert parameters in unmodified `MXFP4` and all norms/routers in `F32`.

**Format comparison vs. BF16 and the reference vLLM serving path:**
- Routed experts (`94.7%` of params): unchanged native `MXFP4`.
- Norms, routers, conv1d, wide-residual weights (`0.05%`): unchanged `F32`.
- Dense linear layers + embeddings + LM head (`5.2%`): `Q8_0` (signed 8-bit uniformly spaced integer levels under a shared FP16 scale per 32-element block, `8.5 bpp`). By comparison, Mistral's reference NVIDIA vLLM path (`vllm/models/mistral/mistral_large5/nvidia/model.py`) quantizes those dense linears on the fly to `MXFP8` (E4M3 floating-point spacing with a UE8M0 block-32 scale, `8.25 bpp`) using the checkpoint's `*.qscale_weight` tensors. Relative quantization error between `Q8_0` and `MXFP8` depends on each block's value distribution; we have not run a WikiText/perplexity sweep comparing `BF16` vs `Q8_0` yet, only functional and 30.6k retrieval parity.
- Runtime states: `F16` KV and DSA indexer caches, `F32` GDP recurrent/conv states, and `GGML_PREC_F32` Flash Attention accumulation.

### The `ggml_backend_sched` fusion discovery

The first version of `nano.cpp` used `ggml_gallocr` directly. With `GGML_CUDA_DISABLE_FUSION=1`, it matched `llama.cpp` HIP bitwise across all 40 blocks. With fusion enabled, it ran ~2 tok/s slower (`25.95` vs `27.86 tok/s`) and diverged slightly starting at block 3 (the first MoE block, `rel_rms = 2.89e-09`).

The reason is in `ggml-backend.cpp`: **`ggml_backend_graph_optimize` is only invoked by `ggml_backend_sched`, not by `ggml_gallocr`**. Without it:
- `ggml_cuda_convert_add_scratch` never attached `q8_1` scratch buffers to `RMS_NORM -> MUL` producers.
- `ggml_cuda_fusion_add_alloc_deps` never inserted lifetime dependencies for `ggml_cuda_match_moe_weighted_reduction` or `ggml_cuda_topk_moe_fusion`, so `ggml_gallocr` aliased buffers and caused `ggml_cuda_check_fusion_memory_ranges` to skip those fusions at runtime.

Four changes in [nano.cpp](nano.cpp) brought the graph into exact fused parity (`max abs = 0`) with `llama.cpp` HIP:
1. Switch from `ggml_gallocr` to `ggml_backend_sched` (pinning every tensor and node to `ROCm0`).
2. Wrap `s.conv` store targets in `ggml_view_2d(..., 3*channels, 1, ...)` to match `ggml_cuda_try_fuse_ssm_conv_state`.
3. Wrap `s.rec` store targets in `ggml_view_3d(..., state_elems, 1, 1, ...)` to match `ggml_cuda_try_gdn_cache_fusion`.
4. Call `ggml_flash_attn_ext_set_n_kv_max(y, std::min(p.window, 2048))` on Sparse MQA layers.

### MTP depth-3 and 4-slot fused GDP rollback

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mtp-rollback-loop-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/mtp-rollback-loop-light.svg">
  <img alt="MTP depth-3 speculative decode loop and 4-slot fused GDP rollback" src="docs/mtp-rollback-loop-light.svg">
</picture>

`NemoChonk-Nano-95B-A7B-Preview` includes `2,081` `mtp_*` tensors (`n_layers = 1`, `depth = 3`, `norm_strategy = "megatron"`, `is_moe = true`, `shortcut_moe = true`), which `convert_hf_to_gguf.py` skips. [scripts/export_mtp.py](scripts/export_mtp.py) packs them into a `1.80 GB` sidecar GGUF sharing the trunk's `token_embd` and `output.weight`.

Three implementation details keep overhead low:
- **KV-only MTP prefill:** Since the MTP head is a single Sparse MQA + MoE layer with no subsequent layers or recurrent state, prefilling the MTP cache only runs `mtp.linear`, `attn_k`, `attn_v`, and `indexer.attn_k`—skipping attention, MoE, and the LM head.
- **Zero-copy `K = 10` GDN rollback cache:** A 4-token verify pass (`[t₀, d₁, d₂, d₃]`) runs `3 × 4 = 12` GDP Householder steps (`t = 0..11`). Token boundaries land at `t = 2, 5, 8, 11`, which `gated_delta_net.cu` maps to snapshot slots `9, 6, 3, 0`. Requesting `K = 3*(n-1)+1` (`K = 10` for `n = 4`) lets `ggml_cuda_try_gdn_cache_fusion` write rollback slots directly into `rec_hist` inside the GDN kernel with no intermediate `ggml_cpy` passes. On commit, one of 16 prebuilt 64-op GPU `commit_graphs` rewinds all 32 GDP layers (`rec_hist[3*(n-1-m)] → s.rec` and `conv_hist[m+1..m+3] → s.conv`) in ~0.9 ms.
- **Separate decode schedulers:** Dedicated `ggml_backend_sched` instances for `n = 1..4` MTP steps avoid graph rebuilds across variable acceptance lengths (`m ∈ {0, 1, 2, 3}`).

### Pixtral vision encoder (`--mmproj`, `BF16`)

NemoChonk Nano ships a 30-layer Pixtral vision tower (`hidden = 2048`, `intermediate = 6144`, `16` heads, `patch = 14`, `max_image_size = 1540`, `2×2` patch merger, `pre_mm_projector_norm`, bias-free `GELU(tanh)` adapter projecting to `3072`). `llama.cpp`'s `convert_hf_to_gguf.py --mistral-format --mmproj` and `libmtmd` (`PROJECTOR_TYPE_PIXTRAL`) support all 277 tensors (including the extracted `[IMG_BREAK]` row) directly:

- **Export in `BF16`, not `F16`:** Exporting the BF16-trained 30-layer ViT with `--outtype f16` overflows on `ROCm0` (`1.5M` NaNs in the projected embeddings). Exporting with `--outtype bf16` (`3.38 GB`) eliminates all NaNs, encodes a `1320×450` image (`767` merged tokens) in **`~899 ms`**, and matches `llama.cpp` HIP bitwise through the trunk.
- **Embedding prefill + MTP sync:** `nano::Engine::step_embd()` feeds projected `[n × 3072]` image embeddings straight into both the 40-layer trunk and the KV-only MTP prefill graph (`rms(embd_in, "norm_e")`), so MTP depth-3 stays accurate across multimodal prompts without touching text-only fast paths.
- **Lazy encoding + SHA-256 prefix-cache identity:** [provider.cpp](provider.cpp) preprocesses images at `PreparePrompt` time (populating `TextPromptContext::cache_identity` and `cache_prefixes` with each image's SHA-256, offset, and token count), and defers GPU encoding (`mtmd_encode_chunk`) until `Prefill` actually reaches an uncached span. Multi-turn follow-ups on the same image hit Gufo's RAM cache (`cache_n = 813`) and skip the vision encoder entirely.

---

## Benchmarks (`Ryzen AI MAX+ 395` / `Radeon 8060S`, `gfx1151`)

Raw JSON responses are stored in [benchmarks/](benchmarks/) (`vulkan-bf16/`, `gufo-q8-fused/`, `gufo-q8-mtp3/`). Text server runs used 32,768 context (vision runs used 4,096 context), 1 slot, `reasoning_effort: low`, and `temperature: 0` unless noted. The Vulkan baseline uses BF16 dense weights with unchanged `MXFP4` experts (`NemoChonk-Nano-MXFP4-BF16.gguf`); comparing the `Gufo ROCm 10.2 Q8 (fused)` and `Gufo ROCm 10.2 Q8 + MTP-3` columns isolates the MTP speedup on the same `Q8_0`/`MXFP4` trunk:

| Test | Prompt / Gen | Vulkan BF16 dense (`llama.cpp`) | Gufo ROCm 10.2 Q8 (fused) | **Gufo ROCm 10.2 Q8 + MTP-3** | MTP Accept |
|---|---:|---:|---:|---:|---:|
| `arithmetic` (`391`) | 29 / 25 | 40.3 pp / 17.6 tg | 100.2 pp / 25.4 tg | **109.0 pp / 46.1 tg** | 17/24 (70.8%) |
| `code` (`def square`) | 39 / 55 | 60.5 pp / 20.4 tg | 302.4 pp / 28.1 tg | **304.5 pp / 36.6 tg** | 34/63 (54.0%) |
| `tools` (`lookup_bin`) | 89 / 20 | 109.6 pp / 19.9 tg | 384.2 pp / 24.5 tg | **366.8 pp / 28.0 tg** | 10/30 (33.3%) |
| `result` (`D-932`, 89 cached) | 56 / 12 | 151.4 pp / 20.1 tg | 432.2 pp / 28.1 tg | **394.2 pp / 34.7 tg** | 7/15 (46.7%) |
| `retrieval` (3.2k, `HAWK-627`) | 3,190 / 29 | 332.3 pp / 20.2 tg | 628.5 pp / 24.5 tg | **653.5 pp / 49.1 tg** | 20/27 (74.1%) |
| `long_context` (30.6k, both bins) | 30,641 / 125 | 326.4 pp / 19.8 tg | 592.6 pp / 26.4 tg | **596.8 pp / 41.4 tg** | 81/132 (61.4%) |
| `code_long` (greedy reasoning) | 40 / 384 | — | — | **330.9 pp / 34.6 tg** | 208/523 (39.8%) |
| `stochastic` (`temp=0.7, top_p=0.95`) | 30 / 150 | — | — | **270.3 pp / 34.6 tg** | 82/202 (40.6%) |
| `vision_chart` (`1320×450` PNG, 767 img toks) | 813 / 231 | — | — | **284.4 pp / 43.6 tg** | 150/243 (61.7%) |
| `vision_followup_cached` (same img, 813 cached) | 132 / 70 | — | — | **540.4 pp / 45.3 tg** | 46/72 (63.9%) |
| `vision_multi_image` (2 PNGs in 1 turn) | 1,739 / 82 | — | — | **348.6 pp / 45.1 tg** | 54/84 (64.3%) |

Per-round MTP timing in [tools/probe-mtp.cpp](tools/probe-mtp.cpp) (80-token code prompt, `60.7%` acceptance, `2.86` tokens/round → **42.6–43.8 tok/s** vs **26.9–27.6 tok/s** trunk-only):
- 3 MTP draft steps: `~14.9 ms`
- 4-token trunk verify: `~47.5–49.3 ms`
- GDP rollback commit: `~0.9 ms`

---

## Repository layout

- [nano.hpp](nano.hpp) / [nano.cpp](nano.cpp) — standalone GGML `ROCm0` trunk, embedding prefill (`step_embd`), 1-layer MTP drafter, 4-slot fused GDP rollback, state serialization.
- [provider.cpp](provider.cpp) — Gufo `TextModelRunner`, Pixtral `--mmproj` vision encoder (`libmtmd`), Tekken v15 chat/tool formatting, greedy and stochastic speculative `DecodeStep`.
- [cache.hpp](cache.hpp) — Gufo `component-cache-v1` RAM prefix-cache adapter.
- [extension.json](extension.json) / [extension.cmake](extension.cmake) — Gufo manifest and parameterized CMake wiring (`NEMOCHONK_LLAMA_DIR`, `NEMOCHONK_GGML_LIB_DIR`).
- [patches/gufo-nemochonk.patch](patches/gufo-nemochonk.patch) — the two small patches against `gufo-org/gufo` (`4b866ba`).
- [scripts/export_mtp.py](scripts/export_mtp.py) — standalone MTP sidecar GGUF exporter.
- [tools/](tools/) — `probe.cpp`, `probe-mtp.cpp`, `probe-vision.cpp`, `compare.py`, `smoke.py`.
- [benchmarks/](benchmarks/) — raw OpenAI response JSONs from Vulkan BF16, Gufo fused Q8, and Gufo Q8 + MTP-3 (text + vision).

## Limitations & next steps

1. **Packaging & installation (top priority):** Linking against a prebuilt external `llama.cpp` HIP tree keeps the code small, but makes setup multi-step. Next steps are automating the `ggml`/`mtmd` build (or vendoring the needed kernels directly as Gufo's `deepseek41flash` extension does) and upstreaming the two small patches in [patches/gufo-nemochonk.patch](patches/gufo-nemochonk.patch) to `gufo-org/gufo`.
2. **Quality evaluation:** Run a formal perplexity sweep (`BF16` vs `Q8_0` dense on WikiText/code) to quantify the dense-weight quantization delta directly.
3. **Runtime scope:** One session, up to 524,288 tokens. With MTP the FP16 KV and indexer caches use 11.25 KiB/token, or 5.625 GiB at 512K, excluding snapshots and scratch buffers.
4. **Speculative tuning:** Adaptive draft depth or depth 4–5 on high-acceptance spans after packaging is clean.
