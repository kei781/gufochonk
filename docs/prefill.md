# Experimental 512K prefill

This fork raises the single-session limit to 524288 tokens. It leaves both optimizations off by default. Use the GGML and Gufo commits in the main README. Add `-DNEMOCHONK_HIP_MASK=ON` when configuring Gufo with the HIP SDK and gfx1151, then rebuild. The runtime switches are independent.

- `NANO_GPU_MASK=1` builds causal FP16 input masks on ROCm0 for the trunk, MTP and verification. Each work item writes the exact bit pattern 0x0000 or 0xfc00. The host synchronizes the producer stream before calling GGML. This removes the input mask upload. The dense mask, DSA scores and top-k operations still scale with the window.
- `NANO_REUSE_PREFILL=1` saves the unallocated GGML tensor descriptors and node order for full 256-token text batches above the 2048-token DSA transition. On a window change it restores that topology, updates the exact lengths and strides for the mask, cache views, indexer and sparse mask, and runs scheduler allocation again. This gives GGML fresh split graph IDs. It avoids padding to a larger window or replaying stale kernel arguments. A partial batch, embeddings or verification invalidate the template.
- To revert, unset both variables and restart. Stock builds reject the GPU switch if HIP mask support was omitted.

## Verification

From the repository root with the ROCm environment loaded, run

```bash
"$HIPCXX" --offload-arch=gfx1151 -O3 mask.hip tools/test-mask.hip -lamdhip64 -o test-mask
./test-mask
bash tools/check-prefill.sh /absolute/path/trunk.gguf /absolute/path/mtp.gguf 8192
```

The probe uses the same GGUF, SDK and graph settings in six fresh processes. It compares all 262144 FP32 logits for the last token of each input batch, MTP proposals, verification rows, one rollback and a reset. It stops at the first byte mismatch. This checks the recorded tensors, not every hidden activation. Synthetic zero-prefix runs exercise 256K and 512K tensor sizes without processing an entire prompt. These do not measure retrieval quality or end-to-end long-context throughput. The synthetic state API is compiled only for the probe.

For a full sequential run replace 8192 with 524284, leaving four verification positions. This is a long benchmark with synthetic token IDs. Run on an idle host. Set `NEMOCHONK_LLAMA_DIR` and `NEMOCHONK_GGML_LIB_DIR` if the checkout and library directories differ from the README. The output directory retains reference logits and any failed comparison.
