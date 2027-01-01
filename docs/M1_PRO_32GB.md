# Qwen4-35B-A3B (UD-IQ4_XS) on a 32 GB M1 Pro

Branch `m1pro-32gb`, from upstream 0.2.48. Machine: MacBook Pro M1 Pro (8 CPU cores, 14 GPU cores, `MTLGPUFamilyApple7`), 32 GB, macOS 27.3.

## Results

200 greedy tokens from a 41-token prompt, 64K context, every expert resident, **macOS low power mode on** and the usual programs open.

| | tok/s |
|---|---:|
| upstream, no draft layer | 16.7 |
| this branch, no draft layer (same settings, by switches) | 24.3-24.5 |
| upstream + the in-file draft layer | 23.4-24.5 |
| this branch + the in-file draft layer | 32.8-36.1 |
| a 7,302-token prompt (reading / decode after it) | 306-323 / 37-39 |

## What changed (Apple7 only, unless a `STRATA_METAL_*` switch says otherwise)

1. Gate/up expert tiles: 8,2,4 for IQ4_XS and 8,1,4 for Q5_K instead of 32,1,4. Same answers.
2. The i-quant grids in threadgroup memory (`STRATA_METAL_CTAB` off). Same answers.
3. FP16 decode for a resident IQ4_XS pack. It can change an answer: following the FP32 text, 4 of 1,000 tokens had another argmax.
   `STRATA_METAL_F16=0` gives upstream's answers byte for byte (28.7 tok/s with the draft layer).
4. `terminal/tools/qwen4_mtp_metal_gguf.py`: the draft layer from the model's own last block, for Metal. No `MTP.strata` download.

## Measured and not taken

No gain on this machine when interleaved: `gdn_scanr_4_8`, `STRATA_METAL_QSA_SCORE_T=0`, `STRATA_METAL_MOE_DN=4,1,4`, `--spec 3`.
`STRATA_KQP_METAL=0` (one run): 0.5 GB less, slower.

## Build and prepare

```sh
cmake -S engine/metal -B build-m1 -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=<metal-cpp> -DSTRATA_GEOMETRY=q4_lite
make -C build-m1 -j8 strata
cd terminal
python tools/qwen4_split_gguf.py --gguf <shard 1> --out <D>/trunk40.gguf
python tools/iq_pack.py --gguf <D>/trunk40.gguf --out <D>/pack --compat-bf16
python tools/qwen4_neutral_profile.py <D>/profile.bin
python tools/qwen4_mtp_metal_gguf.py --gguf <shard 1> --out <D>/mtp/mtp-q2_0.gguf
```

The engine compiles the kernels from this source tree at run time: keep the checkout where it was built.

## Memory

The model takes about 20 GB: macOS moved about 10 GB of other programs to swap during the tests. Unload it when idle (`--idle-unload`).
