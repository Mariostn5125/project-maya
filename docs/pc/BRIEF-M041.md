# Brief for Codex: cut the per-layer CPU-lane wait of maya-ds4 decode (Mario's PC)

Repository: this folder (Project Maya v1.2.16, branch pc-dual-gpu). Engine: maya-ds4 (src/ds4/). Do NOT commit; leave changes in the work tree.
You cannot build CUDA here. Claude builds on the PC (Windows 11, MSVC 2022, CUDA 12.8, Ninja, CMAKE_CUDA_ARCHITECTURES=86;89) and sends you results.
Write code that compiles with MSVC and nvcc 12.8. Keep the diff small and readable.

## Hardware
- GPU0 RTX 4080 SUPER 16 GB (sm_89), GPU1 RTX 3080 20 GB (sm_86). PCIe 4.0 x8 each (bifurcated), no P2P (GeForce). nvidia-smi topo: PXB.
- CPU Ryzen 7 9800X3D (8 cores, 16 threads, AVX-512, 96 MB L3). RAM 128 GB DDR5 at 4800 MT/s (dual channel). Windows 11, WDDM, HAGS on.

## Model and run config
DeepSeek-V4.1-Flash (Abiray uncensored GGUF through a Strata pack), 40 layers, 6 routed experts a token, about 10.2 MB an expert.
Args: --gpus 0,1 --tp 1 (layer split 20/20) --threads on --dspark none --ssd-cache auto --ssd-policy lfu --reserve-mib 1024 --max-context 262144
Env: MAYA_DS4_MOE_LATE_PART=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_HC_FUSE=1 MAYA_DS4_ROUTE_FUSE=1 MAYA_DS4_RAM_SKIP_W=0.10
VRAM holds about 1230 (GPU0) + 1650 (GPU1) of 15360 experts, the RAM store about 8000, the rest is read from NVMe through the page cache.

## Measurements (steady decode, 1 row a window)
- Exact model: 29 to 31 tok/s. With RAM_SKIP_W 0.10: about 33 tok/s. One GPU: 14 to 16 tok/s.
- DS4_PROF (adds 21 to 24 percent): about 38 ms a token in total (profiled). GPU0 15.5 ms of which "waiting for the CPU lane" 8.8 ms;
  GPU1 12.6 ms of which waiting 5.2 ms. "attention" in the summed line is 14.6 ms although each GPU reports about 2.2 ms (a gap of about 10 ms
  between GPUs or on the host: find out what it is).
- CPU lane does 10 to 16 percent of the experts, 1.5 experts a call. --cpu-threads 6 or 12: no change. Bigger RAM store: no change.
  So the wait is latency per layer (GPU -> host -> CPU lane -> GPU hand-off, about 40 of them a token), not bandwidth.
- No gain: --tp 2, MAYA_DS4_PIPE=1 with --threads off, DS4_SPLIT uneven, MAYA_DS4_PIN_BY_NEED, GRAPHS_FUSE, DSpark (slower).
- VRAM headroom matters a lot on Windows: --reserve-mib 0 -> 1 tok/s on the 3080, 768 -> 23, 1024 -> 30.

## Goal
Raise steady decode tok/s on this PC without changing the model's answers (bit-identical output with the switch on and off), behind an
opt-in env switch (name it MAYA_DS4_<SOMETHING>, default off), documented in docs/SETTINGS.md.
Ideas to check (your own are welcome): overlap the CPU lane's experts of layer L with the GPU's resident experts and shared expert of the
same layer so the GPU only waits for the remainder; start the CPU lane as soon as the router's picks exist (look at MAYA_DS4_X_EARLY);
avoid cudaStreamQuery / host sync on Windows in the hot path (win_submit in ds4_kernels.cu); host-mapped flags and spinning instead of
events; the 10 ms gap in the layer-split hand-off between GPU0 and GPU1 (xfer_put / xfer_get / wait_flags).
Also a second, quality-changing idea is allowed only as a separate opt-in switch.

## Deliver
1. The code change in the work tree.
2. NOTES-M041.md in the repo root: what you changed, why, the switch name, expected effect, and how to verify bit-identical output
   (the engine has --graphs-check style checks; use or add one).
3. Keep to the files you need. Do not reformat unrelated code.
