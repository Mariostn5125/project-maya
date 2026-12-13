# Round 2 for Codex (13 Dec 21:40)

Your MAYA_DS4_DOWN_EARLY change was built on the PC and checked:
- `--down-early-check 128`: "DOWN_EARLY IDENTICAL 128 logit rows" with GRAPHS 0 and 1 (note: "0 graph launches" in both, so the check did not exercise graphs).
- Bench (2 warm-up stories, then 5 x ~300-token stories, score = median of the last 3), turbo config T = run config of the brief:
  T 30.0 and 33.4 tok/s; T + DOWN_EARLY 32.9 and 34.7 tok/s (pairs run alternately). Exact model (RAM_SKIP_W 0) + DOWN_EARLY 32.2
  (exact without it earlier 27 to 31). So about +6 percent. Run-to-run noise is about +-2 tok/s.
- Your finding that MAYA_DS4_MOE_LATE_PART does nothing at --tp 1 is noted.
- RAM_SKIP_W 0.14 gave 36.5. RESIDENT_TOPK 5 and ROUTE_PRIOR 0.05 gave nothing over T. DSpark is slower in every form (verify windows
  push more experts through the CPU lane).

## Task
Find the next decode gain on this PC, same rules as before (exact by default, opt-in env switch, bit-identity check, docs, small diff).
Mario's target is 45 tok/s with the turbo config. Look first at:
1. What is left of the CPU-lane wait after DOWN_EARLY. Use the DS4_PROF stage layout; if a stage is now misleading, fix the profile.
2. The CPU lane itself: 1.5 experts a call, ~40 calls a token. Is there per-call overhead (wake-up, spin, page-cache check on Windows,
   working-set sampling for DISK_SKIP / RAM_SKIP) that can be cut? The lane's workers spin 20 ms (MAYA_DS4_LANE_SPIN_US).
3. Can the CPU lane start a layer's work before the GPU finishes the shared expert (router output published earlier, X_EARLY)?
4. Per-token launch count on Windows (WDDM): graphs did not engage in the check; find out whether MAYA_DS4_GRAPHS actually captures the
   decode windows in this config (two GPUs, layer split) and, if not, why.
Write what you find and change into NOTES-M041.md (append a "Round 2" section). Do not commit.
