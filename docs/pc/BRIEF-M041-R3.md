# Round 3 for Codex (13 Dec 23:45)

Round 2 built and ran on the PC (two GPUs, --tp 1, --threads on, DS4_COPY_IDLE=0, MAYA_DS4_GRAPHS=1, DOWN_EARLY=1, STORE_ROUTE=1,
HC_FUSE=1, ROUTE_FUSE=1, RAM_SKIP_W=0, `--down-early-check 128`). Graphs now arm, but then disarm:

    ds4: decode windows as CUDA graphs (MAYA_DS4_GRAPHS=1): every member's stream its own graph, one conversation a window, the async path
    ds4: graphs audit: member 0: dynamic entry 87 of 713 (_ZN4maya3ds447_GLOBAL__N__e5c5394f_14_ds4_kernels_cu_8955df6913finish_kernelILb0EEEvPfixNS0_6FinishE):
         argument 3 of 4 moved (first byte 44 of 104: the fill 00, the capture f7)
    ds4: MAYA_DS4_GRAPHS disarmed (the recap's capture journals differ from its fill (the audit names the entry)); decode runs as before
    decode check: 0 graph launches, 0 replayed windows

With GRAPHS=0 the same run says: DOWN_EARLY IDENTICAL 128 logit rows.

Task: find why argument 3 (the Finish struct, byte 44 of 104) of finish_kernel<false> differs between the fill and the capture on this path,
and fix it so the decode graphs replay (mark it dynamic and update it on replay, or make the value the same in both passes - whichever is
correct). Check whether DOWN_EARLY or STORE_ROUTE caused it, or whether it is older (layer split + threads on on Windows).
Keep the same rules (same bits, opt-in, small diff). Append a "Round 3" section to docs/pc/NOTES-M041.md. Do not commit.
