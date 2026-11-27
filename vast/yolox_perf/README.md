# YOLOX speed-up runs: launch scripts as used

These are the scripts that ran the accuracy checks and the Objects365 run for the YOLOX speed-ups (ortizeg/YOLOX #6–#9). They are kept as they were run, so they contain local paths and a scratchpad variable `S` that pointed at the code tarball. Rebuild that tarball from the YOLOX `perf/*` branch with `git ls-files -co --exclude-standard`.

| Script | What it ran | Results |
|---|---|---|
| `launch_acc.sh` | pass-1 accuracy, 3 seeds on 1× RTX 4090 (vast) | `results/yolox/perf_e1_s*` |
| `launch_q95.sh`, `launch_norot.sh`, `launch_ema.sh` | re-encoded JPEG cache, no rotation, EMA decay arms | `results/yolox/{q95,norot,ema998,ema999}_e1_s*` |
| `gcp_acc.sh`, `gcp_push.sh`, `chain.sh` | pass-4 accuracy gate: one GCP A100 spot VM per seed, running ref, full, full + decode_reuse and full at batch 32 back to back (VMs from `vast/gcp_launch.sh`) | `results/yolox/g{ref,full,reuse,b32}_e1_s*` |
| `watch_acc.sh` | harvests gate results as each arm finishes | |
| `vast_o365.sh` | 8× H200 box for Objects365 → COCO (prep + training via YOLOX `tools/perf/o365_*.sh`) | `results/yolox/o365_m_e20` |
| `watch_o365.sh`, `pull_ckpt.sh` | failure watcher and 30-min checkpoint pull | |

Statistics: `models/rtmdet/bootstrap.py` (clip-clustered bootstrap), output in `results/yolox/bootstrap_*.json`. The method and every number are in the YOLOX repo's `docs/perf/LEDGER.md`.
