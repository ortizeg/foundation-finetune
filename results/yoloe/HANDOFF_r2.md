# yoloe round-2 handoff (E3 data scaling of `yoloe_full_640`, E4 `yoloe_mid_640`)

Rented 2026-11-17 ~16:50-17:05 UTC, one RTX 4090 box per run, image
pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel, set up by `vast/launch.sh` (+ subsets). Each run was
started by scp'ing `yoloe-26x-seg.pt` and `mobileclip2_b.ts` into `/workspace/w` and then
`nohup bash /workspace/ffm/models/yoloe/run_r2.sh <arm> <train.py args>`. That on-box finisher
pip-installs `ultralytics==8.4.163 clip-anytorch`, swaps in opencv-python-headless, trains
(`train.py`, AMP check skipped), predicts valid+test ONCE from best.pt at imgsz 640, pushes the
run to private `ortizeg/ffm-yoloe-<arm with - for _>` (asserts private), and writes
`FINISHED <arm>` to /workspace/finish.log.

| Arm | Box id | Label | $/h | ssh (use `-p` for ssh, `-P` for scp) | Status |
|---|---|---|---|---|---|
| yoloe_full_640_frac25_d0 | 61100262 | ffm-yoloe-r2-full_640_frac25_d0 | 0.436 | `-p 38766 root@ssh2.vast.ai` | DONE, scored, box destroyed |
| yoloe_full_640_frac25_d1 | 61098217 | ffm-yoloe-r2-full_640_frac25_d1 | 0.456 | `-p 26274 root@ssh7.vast.ai` | DONE, scored, box destroyed |
| yoloe_full_640_frac50_d0 | 61100311 | ffm-yoloe-r2-full_640_frac50_d0 | 0.476 | `-p 33342 root@ssh1.vast.ai` | DONE, scored, box destroyed |
| yoloe_full_640_frac50_d1 | 61098280 | ffm-yoloe-r2-full_640_frac50_d1 | 0.408 | - | DONE, scored, box destroyed |
| yoloe_mid_640 | 61100363 | ffm-yoloe-r2-mid_640 | 0.476 | `-p 32486 root@ssh7.vast.ai` | DONE, scored, box destroyed |

Three earlier boxes (61098176, 61098253, 61098320, all in China) sat in `loading` for 15 min and
were destroyed unused; they were relaunched with `geolocation=US`.

Per-box files: `/workspace/run.log` (full stdout), `/workspace/finish.log` (START / SETUP / TRAIN /
PREDICT / FINISHED lines), run dir `/workspace/runs/<arm>/`, outputs
`/workspace/out/<arm>/{valid.json,test.json,train.log,results.csv,args.yaml,ffm_train_meta.json}`.

E3 schedule: every epoch-denominated setting is divided by the subset's actual image fraction
(epochs 80, patience 20, close_mosaic 10, warmup 3 → ×1/f), so optimizer steps match the full run.

| Arm | Subset | Images (fraction) | epochs cap | patience | close_mosaic |
|---|---|---|---|---|---|
| frac25_d0 | frac25_draw0 | 163 (0.351) | 228 | 57 | 28 |
| frac25_d1 | frac25_draw1 | 141 (0.304) | 263 | 66 | 33 |
| frac50_d0 | frac50_draw0 | 254 (0.547) | 146 | 37 | 18 |
| frac50_d1 | frac50_draw1 | 250 (0.539) | 148 | 37 | 19 |
| mid | full | 464 (1.0) | 80 | 20 | 10 |

E4: `freeze=11` = yoloe-26.yaml backbone layers 0-10 (Conv .. SPPF, C2PSA); trainable 29,972,790 /
58,820,118 (51.0%).

## Remaining local steps (from the foundation-finetune repo root on the Mac)

All five arms are done (2026-11-17 ~17:30 UTC): scored, meta.json written, boxes destroyed,
plan doc updated. Nothing is left. For reference, the per-arm local step was:

```bash
bash models/yoloe/finish_r2_local.sh <label-suffix> <arm>
# e.g. bash models/yoloe/finish_r2_local.sh full_640_frac25_d0 yoloe_full_640_frac25_d0
```

It checks `FINISHED <arm>` on the box, scp's /workspace/out/<arm>/* to results/yoloe/<arm>/,
scores valid+test with common/score.sh, writes meta.json (make_meta.py, $/h from vast) and destroys
the box. Do NOT re-run predict on test. If finish.log stops at `PREDICT done`, the HF push failed:
read /workspace/run.log, re-run `python /workspace/ffm/models/yoloe/push_hf.py /workspace/runs/<arm>
ortizeg/ffm-yoloe-<arm-with-dashes>` on the box, then `echo FINISHED <arm> >> /workspace/finish.log`.

Then fill in the results table in docs/plans/yoloe.md ("Round 2") from the meta.json files.
