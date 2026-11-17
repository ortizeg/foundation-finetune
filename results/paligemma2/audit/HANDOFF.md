# paligemma2 audit item 2 (train-fit) — user-approved 2026-11-17
Box 61107949 (RTX 4090, label ffm-paligemma2-audit; `ssh -p 18378 root@ssh5.vast.ai`, or the direct IP from `vastai show instances --raw`).
Running: `audit_box.py peft full` under nohup → /workspace/audit/ ; /workspace/audit.log ends with "EXIT n" when done.
Remaining:
1. scp /workspace/audit/* → results/paligemma2/audit/train60/.
2. Score each train60 dump vs the merged5 train GT filtered to those 60 images:
   `results/paligemma2/audit/score_train60.py <dump> <train_subset.json> <out.json>` (run with the object-detection-eval pixi python, from its worktree root).
3. Append "Train-set fit" numbers to AUDIT.md and finalise the verdict: REAL/RECIPE if train-60 ≫ 0.29 val (pipeline OK); BUG if ≈ val.
4. Destroy 61107949.
