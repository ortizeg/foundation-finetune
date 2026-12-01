# jobs: one run that needs nothing else alive

A rented vast.ai box pulls a pinned commit, fetches the data without test labels, trains,
predicts, uploads its run folder with a `DONE` or `FAILED` marker, and destroys itself.
After the first heartbeat (a few minutes in) no machine of yours has to stay on.

```
launch.py (your machine)                     the box
  code at <commit> ─┐                        onstart: arm hard stop (destroy.py)
  job.json ─────────┼─> GCS ── signed URLs ─>  bootstrap.sh: spec, code, checksums
  signed URLs ──────┘                          runner.sh: data → deps → train → predict
  vastai create ──────────────────────────>    box.py: heartbeat, sanity, deadline, upload
  wait for 1st heartbeat                       DONE | FAILED → destroy itself
```

## What the box can do

It holds **no account credentials**: no vast.ai account key, no GCP key, no GitHub or Hugging
Face token. It has signed URLs, each good for one object and one verb until TTL + 1 h, and
the per-instance key vast.ai puts in every container, which it uses to destroy itself.

Test labels are removed before upload (`stage_data.py`), the launcher refuses a bundle whose
manifest lists any, and the box checks again before training. Scoring happens elsewhere.

## Ways a run ends

| What happens | Stopped by | Result |
|---|---|---|
| Training and predictions finish | `runner.sh` | `DONE`, box destroyed |
| A step exits non-zero | `runner.sh` | `FAILED` with the log tail, destroyed |
| A val metric is outside [0, 1] or NaN, or 20 steps have a non-finite loss | `box.py step` | training killed, `FAILED` |
| Still working at TTL minus the reserve | `box.py step` | step killed, partial logs uploaded, `FAILED` |
| The runner hangs or dies | detached guard at the TTL (`destroy.py`) | `FAILED` (one try), destroyed |
| The box reboots | `bootstrap.sh` | destroyed without retraining |
| No first heartbeat in 25 min | `launch.py`, while it waits | destroyed |
| Destroy call fails | `destroy.py` | retries for ever; after 10 failures also asks to stop |

`DONE` is written only after the checkpoint and the run folder have uploaded.

Not covered here: a host that dies or loses its network can keep billing until someone
destroys it. That is the watchdog's job (roadmap step 7). Until then, vast.ai's prepaid
balance with auto top-up off is the outer limit.

## One-time setup (on the machine that launches)

1. Install `gcloud` and sign in. Install `vastai` (or have `uv`) and run `vastai set api-key`.
2. Create the bucket and the signing account: `jobs/setup_gcs.sh` prints the commands,
   `--apply` runs them. Export the `FFM_GCS`, `FFM_SIGNER`, `FFM_GCS_REGION` it prints.
3. Stage the data once, from a machine that has the raw export:
   `python3 jobs/stage_data.py --src <basketball-player-detection-3> --out /tmp/ffm-data --upload "$FFM_GCS"`

## Launch

`jobs/first_run.sh` walks through setup and both runs, one subcommand per step; run it with no
arguments for the order. The commands underneath:

```sh
python3 jobs/launch.py --seed 3                 # dry run: offer, cost, commands. Rents nothing.
python3 jobs/launch.py --seed 3 --smoke --go    # SPENDS: 2 epochs, every step, proves the loop
vastai show instances                           # after its DONE: must be empty of ffm-job-*
python3 jobs/launch.py --seed 3 --go            # SPENDS: the full run
```

The commit (default `HEAD`) must be pushed. Code, job file, `bootstrap.sh` and `destroy.py`
are all read from that commit.

## Account monitor

`monitor.py` runs on the Mac that launches, every 10 minutes, and sends a phone alert
through [ntfy](https://ntfy.sh). It only reads. It is the alerting half of the step 7
watchdog: destroying is still yours.

```sh
python3 jobs/monitor.py install     # launchd agent, from a copy in ~/.config/ffm
cat ~/.config/ffm/ntfy_topic        # subscribe to this topic in the ntfy app
python3 jobs/monitor.py test        # your phone should buzz
python3 jobs/monitor.py status      # the account and any findings, sends nothing
```

| Alert | What to check |
|---|---|
| name starts with neither `ffm-` nor `yxl-` | is it yours? |
| named like our job, but we did not launch it | is it yours? (also: launched from another machine) |
| past its time limit and still exists | the box failed to remove itself; destroy it |
| more than 24 h old | a long run you meant, or a forgotten box (repeats hourly) |
| credit fell faster than the listed machines explain | billing page; a machine may have come and gone |
| monitor cannot read vast.ai | the key, 2FA or the network |
| new machine, no record of it here (sent once) | is it yours? |

**An intruder:** destroy the machines, delete every API key and unknown SSH key, change
the password, turn 2FA on. A password change alone may leave API keys working.

**Limits:** it is blind while this Mac is asleep, off or offline, and tells nobody then.
Anyone holding a full API key can rent between two passes; the credit rule is what
catches that. Install again after changing `monitor.py`, and `uninstall` removes it.
For a read-only key of its own, save one as `~/.config/ffm/monitor_key`.

## A run folder

`$FFM_GCS/runs/<run_id>/`: `job.json`, `code.tar.gz`, `heartbeat.json` (every 5 min: stage,
epoch, last val, dollars so far), `best.tar` (the val-selected checkpoint), `run.tar.gz`
(`valid.json`, `test.json`, `meta.json`, step logs, `train_log.jsonl`, `selection.json`),
then `DONE` or `FAILED` (reason, cost estimate, checksums).

## Tests

```sh
uvx ruff check . && uvx mypy && uvx --from shellcheck-py shellcheck jobs/*.sh
uvx --with pytest==8.4.2 pytest
```

`tests/test_run.py` runs the real onstart script, bootstrap and runner against a tiny dataset,
with stand-ins for `train.py` and `predict.py`. `tests/test_launch.py` runs `--go` end to end
against fake `gcloud` and `vastai` commands. Nothing leaves the machine.
