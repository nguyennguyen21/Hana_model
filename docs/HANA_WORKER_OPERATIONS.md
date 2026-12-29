# Hana Worker operations

## Architecture

The API persists queue requests under `data/training/jobs/{request_id}.json` and returns `202 Accepted`. It does not execute queued training or evaluation in its own process. The separate `hana-worker` binary claims jobs and invokes the same validated handlers for tabular training, instruction SFT resume, and language-model evaluation.

## Start and stop on Windows

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\start-hana-worker.ps1
```

Gracefully stop after the active job finishes:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\stop-hana-worker.ps1
```

To keep the worker online automatically, install the optional Windows Scheduled Task (checks once per minute and starts the worker if its heartbeat is offline):

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\install-hana-worker-task.ps1
```

Remove the scheduled task with `powershell -ExecutionPolicy Bypass -File .\tools\uninstall-hana-worker-task.ps1`. Removing the task does not kill an already running worker.

The start script builds `hana-worker` in release mode and launches it in the background. Logs are written to `logs/hana-worker-*.stdout.log` and `logs/hana-worker-*.stderr.log`.

## Durability and recovery contract

- A queued job is persisted before the API responds. It remains queued across API restarts and is picked up when the worker is online.
- The worker uses an exclusive process lock and per-job atomic claim file. Only one worker process may own the queue for this workspace.
- The worker writes a process heartbeat and a per-job heartbeat every five seconds. The dashboard reports worker availability.
- Graceful shutdown finishes the current job, then exits. Jobs not yet claimed remain queued.
- A running job whose heartbeat has expired for more than 30 seconds is marked failed during worker startup. It is never replayed automatically because training may have produced partial artifacts and a test evaluation may already have consumed its one-time lock.
- A queued job with an abandoned claim file is made claimable after the claim is older than 30 seconds.
- Automatic retry is disabled. An operator must inspect a failed job and submit a new request ID for an intentional new attempt.

This is a durable file-backed queue for a single workspace/worker owner, not a distributed multi-host broker. Keep the API and worker on the same machine and shared workspace filesystem. Do not run multiple worker processes against the same root.

## Health checks

```powershell
Get-Content .\data\training\worker.heartbeat
Get-Content .\data\training\worker.lock
Invoke-RestMethod http://127.0.0.1:8000/api/training/status | ConvertTo-Json -Depth 8
```

The heartbeat is a Unix timestamp. The API considers the worker online when the last heartbeat is no more than 15 seconds old and stale after 30 seconds.

## Vietnamese QA benchmark review

The independent benchmark is under `reports/language/benchmark/`. Run `python tools/validate_vi_qa_benchmark.py` before and after any edits. Fill `human-review-template.csv` with two independent reviewers where possible, including reviewer identity, UTC timestamp, decision, five rubric scores, critical-error flags, notes, and source/gold-answer checks. A person must then update the per-case `review` fields in `cases.jsonl` and the manifest hash/counts. The validator checks hashes and provenance; it does not approve a case. Keep all benchmark cases `training_eligible=false`.
