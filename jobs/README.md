# jobs/: the GPU job queue

The VM has one A100 (40 GB), so GPU runs execute **one at a time** through a small queue. Each job is a bash script
that records the exact command behind a result file.

| Path | Purpose |
|---|---|
| `runner.sh` | Runs `queue/NN_name.sh` in numbered order; moves each to `done/` when it starts; writes its output to `logs/NN_name.log` (not in git) and a start/end line with free disk to `logs/runner.log`. Start: `tmux new -d -s runner "bash jobs/runner.sh >> logs/runner.log 2>&1"`. Stop after the current queue: `touch jobs/STOP` |
| `queue/` | Jobs waiting to run |
| `done/` | Jobs that have started or finished (the record of what ran) |
| `dropped/` | Registered jobs dropped before any data, with reasons in PREREG Amendment 6 |
| `hold/` | Jobs paused by decision (P3a, replaced by P3a′ in Amendment 8) |
| `gemma27_gate.sh` | Applies the pre-registered competence rules to Gemma-3-27B's pilot; prints `<rule H1-H9>|<rule H10>|<prefill>` |
| `history/` | The queue scripts used on 2–3 Oct before this structure existed (`batch1`, `step1`–`step5`, `q_p1`). Historical record: they use the pre-refactor file names (see the map in [../docs/README.md](../docs/README.md)) |

Adding a job: write `queue/NN_name.sh` (it must `cd` to the repository root and export `HF_HOME` and `PYTHONPATH`),
commit it **before** it runs if it produces registered data, and the runner picks it up when the GPU is free.
