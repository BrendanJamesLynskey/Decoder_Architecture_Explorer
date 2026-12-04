# Decision 12, proposed update from INV-17 (not applied: `design_decisions.json` is edited elsewhere; the planner merges)

Rung R4, post-processed from INV-15, INV-10 and INV-08; no new simulation.

Proposed text to append to the `current_answer` of decision 12, replacing the last sentence of the INV-15 paragraph ("no figure here prices latency"):

> INV-17 (R4, post-processed) prices the latency: the speed-first design wins on total cost per task (device cost plus the value of the time someone waits) only above a break-even value of time of $83 to $912 an hour for Llama-3-70B and $20 to $212 for 8B (p50 task latency, 36 points each; a per-cell table is in `inv17_value_of_latency.md`). An unattended agent wins nothing (0 of 72 cells at $0 an hour). A waiting developer, loaded at $57 to $147 an hour (BLS May 2025 software-developer wages over the June 2026 wage share of compensation), makes speed-first the cheaper total in 0 to 11 of 36 cells at 70B and 13 to 31 at 8B. On the three measured workloads at 70B the break-even is $36 (agent-measured), $91 (agent) and $229 an hour (agent-public, 53% tool share). Under INV-10's assumed stage-fill upper estimate the break-even falls to $5.94 to $52 an hour at 70B. Tool time is shared by both designs: the seconds saved stay near 40 s while the fraction of the task saved falls from 34% to 4% as the tool share rises from 2% to 90%, and the break-even rises with it. The build case for a speed-first design is therefore a case for interactive, human-waiting, low-tool-share agent work, and it depends on an assumed price rule and an assumed pipeline reading.

Proposed `next_step` addition: a measured value of an agent-hour (the fleet scenario has no public figure; INV-17 brackets it at $5 to $200 an hour as an assumption) and a measurement of pipeline stage fill.

Proposed `sources` addition: `results/investigation/inv17_value_of_latency.md`.
