# INV-19: proposed site wording (for the planner to merge; `site/`, `design_decisions.json` and its generator were not edited)

Every sentence below states its method and rung (R4, simulation) in the sentence or the note after it. Numbers are from `inv19_probe_audit.json`. Replace the older figures where they appear: INV-15's cost ratio range, the 'no crossover' line, INV-16's per-shape ranges, INV-17's break-even range, and decision rows 3 and 12.

## 1. The cost gap between the two designs (replaces '20x to 56x dearer', '36 of 36 cells', per-shape ranges)

> Capacity-first is cheaper per successful task in every cell re-run with a measured capacity, but by how much depends on the workload corner: about 1.5x in the coding corner (range over five seeds 1.1x to 2.0x), 12.2x to 20.2x in the reasoning corner (range 8.6x to 26.8x). Earlier figures of 20x to 56x came from a probe that loaded the speed-first cluster with 40 sessions, far below the 500 to 1,700 sessions in progress it holds at the latency target.

Note: method, simulation (R4); six cells, five seeds each, capacity found by bisection on the session count with a measured run on each side (INV-19). The other cells of the map have not been re-run with this probe, so quote bands, not the old map's figures.

## 2. 'No crossover' (replaces the line that says no crossover exists)

> In the coding corner the speed-first design costs 1.1x to 2.0x the capacity-first design per task (five seeds) and finishes every task sooner. Whether a cost crossover exists in that corner is open: the map has not been re-run with a measured capacity, and the price rule that sets the speed-first chip's cost is an assumption.

Note: simulation (R4). Earlier 'no crossover' statements (INV-15, INV-16) rest on the older probe and should carry this caveat until the map is re-run.

## 3. Value of time (replaces INV-17's '$83 to $912 an hour')

> With a measured capacity the break-even value of time is under $1 to $11 an hour in the six cells re-run, below INV-17's loaded developer cost of $57 to $147 an hour; the faster design has the lower total cost when someone is waiting. An unattended agent, whose waiting costs nothing, still favours the capacity-first design.

Note: simulation (R4), INV-17's definition, latencies from light-load runs of the same seeds. The speed-first cost assumes the cluster is kept at about 500 to 1,700 sessions in progress.

## 4. Dense `agent` preset, four-stack chip against the best GPU (replaces '$0.181 against B200 $0.0868')

> On the `agent` preset the four-stack chip costs $0.0554 a task and B200 $0.0613 with a measured capacity (mean of five seeds); the two are within seed noise (the four-stack chip is cheaper in 3 of 5 seeds, B200 in 2).

Note: simulation (R4). The earlier $0.181 came from the probe's ladder skipping from 40 to 16 sessions after a 0.6-point miss of the 90% target.

## 5. A line for the methods page

> Cost per successful task uses the capacity at the latency target. INV-08's probe runs 40 sessions and, on a miss, 16, 8 and 4, then scales the sessions in progress by a utilisation law. It is unchanged, but a single run of it is not a number: over five seeds its cost ratio has a spread (coefficient of variation) of 4% to 128% by cell. INV-19 adds an opt-in probe that brackets the capacity by bisection, with a measured run on each side; its ratio spread is 2% to 28%. Quote cost ratios as bands (for example 'about 1.5x in the coding corner, more than 10x in the reasoning corner') and name the probe.

## 6. What not to claim yet

- 'Capacity-first is cheaper in 36 of 36 (or 72 of 72) cells': untested with a measured capacity outside six cells.
- Any dollar figure for the break-even value of time outside the six cells, or any v* from INV-17's table.
- That a smaller KV per token moves the capacity-first design further ahead (INV-16): untested with the new probe.
- Any ranking of two designs whose cost ratio is within a factor of two on a single seed: the 90% interval for a new seed under the older probe spans a factor of up to 100.

