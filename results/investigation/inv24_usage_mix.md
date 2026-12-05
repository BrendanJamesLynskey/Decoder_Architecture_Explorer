# INV-24: what a new entrant should build for, given independently timed workloads and a changing usage mix

Rung: R4 (system-level simulation; nothing measured on hardware).

## 1. The presets and their tool share of task time

Simulated: tool wait over task time (queueing included) in the decisive cells on the best software stack (`all`) at 0.1 sessions a second, as INV-13. Measured: TraceLab (INV-23) and the author's classes (INV-03), tool / (tool + model) of task time over all calls. The comparison cell is Llama-3-70B on an H100 or a B200 (mean of the two): the model time of the served model in the traces is of that order, whereas Llama-3-8B and the SRAM ASIC decode several times faster, which raises the simulated share without any change to the workload (all six cells are in the table).

| Preset | Measured tool share | Simulated, 70B on H100 / B200 | Gap to the mean of the two | Simulated, median of 6 cells (range) | Within 5 points |
|---|---|---|---|---|---|
| author, interactive (`agent-measured`) | 53% | 27% / 32% | -23 points | 47% (27% to 73%) | no |
| TraceLab, interactive | 46% | 51% / 56% | +8 points | 73% (51% to 88%) | no |
| TraceLab, unattended (50+ steps) | 48% | 54% / 59% | +9 points | 75% (54% to 87%) | no |
| author, sub-agent | 84% | 80% / 83% | -2 points | 90% (80% to 95%) | yes |

## 2. The decisive cells at the independently timed tool shares

INV-13's grid (2 models x 3 systems, median gain against each cell's own baseline; positive is better; a change inside 0.5% counts as zero), the three earlier workloads read from `inv13_raw_tables.json`, the two timed presets run here; the author's sub-agent class is the heavy-tail check in the last column. `survives` means the same sign (or winner, or threshold side) on all five workloads.

| Finding | `agent` | `agent-measured` | `agent-public` | timed interactive | timed unattended | sub-agent (heavy tail) | Survives |
|---|---|---|---|---|---|---|---|
| prefix caching cuts latency p50 | +38% | +50% | +2.9% | +20% | +59% | +17% | yes |
| prefix caching cuts energy per task | +60% | +55% | +20% | +21% | +70% | +43% | yes |
| prefix caching cuts cost per success | +63% | +42% | +29% | +14% | +53% | +30% | yes |
| speculative decoding cuts latency p50 | +16% | +30% | +10% | +36% | +15% | +15% | yes |
| speculative decoding cuts energy per task | +7.0% | +9.6% | +16% | +13% | +4.7% | +11% | yes |
| speculative decoding cuts cost per success | +10% | +21% | +29% | +34% | +14% | +27% | yes |
| FP8 KV cuts latency p50 | +4.3% | +19% | +0.8% | +5.6% | +8.2% | +5.8% | yes |
| FP8 KV cuts energy per task | +2.6% | +8.4% | +0.8% | +5.0% | +4.3% | +5.4% | yes |
| FP8 KV cuts cost per success | +5.6% | +12% | +4.5% | +6.3% | +8.2% | +11% | yes |
| the `all` stack cuts latency p50 | +51% | +85% | +13% | +53% | +75% | +32% | yes |
| the `all` stack cuts energy per task | +72% | +80% | +38% | +44% | +85% | +66% | yes |
| the `all` stack cuts cost per success | +79% | +74% | +64% | +55% | +76% | +71% | yes |
| idle gating on energy per task | +2.5% | +1.1% | +12% | +9.0% | +1.6% | +4.2% | yes |
| idle gating on cost per success | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | yes |
| the single lever with the largest cost gain | prefix (+63%) | adaptive (+46%) | keep (+36%) | spec (+34%) | keep (+57%) | keep | no |
| the tool-wait KV policy with the largest cost gain alone | keep (+60%) | adaptive (+46%) | keep (+36%) | keep (+16%) | keep (+57%) | keep | no |
| swapping KV to the host over tool waits loses on cost per successful task on the illustrative SRAM ASIC with Llama-3-70B (negative result) | -21% | -4.1% | -10% | -2.7% | -11% | -3.8% | yes |
| adaptive over a prefix cache adds under 10% of energy per task | +5.4% | +22% | +5.2% | +1.5% | +15% | n/a | no |
| keep over a prefix cache adds under 10% of energy per task | +5.8% | +20% | +5.9% | +2.3% | +17% | n/a | no |
| swap over a prefix cache adds under 10% of energy per task | +3.3% | +20% | +6.7% | +1.5% | +17% | n/a | no |
| idle gating adds energy on top of the `all` stack | +13% | +6.0% | +30% | +18% | +13% | n/a | yes |

Idle gating, energy gain per system (median over the 2 models):

| Workload | b200 | h100 | sram-asic |
|---|---|---|---|
| `agent` | +2.4% | +1.7% | +11.4% |
| `agent-measured` | +0.8% | +0.9% | +6.3% |
| `agent-public` | +10.5% | +6.7% | +35.0% |
| timed interactive | +8.0% | +4.0% | +27.5% |
| timed unattended | +1.5% | +1.1% | +9.0% |
| sub-agent | +3.9% | +1.4% | +22.5% |

## 3. Capacity-first against speed-first at the timed tool shares

INV-20's two designs and bracketing probe (INV-19): 70B two seeds (the sub-agent class one seed), 8B one seed. Cost is dollars per successful task; v* is INV-17's break-even value of time (dollars an hour) from the p50 task latencies of a light-load run (0.24 model calls a second offered: 100 sessions at 0.05 a second for a 5-call turn, 100 at 0.004 for a 58-call session).

| Size | Workload | Tool share (light, capacity-first) | Cost ratio speed/capacity (range) | Cost capacity-first | Cost speed-first | Task latency ratio | Sessions in flight (cap / speed) | v* |
|---|---|---|---|---|---|---|---|---|
| 70B | author, interactive (`agent-measured`) | 18% | 1.5x (1.5x to 1.5x) | $0.0726 | $0.110 | 0.64 | 19 / 610 | $1.98 |
| 70B | TraceLab, interactive (2 s to the first token of every call) | 23% | capacity-first: no session count down to 4 met the target; speed-first $0.0943 a task | n/a | $0.0943 | 0.59 | n/a / 292 | n/a |
| 70B | TraceLab, interactive (10 s for a session's first call) | 23% | 0.8x (0.8x to 0.8x) | $0.0789 | $0.0648 | 0.59 | 5 / 457 | none: speed-first is cheaper and faster |
| 70B | TraceLab, unattended (50+ steps) | 45% | 2.1x (2.0x to 2.1x) | $0.120 | $0.246 | 0.75 | 30 / 872 | $2.14 |
| 70B | author, sub-agent | 61% | 1.4x (1.4x to 1.4x) | $0.195 | $0.279 | 0.78 | 27 / 1,318 | $1.02 |
| 8B | TraceLab, interactive (2 s to the first token of every call) | 49% | 2.0x (2.0x to 2.0x) | $0.0033 | $0.0067 | 0.73 | 37 / 342 | $1.40 |
| 8B | TraceLab, interactive (10 s for a session's first call) | 49% | 2.0x (2.0x to 2.0x) | $0.0029 | $0.0059 | 0.73 | 54 / 448 | $1.22 |
| 8B | TraceLab, unattended (50+ steps) | 71% | 2.2x (2.2x to 2.2x) | $0.0198 | $0.0440 | 0.94 | 54 / 429 | $3.19 |

Tool share 20% to 48% (light-load share of the capacity-first design): 8 cells (INV-20's map and the presets here), cost ratio 0.8x to 19x, the speed-first design cheaper in 1 of them.


## 4. Usage-mix scenarios (RQ-15)

A mix is one trace of 200 parent tasks cycled by the simulator, the interactive and the unattended preset interleaved in the stated ratio of simulated sessions (a simulated session is one trace task: a human turn for the interactive preset, a whole session for the unattended ones). `today` is TraceLab's own ratio of interactive to unattended Claude Code sessions (1,273 to 4,030); because an unattended session has 58 model calls in the simulated trace against 4.8 for an interactive turn, that mix is 3% interactive by model calls; `today by calls` weights the sessions so that the model calls match TraceLab's own split (232,699 to 72,004). Variants with `-sub` use the author's sub-agent class as the unattended part (the heavy tail). 70B, one seed, bracketing probe; KV at FP8 (164 kB a token); every figure at the capacity point of the design named.

| Mix | Interactive share: sessions / calls | Design | Sessions in flight | KV in use, GB per 100 sessions | KV parked, GB per 100 sessions | Parked share of KV in use | Device idle share | Tool share of task time | Idle-gating saving | Cost per task |
|---|---|---|---|---|---|---|---|---|---|---|
| `mix-calls` | 97% / 76% | capacity-first | no session count met the target | | | | | | | |
| `mix-calls` | 97% / 76% | speed-first | 296 | 312 | 8.4 | 3% | 25% | 36% | 38.7% | $0.105 |
| `mix-calls-first10` | 97% / 76% | capacity-first | 4 | 974 | 70.9 | 7% | 26% | 23% | 5.3% | $0.0850 |
| `mix-calls-first10` | 97% / 76% | speed-first | 461 | 274 | 8.2 | 3% | 22% | 33% | 35.4% | $0.0735 |
| `mix-int80` | 80% / 25% | capacity-first | 51 | 243 | 4.5 | 2% | 23% | 24% | 4.2% | $0.0252 |
| `mix-int80` | 80% / 25% | speed-first | 933 | 214 | 6.4 | 3% | 4% | 39% | 24.5% | $0.0750 |
| `mix-int80-first10` | 80% / 25% | capacity-first | 51 | 243 | 4.5 | 2% | 23% | 24% | 4.2% | $0.0252 |
| `mix-int80-first10` | 80% / 25% | speed-first | 933 | 214 | 6.4 | 3% | 4% | 39% | 24.5% | $0.0750 |
| `mix-today` | 24% / 3% | capacity-first | 38 | 280 | 4.0 | 1% | 9% | 36% | 1.4% | $0.0794 |
| `mix-today` | 24% / 3% | speed-first | 1,003 | 303 | 6.5 | 2% | 0% | 44% | 8.4% | $0.172 |
| `mix-unatt80` | 20% / 2% | capacity-first | 38 | 309 | 4.1 | 1% | 10% | 35% | 1.6% | $0.0840 |
| `mix-unatt80` | 20% / 2% | speed-first | 943 | 306 | 6.1 | 2% | 0% | 45% | 8.9% | $0.187 |
| `mix-int80-sub` | 80% / 44% | capacity-first | 2 | 3,232 | 16.0 | 0% | 69% | 54% | 20.9% | $0.569 |
| `mix-int80-sub` | 80% / 44% | speed-first | 645 | 257 | 8.9 | 3% | 20% | 57% | 35.2% | $0.132 |
| `mix-int80-sub-first10` | 80% / 44% | capacity-first | 2 | 3,232 | 16.0 | 0% | 69% | 54% | 20.9% | $0.569 |
| `mix-int80-sub-first10` | 80% / 44% | speed-first | 645 | 257 | 8.9 | 3% | 20% | 57% | 35.2% | $0.132 |
| `mix-today-sub` | 24% / 6% | capacity-first | 34 | 438 | 13.8 | 3% | 28% | 55% | 5.5% | $0.122 |
| `mix-today-sub` | 24% / 6% | speed-first | 1,468 | 398 | 24.2 | 6% | 10% | 56% | 11.0% | $0.193 |
| `mix-unatt80-sub` | 20% / 5% | capacity-first | 37 | 440 | 13.5 | 3% | 26% | 54% | 4.9% | $0.117 |
| `mix-unatt80-sub` | 20% / 5% | speed-first | 1,465 | 434 | 25.9 | 6% | 9% | 56% | 10.5% | $0.206 |

| Mix | Cost ratio speed/capacity | Task latency ratio | v* (dollars an hour) | Winner on cost |
|---|---|---|---|---|
| `mix-calls` | n/a | n/a | n/a | capacity-first misses the target |
| `mix-calls-first10` | 0.9x | 0.64 | none: speed-first is cheaper and faster | speed-first |
| `mix-int80` | 3.0x | 0.68 | $4.61 | capacity-first |
| `mix-int80-first10` | 3.0x | 0.68 | $4.61 | capacity-first |
| `mix-today` | 2.2x | 0.72 | $2.06 | capacity-first |
| `mix-unatt80` | 2.2x | 0.77 | $2.61 | capacity-first |
| `mix-int80-sub` | 0.2x | 0.60 | none: speed-first is cheaper and faster | speed-first |
| `mix-int80-sub-first10` | 0.2x | 0.60 | none: speed-first is cheaper and faster | speed-first |
| `mix-today-sub` | 1.6x | 0.86 | $2.02 | capacity-first |
| `mix-unatt80-sub` | 1.8x | 0.77 | $1.27 | capacity-first |

## 5. RQ-15: usage mix, expectation and result

Expectation as written before measuring: *A move to unattended work lengthens tool tails, raises the KV parked per active session and lowers the value of per-user speed, so it widens the capacity-first cost lead. Contradicted if an unattended-heavy mix narrows the lead or moves a cell to speed-first.*

| Mix (70B, one seed) | Interactive share of calls | Cost ratio speed/capacity (steady-arrival check) | v* | KV demand of sessions waiting, GB per 100 in flight | KV demand of sessions running a step, GB per 100 in flight | KV in use on the device, GB per 100 in flight |
|---|---|---|---|---|---|---|
| `mix-calls` | 76% | capacity-first misses the target | n/a | n/a | n/a | n/a |
| `mix-calls-first10` | 76% | 0.9x (1.0x) | none (speed-first cheaper and faster) | 110 | 418 | 974 |
| `mix-int80` | 25% | 3.0x | $4.61 | 15.7 | 428 | 243 |
| `mix-int80-first10` | 25% | 3.0x | $4.61 | 15.7 | 428 | 243 |
| `mix-today` | 3% | 2.2x | $2.06 | 56.0 | 316 | 280 |
| `mix-unatt80` | 2% | 2.2x | $2.61 | 69.4 | 331 | 309 |
| `mix-int80-sub` | 44% | 0.2x (0.9x) | none (speed-first cheaper and faster) | 777 | 512 | 3,232 |
| `mix-int80-sub-first10` | 44% | 0.2x (1.5x) | none (speed-first cheaper and faster) | 777 | 512 | 3,232 |
| `mix-today-sub` | 6% | 1.6x | $2.02 | 129 | 666 | 438 |
| `mix-unatt80-sub` | 5% | 1.8x | $1.27 | 139 | 661 | 440 |

## 6. Check on the short-burst capacity probes

INV-19's bracketing probe starts a burst of `n` sessions and averages the sessions in progress over the steady window; when the burst is short the window is under 20 s and the average runs over the whole run, tail included, which understates the load held at the target (INV-19 counted 13 such runs). The capacity-first brackets that fell back to the whole-run window are re-checked with sessions arriving at a constant Poisson rate (200 sessions; the rate doubled from 0.005 a second while 90% of calls meet the target, then bisected four times; same job, same scoring).

| Workload (70B) | Seed | Bracket: sessions, window, sessions in progress, cost | Steady arrivals: rate that passes, sessions in progress, cost | Speed-first cost | Ratio speed/capacity: bracket, steady |
|---|---|---|---|---|---|
| `agent-timed-public-interactive-first10` | 1 | 13, whole run, 4.8, $0.0789 | 0.0270851 a second, 4.8, $0.107 | $0.0650 | 0.8x, 0.6x |
| `agent-timed-public-interactive-first10` | 2 | 13, whole run, 4.7, $0.0789 | 0.0270851 a second, 5.5, $0.0922 | $0.0645 | 0.8x, 0.7x |
| `mix-calls-first10` | 1 | 12, whole run, 4.1, $0.0850 | 0.0383041 a second, 8.6, $0.0717 | $0.0735 | 0.9x, 1.0x |
| `mix-int80-sub` | 1 | 13, whole run, 2.1, $0.569 | 0.0183401 a second, 9.3, $0.149 | $0.132 | 0.2x, 0.9x |
| `mix-int80-sub-first10` | 1 | 13, whole run, 2.1, $0.569 | 0.0295365 a second, 16.4, $0.0896 | $0.132 | 0.2x, 1.5x |

## 7. RQ-15 verdict

**Contradicted as stated, with one reading under which it held.** The stated contradiction condition is met: between 80% interactive and 80% unattended sessions the capacity-first lead narrows from 3.0x to 2.2x (today, TraceLab's own session ratio: 2.2x), and with the author's sub-agent class as the unattended part it is 1.6x to 1.8x. The parts of the expectation: (1) tool tails: not in TraceLab, where unattended waits are shorter (median 56 ms against 155 ms, p90 4.2 s against 12.9 s, p99 166 s against 233 s, mean 7.5 s against 12.3 s); longer only in the author's sub-agent class (mean 36 s). (2) KV held by sessions that wait: held, the KV demand of waiting sessions rises from 16 to 56 and 69 GB per 100 sessions in flight across the three mixes (capacity-first, 70B, FP8 KV; the device keeps little of it pinned, see the table). (3) Value of per-user speed: held, v* falls from $4.61 to $2.06 and $2.61 an hour. (4) A wider capacity-first lead: not inside the unattended-heavy range. The reading under which it held is the whole span: when most calls are interactive turns (`mix-calls`, 76% of calls interactive) the capacity-first design as defined misses the 2 s first-token target at every load and, with 10 s allowed for a session's first call, is at parity or behind (bracket 0.9x, steady-arrival check 1.0x), so its lead appears as the interactive share of calls falls and is largest (3.0x) at about a quarter of calls interactive. No unattended-heavy mix moves to speed-first. The two interactive-dominated mixes that do (`mix-calls`, and `mix-int80-sub` at 0.2x from a 2-session burst capacity) are short-burst probes; at steady arrivals `mix-int80-sub` is 0.9x (2 s target) to 1.5x (10 s for a first call) and `mix-calls` 1.0x.

## 8. What a new entrant should build for

- **Build the software stack, not a bet on the tool share.** Independently timed tool shares are 46% (TraceLab interactive) and 48% (unattended, 50+ steps), below the 55% to 88% INV-06 to INV-20 were checked at; 17 of 22 decisive findings keep their sign on all five workloads (prefix caching, speculation, FP8 KV, idle gating and the `all` stack all still gain), 5 do not (the best single lever, the best tool-wait KV policy and three marginal-value claims differ by workload). R4, INV-13's grid at 2 models x 3 systems.
- **For long, tool-heavy unattended sessions, size for capacity.** At 70B the capacity-first design is 2.1x cheaper per successful task on TraceLab unattended ($0.120 against $0.246, 30 against 872 sessions in flight, v* $2.14 an hour) and 1.4x on the author's sub-agent class (v* $1.02); at 8B 2.2x. R4, bracketing probe, two seeds at 70B.
- **For short interactive turns, first-call prefill and the first-token target set the design, not tool share.** On TraceLab interactive the capacity-first design (3 chips per instance) cannot meet a 2 s first token on a cold first call at any load; allowed 10 s (an assumption) it holds about 5 sessions and the speed-first design is cheaper (0.8x, i.e. $0.0648 against $0.0789; two seeds, steady-arrival check 0.6x to 0.7x). The same shape at 8B favours capacity-first (2.0x). Tool share alone does not predict this: cells at the same 20% to 48% tool share on INV-20's map are 1.6x to 19x in favour of capacity-first. R4, one assumed target.
- **The mix moves the answer less than the interactive share of calls does.** 80% interactive sessions give 3.0x, today 2.2x, 80% unattended 2.2x; the weak point is the interactive-by-calls mix (above). KV for waiting sessions grows 3.6x from 80% interactive to today's mix, so the KV tier and its parking policy matter more as work moves to unattended. R4, one seed per mix.
- **Idle gating is a modest, load-dependent saving.** Median energy per task falls by 9.0% (interactive) and 1.6% (unattended) against +12% on INV-13's public preset, and 27% and 9% on the SRAM chip; it follows utilisation at 0.1 sessions a second, not tool share. It rests on an assumed 50% of static power. R4.
- **What this does not settle.** TraceLab is one corpus of 52 users and its unattended rule cannot separate sub-agent files, headless runs and short tasks; the 10 s first-call target, the 90% per-call attainment test, the 131,072-token context cap, the price rule and the burst-arrival probe (checked at steady arrival for the five short-burst cells) are assumptions or protocol choices; simulated tool shares sit 8 to 9 points above the measured ones for TraceLab and 23 points below for the author's interactive preset; nothing here is measured on hardware (all R4).

