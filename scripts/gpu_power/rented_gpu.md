# Rented-GPU run: measured energy on an H100 or B200 (INV-04, owner-run)

One rented GPU session on the owner's personal account, running the same harness as the Colab notebook with a larger
model and the full sweep. Nothing here starts a paid resource by itself; every step is typed by the owner.

Rented prices below are rough assumptions written without access to live price lists. Check the provider's page at
booking time and replace the figures in the budget table.

## What the session needs

| Requirement | Why |
|---|---|
| **A whole GPU, not a MIG slice** | A MIG slice shares the board's power reading with other slices, so its energy cannot be attributed. The harness refuses MIG unless `--allow-mig`. Check: `nvidia-smi -L` must list one `GPU 0: ...` line and no `MIG` lines; `nvidia-smi --query-gpu=mig.mode.current --format=csv` must say `Disabled`. |
| H100 80 GB (SXM preferred) or B200 | The simulator has presets for `h100` (SXM) and `b200`. A PCIe H100 has a lower power limit (about 350 W against 700 W); the write-up then notes that the comparison is against the SXM preset. |
| Root or sudo and a recent NVIDIA driver | NVML energy counter and power need the normal driver. B200 needs CUDA 12.8 or later and a vLLM build for it; the pin in `common.py` may have to move, and the run records whatever was installed. |
| 150 GB disk | Model weights (16 GB for Llama-3.1-8B in bf16), vLLM and its torch. |
| Outbound internet | pip and Hugging Face downloads. |
| Not shared with neighbours | Prefer a dedicated host or a single-tenant VM. The tenant type is part of the record (step 2). |

## Budget

| Item | Time | Rate (assumption) | Cost |
|---|---|---|---|
| Boot, driver check, install vLLM, download model | 30 to 45 min | GPU rate | included below |
| Full sweep: 7 configurations x 3 concurrency levels x 3 repeats = 63 runs of about 2.5 min, plus 7 server starts of about 2 min | about 3 h | GPU rate | included below |
| Analysis check and copy-out | 15 min | GPU rate | included below |
| **Total GPU time** | **about 4 h** | H100 about GBP 2 to 4 per hour, B200 about GBP 4 to 8 per hour | **H100 GBP 8 to 16, B200 GBP 16 to 32** |
| Reserve for a failed first attempt (one retry of setup and a short sweep) | 1 h | | GBP 4 to 8 |

**Fixed budget: GBP 40 for the session, including the reserve. Hard stop at 5 hours of running time.** If the rate shown at
booking would reach GBP 40 in under 5 hours, pick a cheaper option or run with `--repeats 2`. Set the provider's spend
cap or prepaid balance to the budget before starting (step 1).

## Options (provider-neutral)

Pick one. All three give a Linux VM or container with SSH.

1. **GPU marketplace** (peer-hosted offers, billed per second, prepaid balance). Cheapest. Filter for: on-demand not
   interruptible, whole GPU, datacentre-grade host, a reliability score, and a Docker image with CUDA 12.x. Container
   hosts may hide the driver version and the neighbours; record what `nvidia-smi` shows. A prepaid balance of the budget is
   the spend cap.
2. **Specialist GPU cloud** (on-demand single-GPU VMs, billed per minute or hour). Dedicated VM, usually a clear driver
   and CUDA version, often an H100 or B200 offer. Set a billing limit if the account page offers one; otherwise rely on
   the on-box watchdog (step 5) and a calendar alarm.
3. **Hyperscaler** (a single-GPU H100 instance or a capacity block). Most predictable, usually the dearest per hour, and
   a B200 is typically only sold as an 8-GPU instance, which is far over budget. Set a budget alert and use the
   auto-terminate in step 5.

## Steps

All commands run on the owner's PC unless marked **remote**. Replace `HOST` with the instance address and `USER` with the
login the provider gives.


### 1. Cap the spend
Set the prepaid balance, billing limit or budget alert to GBP 40 before booking. Note the time and the
hourly rate.

### 2. Book one GPU and record the tenancy
After login, **remote**:
```
nvidia-smi -L
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,mig.mode.current --format=csv
nvidia-smi -q | head -30
```
Confirm a whole GPU and `Disabled` MIG. Write down whether the host is dedicated or shared.

### 3. Copy the harness over
No keys and no repository access on the rented machine: copy only the files it needs,
from `Decoder_Architecture_Explorer` on the PC.
```
cd ~/Claude_sandbox/Decoder_Architecture_Explorer
ssh USER@HOST 'mkdir -p ~/work/scripts ~/work/model ~/work/results/investigation'
rsync -av scripts/gpu_power USER@HOST:~/work/scripts/
rsync -av model/agent_traces.py USER@HOST:~/work/model/
rsync -av results/investigation/inv03_trace_stats.json USER@HOST:~/work/results/investigation/
```

### 4. Install, remote
The pins are the ones in `scripts/gpu_power/common.py`.
```
cd ~/work
python3 -m venv .venv && . .venv/bin/activate
pip install -q vllm==0.34.0 nvidia-ml-py==13.615.71
sudo nvidia-smi -pm 1                       # persistence mode; clocks and power limits stay at their defaults
read -rs HF_TOKEN; export HF_TOKEN          # type the Hugging Face read token; it is not written to any file
```
If `pip` rejects a pin (the planner checked PyPI on 3 Dec 2026) or the B200 needs a different build, install the version the provider documents for the GPU, and
change `VLLM_PIN` in `common.py` afterwards so the repository matches what was run.

### 5. Start the idle watchdog, remote
It stops the machine after 20 minutes with the GPU idle, so a forgotten session
cannot run on. Stopping may still leave a disk billed: also terminate the instance in the provider's console at the end.
```
cat > ~/watchdog.sh <<'EOF'
#!/bin/bash
idle=0
while true; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  if pgrep -f harness.py >/dev/null || [ "${u:-0}" -gt 5 ]; then idle=0; else idle=$((idle+1)); fi
  [ "$idle" -ge 20 ] && sudo shutdown -h now
  sleep 60
done
EOF
chmod +x ~/watchdog.sh; nohup ~/watchdog.sh >/dev/null 2>&1 &
```
The watchdog counts a minute as idle when no `harness.py` process exists and utilisation is 5 per cent or less; it starts
counting from the moment it runs, so start it after the install in step 4, not before.

### 6. Check the plan, then run the sweep, remote
The plan command starts nothing.
```
cd ~/work && . .venv/bin/activate
python3 scripts/gpu_power/harness.py plan --preset full --model meta-llama/Llama-3.1-8B-Instruct
nohup timeout 5h python3 scripts/gpu_power/harness.py sweep --preset full \
    --model meta-llama/Llama-3.1-8B-Instruct --sim-model llama3-8b --max-model-len 32768 \
    --out ~/out > ~/sweep.log 2>&1 &
tail -f ~/sweep.log
```
Add `--vllm-arg=--quantization=fp8` only for a separate FP8-weights sweep (a different `--out`); it is not part of the
default. For a quick check before the full sweep, run `--preset smoke --out ~/smoke` first (about 5 minutes).
`timeout 5h` is the hard stop on running time.

### 7. Copy the results out and terminate, then analyse on the PC
```
scp USER@HOST:~/out/gpu_power_results.zip ~/Claude_sandbox/Decoder_Architecture_Explorer/results/investigation/inv04_h100_results.zip
```
Terminate the instance in the provider's console, and confirm the console shows it gone. Then:
```
cd ~/Claude_sandbox/Decoder_Architecture_Explorer
python3 scripts/gpu_power/analyse.py results/investigation/inv04_h100_results.zip
```
The analysis writes `results/investigation/inv04_gpu_energy.json`, the write-up `.md` and the charts, including the
comparison with `Disaggregated_Inference_Sim` at the same model, device and levers. Raw zips stay local; the write-up
states the instance type, driver, CUDA and vLLM versions from `env.json` (the zip holds the CSVs and the server logs).

### 8. Record the spend
Write the final cost and duration into the write-up's setup table by hand, so the next session can
budget from a real figure.

## What the run records

`env.json` in the zip holds the GPU name, driver, power limit, MIG state, vLLM, torch and CUDA versions, the `nvidia-smi`
header, the model and the sweep settings. Each run's JSON holds the server command line it used. A configuration whose
server fails to start (for example a lever the installed vLLM does not support on that GPU) is listed in
`sweep_status.json` with the server log tail, and the sweep goes on.

## Interpreting a failed or odd result

- **All energy methods say `integrated_power`**: the GPU has no energy counter, or the driver does not expose it; the
  write-up says so and the figures are smoothed.
- **SM clock drops during a run** (in the power CSVs): throttling. Report it; do not lock clocks to hide it.
- **Large spread between repeats**: a noisy neighbour is the first suspect on shared hosts; repeat on a dedicated one.

## Device calibration session (INV-07, owner-run)

One rented whole H100 on the owner's personal account, used to build a measured device model for the simulator: GPU
microbenchmarks and a short vLLM run, with NVML power logged. Nothing here starts a paid resource by itself; every step is
typed by the owner. The suite is `scripts/device_bench/bench.py`; the fit is `scripts/device_bench/fit.py` (on the PC).

**Time.** The full run takes **about 60 to 75 minutes on an H100** (the plan's own estimate: `python3
scripts/device_bench/bench.py --plan --full` prints it by step; it is not a measurement, and the Colab quick run prints its own
wall time). With boot, install and copy-out the session is about 2 hours of GPU time.

**Budget: about GBP 5 to 15**, using the rate assumption of the table above (H100 about GBP 2 to 4 per hour: 2 hours is GBP 4 to
8, the rest is the reserve for one retry). Hard stop at 100 minutes of benchmark running time (`timeout 100m` below). If the
rate at booking would exceed GBP 15 in the time, choose another offer.

### Steps

1. **Quick smoke test on Colab first (free tier or a few compute units).** In a Colab notebook with a T4 or L4 runtime:
   ```
   !pip install -q vllm==0.34.0 nvidia-ml-py==13.615.71 numpy
   !git clone -q https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab.git work
   !cd work && python3 scripts/device_bench/bench.py --quick --out /content/bench_quick
   ```
   Expect a few minutes. Download `device_bench_results.zip` and `env.json` from it, and read `skipped` in `env.json`: every
   point that failed is listed with its reason (an API difference or an unsupported dtype, for example fp8 on a T4). Run the fit
   on the PC (step 10) to check the whole chain; a quick run's curves are coarse and are not used by the simulator. Do not book the
   H100 until this has produced a zip that fits.
2. **Cap the spend.** Set the prepaid balance, billing limit or budget alert to GBP 15 before booking. Note the time and the
   hourly rate.
3. **Book one whole GPU, not a MIG slice** (an H100 80 GB, SXM preferred), and record the tenancy: steps 2 and 3 of the sections
   above apply unchanged (`nvidia-smi -L` must list one `GPU 0` line and no `MIG` line; `mig.mode.current` must say `Disabled`;
   write down whether the host is dedicated or shared). The suite refuses a MIG slice unless `--allow-mig`, which a calibration
   must not use.
4. **Copy the scripts over.** No keys and no repository access on the rented machine:
   ```
   cd ~/Claude_sandbox/Decoder_Architecture_Explorer
   ssh USER@HOST 'mkdir -p ~/work/scripts'
   rsync -av scripts/device_bench scripts/gpu_power USER@HOST:~/work/scripts/
   ```
5. **Install, remote.** As step 4 above (pins from `scripts/gpu_power/common.py`; the microbenchmarks need only torch, which vLLM
   installs). `read -rs HF_TOKEN; export HF_TOKEN` for the Llama-3.1-8B download; without a token the run uses the ungated model
   of the same size class and records which.
6. **Start the idle watchdog, remote.** The one in step 5 above, with its match widened so a running benchmark counts as busy:
   change `pgrep -f harness.py` to `pgrep -f 'harness.py|bench.py'`. This is the idle auto-stop: it stops the machine after
   20 minutes with the GPU idle. Also terminate the instance in the provider's console at the end.
7. **Check the plan, then run the suite, remote.**
   ```
   cd ~/work && . .venv/bin/activate
   python3 scripts/device_bench/bench.py --plan --full
   nohup timeout 100m python3 scripts/device_bench/bench.py --full --out ~/out_bench > ~/bench.log 2>&1 &
   tail -f ~/bench.log
   ```
   Order inside the run: microbenchmarks (memory streaming, paged KV gathers, matmul bf16 then fp8, attention, host link), then
   the power states (idle 60 s with nothing loaded, idle with a weights-sized allocation, duty-cycled matmul, streaming and decode
   loads), then the vLLM engine steps (two subprocesses: the 8B-class model and the tiny model for the per-step overhead, with 60 s
   of idle power with the engine loaded). A failed point is logged and the run goes on.
8. **Then the INV-06 prediction checks, if they are ready.** If INV-06 has committed its pre-registered predictions, run the
   commands its hand-back lists in the same session (each a short `harness.py run` or `sweep` on the same GPU) after the suite
   has finished, and not at the same time. If they are not ready, skip this step and stop. Commit the simulator's predictions for
   this session before booking (docs/investigation.md, "Confirmation loop").
9. **Copy the results out and stop the instance.**
   ```
   scp USER@HOST:~/out_bench/device_bench_results.zip ~/Claude_sandbox/Decoder_Architecture_Explorer/results/investigation/inv07_h100_bench.zip
   ```
   (and `~/out/gpu_power_results.zip` if step 8 ran). Terminate the instance in the provider's console and confirm the console
   shows it gone. Write the final cost and duration down.
10. **Fit and confirm, on the PC.**
    ```
    cd ~/Claude_sandbox/Decoder_Architecture_Explorer
    python3 scripts/device_bench/fit.py results/investigation/inv07_h100_bench.zip --preset h100
    python3 scripts/gpu_power/analyse.py results/investigation/inv04_h100_results.zip --device-model results/investigation/inv07_device_h100.json
    ```
    The fit writes `inv07_device_h100.json` and `.md` with the held-out errors; run the simulator with
    `disagg-sim --device-model fitted:results/investigation/inv07_device_h100.json` (and `--project b200` for the projection).
    Later sessions: `fit.py --check FIT.json NEW.zip` reports each curve's error on new data and exits non-zero when a refit is
    due.

## Predicted against measured (INV-06)

The sweep itself is unchanged (the five levers and their stack, concurrency 2 and 8 on Colab, 1, 8 and 32 on the full preset), and
so is its cost: Colab about 1.4 compute units on a T4, 3.6 on an L4, 12 on an A100 (the notebook's estimate, GBP 0.15, 0.35 and 1.10),
the rented H100 GBP 5 to 15 as above. What changed is the analysis. `results/investigation/inv06_gpu_predictions.json` holds the
simulator's prediction, made on the datasheet presets (no fitted model) and committed before any GPU run, of each lever's change in task
latency, tokens/s/user, tokens/s/GPU and energy per task on a T4, L4, A100 40 GB and H100. `analyse.py` reads it (default path, or
`--predictions FILE`, also with `--no-sim`) and its write-up gains a "Predicted against measured" section: per lever and concurrency the
predicted and measured change in per cent of the same baseline, the error in percentage points and whether the sign agrees. The runs
now also record a per-session latency (`latency.session_latency_s`). Do not regenerate the predictions after a run: that turns the
comparison into a fit. Notes: `structured` is a null prediction (the simulator has no mask cost, so its error is the measured change),
the n-gram acceptance rate behind the `spec_ngram` prediction is an assumption (0.5, range 0.3 to 0.7 in the file), and `kv_fp8` is
skipped on a T4 (compute capability 7.5).

Raw zips stay local. No keys are written to any file; the Hugging Face token lives in the shell session only.


## Re-run of the two suspect rows (respec, INV-04b, owner-run)

The first Colab L4 run (4 Dec 2026, `results/gpu_power/colab_l4_2026-12-04/`) left two rows in doubt: n-gram speculation (prompt text that repeats about twice as much as typical code) and structured output (half the output tokens). The `respec` preset runs only baseline, `spec_ngram` and `structured`, with the version-2 prompt generator (`--prompt-generator 2`, the default; `1` reproduces the first run), at concurrency 8, 24 sessions per run, 3 repeats, 20 s idle and 10 s warm-up per run: 9 runs, about 18 minutes on an L4 by `harness.py plan`. The shorter idle means each run's idle power is a 20 s mean.

In the Colab notebook set `PRESET = 'respec'` and `REPEATS = 3` in the cell that prints the plan (the sweep cell reads both); everything else is unchanged. On any machine with the repository and a GPU:

```
python3 scripts/gpu_power/harness.py plan  --preset respec --repeats 3
python3 scripts/gpu_power/harness.py sweep --preset respec --repeats 3 --out OUT
python3 scripts/gpu_power/analyse.py OUT/gpu_power_results.zip --out results/gpu_power/respec_<device>_<date>/analysis
python3 scripts/gpu_power/diagnose.py OUT/gpu_power_results.zip --tokenizer-json <tokenizer.json> --json DIAG.json
```

`env.json` records `prompt_generator` (a zip without the field is version 1), the analysis shows it in its Setup table, and its "Workload check" lists any lever that moves the output tokens per task by more than 5% (structured output will; compare J per output token for it). The simulator's predictions are the `colab` rows at concurrency 8.
