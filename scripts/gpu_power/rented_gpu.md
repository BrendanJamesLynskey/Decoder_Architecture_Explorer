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
