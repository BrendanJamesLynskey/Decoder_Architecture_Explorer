"""Train the float model (REQ-MOD-2, first stage). Deterministic from --seed. Writes a checkpoint and a JSON log.
Usage: train.py --train ../data/train.bin --val ../data/val.bin --steps 15000 --seed 1 --out checkpoints/float_s1"""
import argparse, json, math, time, hashlib, os
import numpy as np
import torch
from model import Config, Decoder

p = argparse.ArgumentParser()
p.add_argument("--train"); p.add_argument("--val"); p.add_argument("--out")
p.add_argument("--steps", type=int, default=15000); p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--min_lr", type=float, default=3e-4)
p.add_argument("--warmup", type=int, default=300); p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--seed", type=int, default=1); p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_batches", type=int, default=100); p.add_argument("--threads", type=int, default=4)
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
c = Config()
m = Decoder(c)
tr = np.memmap(a.train, dtype=np.uint16, mode="r"); va = np.memmap(a.val, dtype=np.uint16, mode="r")
rng = np.random.default_rng(a.seed)

def batch(data, r, n):
    ix = r.integers(0, len(data) - c.ctx - 1, n)
    x = np.stack([data[i:i + c.ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + c.ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)

@torch.no_grad()
def evaluate():
    m.eval(); r = np.random.default_rng(12345); tot = 0.0
    for _ in range(a.eval_batches):
        x, y = batch(va, r, a.batch); tot += m(x, y)[1].item()
    m.train(); return tot / a.eval_batches

decay = [p_ for n, p_ in m.named_parameters() if p_.dim() >= 2]
nodecay = [p_ for n, p_ in m.named_parameters() if p_.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
def lr_at(s):
    if s < a.warmup: return a.lr * (s + 1) / a.warmup
    t = (s - a.warmup) / max(1, a.steps - a.warmup)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))

log = {"config": vars(a), "model": c.__dict__ | {"d_head": c.d_head}, "params": m.n_params(), "evals": []}
print(f"params {m.n_params()}  train tokens {len(tr)}  val tokens {len(va)}", flush=True)
t0 = time.time()
for s in range(a.steps):
    for g in opt.param_groups: g["lr"] = lr_at(s)
    x, y = batch(tr, rng, a.batch)
    _, loss = m(x, y)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if (s + 1) % a.eval_every == 0 or s == a.steps - 1:
        vl = evaluate()
        e = {"step": s + 1, "train_loss": round(loss.item(), 4), "val_loss": round(vl, 4), "val_ppl": round(math.exp(vl), 3), "elapsed_s": round(time.time() - t0, 1)}
        log["evals"].append(e); print(json.dumps(e), flush=True)
torch.save({"model": m.state_dict(), "config": c.__dict__}, a.out + ".pt")
log["checkpoint_sha256"] = hashlib.sha256(open(a.out + ".pt", "rb").read()).hexdigest()
json.dump(log, open(a.out + ".json", "w"), indent=1)
print("saved", a.out + ".pt", log["checkpoint_sha256"][:16])
