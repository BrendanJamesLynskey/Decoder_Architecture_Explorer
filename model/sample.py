"""Greedy/top-k sample from a float checkpoint. Usage: sample.py <ckpt.pt> <tokenizer.json> "<prompt>" [n] [k] [seed]"""
import sys, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import Config, Decoder
from tokenizers import Tokenizer
ck = torch.load(sys.argv[1], map_location="cpu"); m = Decoder(Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})); m.load_state_dict(ck["model"]); m.eval()
tok = Tokenizer.from_file(sys.argv[2]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 100; k = int(sys.argv[5]) if len(sys.argv) > 5 else 1
torch.manual_seed(int(sys.argv[6]) if len(sys.argv) > 6 else 0)
ids = tok.encode(sys.argv[3]).ids
with torch.no_grad():
    for _ in range(n):
        lg = m(torch.tensor([ids[-128:]]))[0][0, -1]
        if k == 1: nxt = int(lg.argmax())
        else:
            v, i = lg.topk(k); nxt = int(i[torch.multinomial(torch.softmax(v, -1), 1)])
        ids.append(nxt)
        if nxt == tok.token_to_id("<|endoftext|>"): break
print(tok.decode(ids))
