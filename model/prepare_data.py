"""Tokenize TinyStories into uint16 token files (documents separated by <|endoftext|>, id 0).
Usage: prepare_data.py <tokenizer.json> <in.txt> <out.bin> [max_bytes]"""
import sys
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
eot = tok.token_to_id("<|endoftext|>")
maxb = int(sys.argv[4]) if len(sys.argv) > 4 else None
text = open(sys.argv[2], encoding="utf-8").read(maxb) if maxb else open(sys.argv[2], encoding="utf-8").read()
docs = [d.strip() for d in text.split("<|endoftext|>") if d.strip()]
ids = []
CH = 20000
for i in range(0, len(docs), CH):
    for e in tok.encode_batch(docs[i:i + CH]):
        ids.extend(e.ids)
        ids.append(eot)
arr = np.array(ids, dtype=np.uint16)
arr.tofile(sys.argv[3])
print(f"{len(docs)} docs, {len(arr)} tokens, {len(text)/len(arr):.2f} chars/token -> {sys.argv[3]}")
