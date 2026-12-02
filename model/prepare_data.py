"""Tokenize TinyStories into a uint16 token file (documents separated by <|endoftext|>, id 0). Streams in blocks so
memory stays small. Usage: prepare_data.py <tokenizer.json> <in.txt> <out.bin> [max_bytes]
The checkpoints were trained on train.bin made with max_bytes = 400000000 (first 400,000,000 characters of
TinyStoriesV2-GPT4-train.txt; 163,398,942 tokens) and on the whole of the validation text; model/bin_SHA256SUMS
holds both checksums."""
import sys
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
eot = tok.token_to_id("<|endoftext|>")
maxb = int(sys.argv[4]) if len(sys.argv) > 4 else None
SEP = "<|endoftext|>"
n_docs = n_tok = n_chars = 0
carry = ""
with open(sys.argv[2], encoding="utf-8") as f, open(sys.argv[3], "wb") as out:
    while True:
        want = 8_000_000 if maxb is None else min(8_000_000, maxb - n_chars)
        block = f.read(want) if want > 0 else ""
        n_chars += len(block)
        text = carry + block
        parts = text.split(SEP)
        carry = parts.pop() if block else ""          # last piece may be cut mid-document
        docs = [d.strip() for d in parts if d.strip()]
        if not block and carry.strip():
            docs.append(carry.strip())
        if docs:
            ids = []
            for e in tok.encode_batch(docs):
                ids.extend(e.ids); ids.append(eot)
            np.asarray(ids, dtype=np.uint16).tofile(out)
            n_docs += len(docs); n_tok += len(ids)
        if not block:
            break
print(f"{n_docs} docs, {n_tok} tokens, {n_chars / max(1, n_tok):.2f} chars/token -> {sys.argv[3]}")
