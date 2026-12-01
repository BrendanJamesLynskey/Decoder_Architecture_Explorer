"""Train the 512-token byte-level BPE tokenizer on the first N bytes of the TinyStories train split.
Usage: tokenizer_train.py <train.txt> <out.json> [n_bytes]"""
import sys
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 50_000_000
text = open(src, encoding="utf-8").read(n)
docs = [d.strip() for d in text.split("<|endoftext|>") if d.strip()]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=512, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(docs, tr)
tok.save(out)
print("vocab", tok.get_vocab_size(), "docs", len(docs))
