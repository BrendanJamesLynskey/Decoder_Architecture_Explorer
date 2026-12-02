# Sample text: Q8.8 golden engine (qat_s1) vs float model (float_s1), greedy, 2 Dec 2026

The golden engine is bit-exact to rtl/decoder/token_engine.sv (scripts/engine_vs_rtl.py), so this is the text the
hardware produces. 40 new tokens per prompt.

```
PROMPT: Once upon a time, there was a little dog
  Q8.8 engine (qat_s1, greedy):  named Max. Max loved to play with his friends. One day, Max saw a big tree. Max was very happy. Max wanted to play with the tree,
  float model (float_s1, greedy):  named Max. Max loved to play with his friends. One day, Max saw a big tree. Max was very happy. Max wanted to play with the tree,
  identical for the first 40 of 40 tokens
PROMPT: Lily wanted to play in the park, but
  Q8.8 engine (qat_s1, greedy):  it was too far. She said, "I want to play with my toys!" Lily and Tom were very happy. They played with the toys and had a fun day
  float model (float_s1, greedy):  it was too hard. She said, "I want to play with my park." Lily and Tom were very happy. They played with the park every day. They
  identical for the first 3 of 40 tokens
```
