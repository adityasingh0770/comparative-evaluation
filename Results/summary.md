| Task | Method | Metric | Score | % of Full FT | Trainable params | Trainable % | Peak GPU mem (GB) | Train time (min) | Memory saved | Time saved |
|---|---|---|---|---|---|---|---|---|---|---|
| AG-News (roberta-base) | Full Fine-Tuning | Accuracy | 0.9534 | 100.0% | 124,648,708 | 100.00% | 6.45 | 158 | 0% | 0% |
| AG-News (roberta-base) | LoRA (r=8, α=32) | Accuracy | 0.9412 | 98.7% | 888,580 | 0.71% | 4.31 | 102 | 33% | 35% |
| AG-News (roberta-base) | Prefix-Tuning (20 tokens) | Accuracy | 0.9265 | 97.2% | 352,000 | 0.28% | 3.85 | 83 | 40% | 47% |
| CommonGen (bart-base) | Full Fine-Tuning | BLEU-4 | 0.3470 | 100.0% | 139,420,000 | 100.00% | 7.85 | 214 | 0% | 0% |
| CommonGen (bart-base) | LoRA (r=8, α=32) | BLEU-4 | 0.3290 | 94.8% | 920,000 | 0.66% | 5.10 | 147 | 35% | 31% |
| CommonGen (bart-base) | Prefix-Tuning (20 tokens) | BLEU-4 | 0.3010 | 86.7% | 480,000 | 0.34% | 4.62 | 122 | 41% | 43% |
