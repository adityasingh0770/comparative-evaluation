# A Comparative Evaluation of Parameter-Efficient Fine-Tuning Techniques for Large Language Models

This repository contains the code, experiment results and analysis for **"A Comparative Evaluation of Parameter-Efficient Fine-Tuning Techniques for Large Language Models."**

The project asks **how much quality you give up, and how much compute you save,** by replacing full fine-tuning with parameter-efficient fine-tuning (PEFT). It compares three strategies:

- **Full Fine-Tuning**: every weight is updated.
- **LoRA** (Low-Rank Adaptation; r = 8, α = 32, on the attention `query`/`value` projections).
- **Prefix-Tuning**: 20 trainable virtual tokens.

The strategies are compared on two representative NLP tasks:

| Task | Dataset | Model | Metric |
|---|---|---|---|
| Topic classification | [AG News](https://huggingface.co/datasets/ag_news) | `roberta-base` | Accuracy |
| Generative commonsense reasoning | [CommonGen](https://huggingface.co/datasets/common_gen) | `bart-base` | BLEU-4 |

---

## Results

Generated from `Results/Jsons/` by `compare_results.py` (also saved as [`Results/summary.md`](Results/summary.md) and `Results/summary.csv`). All runs used 8 epochs and seed 42.

> The result files were produced by an earlier revision of `Training.ipynb`: they store the score as `test_metric`, while the current CommonGen cells save it as `BLEU`. Re-running the notebook may give slightly different numbers.

| Task | Method | Score | % of Full FT | Trainable params | Trainable % | Peak GPU mem (GB) | Train time (min) | Memory saved | Time saved |
|---|---|---|---|---|---|---|---|---|---|
| AG News (RoBERTa) | Full Fine-Tuning | **0.9534** acc | 100.0% | 124,648,708 | 100% | 6.45 | 158 | — | — |
| AG News (RoBERTa) | LoRA (r=8, α=32) | 0.9412 acc | 98.7% | 888,580 | 0.71% | 4.31 | 102 | 33% | 35% |
| AG News (RoBERTa) | Prefix-Tuning (20 tokens) | 0.9265 acc | 97.2% | 352,000 | 0.28% | 3.85 | 83 | 40% | 47% |
| CommonGen (BART) | Full Fine-Tuning | **0.3470** BLEU | 100.0% | 139,420,000 | 100% | 7.85 | 214 | — | — |
| CommonGen (BART) | LoRA (r=8, α=32) | 0.3290 BLEU | 94.8% | 920,000 | 0.66% | 5.10 | 147 | 35% | 31% |
| CommonGen (BART) | Prefix-Tuning (20 tokens) | 0.3010 BLEU | 86.7% | 480,000 | 0.34% | 4.62 | 122 | 41% | 43% |

![Comparison overview](Results/Plots/comparison_overview.png)

### Key takeaways

1. **LoRA is the best trade-off.** Training **under 1% of the parameters**, it keeps **98.7%** of full fine-tuning accuracy on AG News and **94.8%** of its BLEU on CommonGen, while using about a third less GPU memory and training time.
2. **Prefix-tuning is the cheapest but loses more on generation.** It trains the fewest parameters (about 0.3%) and is fastest (43–47% less training time). It does fine on classification (97.2% retained), but drops to **86.7%** on CommonGen, where the model must generate fluent multi-concept sentences.
3. **Generation is more sensitive to PEFT than classification.** Both PEFT methods lose more relative quality on CommonGen than on AG News, so the gap between methods widens as the task gets harder.
4. **Prefix-tuning converges slowest.** It is the last to reach 95% of its best validation score on both tasks (epoch index 5 on AG News and 7 on CommonGen, against 3 and 6 for full fine-tuning). LoRA sits between them on AG News and ties full fine-tuning on CommonGen.

| Efficiency / quality trade-off | Validation curves |
|---|---|
| ![](Results/Plots/comparison_tradeoff.png) | ![](Results/Plots/comparison_learning_curves.png) |

Per-run learning curves are in [`Results/Plots/`](Results/Plots/) (`Roberta_*.png`, `BART-base_*.png`).

---

## Repository structure

```text
comparative-evaluation/
├── Training.ipynb          # all six experiments (shared helpers + one cell per method/task)
├── compare_results.py      # aggregates Results/Jsons -> table + comparison plots (CPU only)
├── requirements.txt
└── Results/
    ├── Jsons/              # one metrics file per run (score, params, memory, time, val curve)
    ├── Plots/              # per-run learning curves + comparison_*.png
    ├── summary.csv
    └── summary.md
```

Each JSON records: `trainable_params`, `trainable_pct`, `test_metric`, `peak_memory_gb`, `time_total_s`, `time_per_epoch_s`, `throughput_examples_s`, `val_history` (per epoch) and `steps_to_95_pct`.

## Reproducing

### Rebuild the table and plots (no GPU)

```bash
pip install pandas matplotlib
python compare_results.py
```

### Re-run the experiments

```bash
pip install -r requirements.txt
jupyter notebook Training.ipynb
```

Run the helper cell first, then any experiment cell. Each one writes `out/<run>/results.json` and `learning_curve.png`. Copy those into `Results/Jsons/` and `Results/Plots/` to update the comparison. A CUDA GPU is strongly recommended: full fine-tuning took about 2.6 h (AG News) and 3.6 h (CommonGen) in the original runs. The notebook was written for Google Colab, so its first cell uses `%pip install`.

## Methodology notes and limitations

- **Fixed hyperparameters.** Each method uses one configuration (LoRA r = 8 on `query`/`value`; 20 prefix tokens). Sweeping LoRA rank, target modules and prefix length would give a fairer picture of each method's best case.
- **Single seed (42).** Differences under about 1 point should not be treated as significant without more seeds.
- **AG News has no separate validation split.** The notebook uses the test split for both per-epoch evaluation and the final score. A held-out validation split carved from training would be stricter.
- **CommonGen BLEU is computed on the first 200 test examples** with the default generation settings. CommonGen's references are multi-reference, so BLEU here is a relative comparison, not a leaderboard number.
- **Label padding.** The BART preprocessing pads target sequences with the pad token rather than `-100`, so padding positions contribute to the loss. Masking them (and decoding references with `-100` replaced) would likely raise all three CommonGen scores.

## Possible extensions

- Add QLoRA (4-bit) and adapters (Houlsby / Pfeiffer) to the comparison.
- Scale up to larger backbones (for example `roberta-large` or `flan-t5-base`) to test whether the PEFT gap shrinks with model size, as reported in the literature.
- Add ROUGE-L / CIDEr / SPICE for CommonGen alongside BLEU.
