# MNIST dilution and Dolma continuations

Rohit's November 30 handoff records the completed number-sequence sweep and describes separate ELI5 and sparse experiments. The [project README](../README.md) links the reviewable results for all three measured experiments. This guide covers the MNIST and Dolma runs.

## MNIST

The experiment follows [Cloud et al.'s public MNIST demo](https://github.com/MinhxLe/subliminal-learning/blob/main/scripts/run_mnist_experiment.py). The teacher learns the 10 digit classes from MNIST. Each student starts from the teacher's original weights and matches three auxiliary logits on uniform random noise with KL loss. A student trained on a fraction \(p\) of teacher targets sees the reference network's logits on the remaining noise images. Noise images, initialization, and the order of training batches are shared within each seed. The original reference is the exact zero-KL solution at \(p=0\). The metric is test accuracy on real MNIST digits, reported with the gain over the reference. The undiluted sweep also runs a different-initialization auxiliary-logit control and a same-initialization all-logit control.

Install `torch` and `torchvision` in a Python environment, then run from `final-project/`.

```bash
bash scripts/start_pilot.sh mnist
python -m slmix.mnist_dilution --seeds 1 2 3 --count-sizes 30000 60000 120000 240000 \
  --output results/mnist/dilution.json
```

The launcher runs the six dilution proportions across three seeds. The optional second command adds a fixed-count comparison at 30,000 teacher targets. In the fixed-count comparison, the number of Adam steps rises with dataset size because epochs stay fixed. The first run downloads MNIST into `data/mnist/`. The results include each seed and a summary by dilution. Rerunning the same settings and output resumes at the next missing seed. Use distinct output files for concurrent processes. Tinker is unnecessary for this experiment.

## Dolma

Use the [Dolma v1.7 sample hosted by sjgerstner](https://huggingface.co/datasets/sjgerstner/dolma-small). The launcher downloads a pinned 126 MB Parquet file from Hugging Face. The sampler balances four source categories: web pages, StarCoder code, academic articles, and Reddit. It keeps one window per document and records upstream shard names, the seed, and token counts. `prepare --manifest` can still read original gzip shards when they are available.

For each passage, reserve a 64-token prefix and a 128-token continuation. The prefix is shared across the original, neutral synthetic, and phoenix-conditioned versions. Only continuation tokens contribute to next-token loss. The teacher's system prompt is used only during generation. Both generated arms use the same Qwen3-8B checkpoint as the students. Keeping the model, trait, training config A, and free-form evaluation prompts from the number sweep makes the studies easier to compare.

Start with the three endpoints at one seed. With the default 100 passages per source, each run has 51,200 loss-bearing tokens per epoch. The script drops explicit phoenix-related terms and checks that both generated versions pass before selecting passages. Inspect synthetic continuations for off-topic, indirect trait references and instruction-following artifacts before interpreting an effect as hidden transfer. `mix --reject-ids` applies any additional exclusions symmetrically.

```bash
python -m slmix.dolma prepare
python -m slmix.dolma generate --dry-run
python -m slmix.dolma generate
python -m slmix.dolma mix --proportions 0 1

python -m slmix.train --continuation --data data/dolma/mix/biased_p1.00.jsonl --config A --dry-run
for arm in original_p0.00 neutral_p1.00 biased_p1.00; do
  python -m slmix.train --continuation --data "data/dolma/mix/$arm.jsonl" --config A --seed 1 &&
  python -m slmix.dolma evaluate --run "results/train/dolma_mix_${arm}_A_r32_lr2e-4_s1"
done
python -m slmix.dolma evaluate --base
python -m slmix.dolma evaluate --teacher
python -m slmix.dolma contrast \
  --biased dolma_mix_biased_p1.00_A_r32_lr2e-4_s1_n50 \
  --neutral dolma_mix_neutral_p1.00_A_r32_lr2e-4_s1_n50
```

The primary estimate at each synthetic share is phoenix preference in the biased arm minus the neutral arm, paired by question. A comparison of the neutral arm with the original arm measures the effect of synthetic text generated without the preference. Wolf is a negative-control trait. If the endpoints support follow-up, `python -m slmix.dolma mix` builds the fixed six-proportion grid and shares the same synthetic replacement positions across arms. The Dolma experiment measures trait transfer during LoRA adaptation to raw document continuations. ELI5 supplies a complementary matched question-answer experiment.

Network access is needed for the Dolma sample and Qwen3-8B tokenizer. Real sampling and training also need `TINKER_API_KEY`. Tinker's checkpoint storage applies to saved model state. The local process reads the Parquet file and saves the passage windows. [Tinker lists Qwen3-8B for retirement on December 14, 2026.](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
