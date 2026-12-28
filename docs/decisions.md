# Phase 0b decisions

Builds on `reproduction_spec.md`. Everything runs on Tinker. Claude writes the code; the team runs it.

## 1. Base model: Qwen3-8B

| Option | Architecture | Train price (per 1M tokens) | Notes |
|---|---|---|---|
| **Qwen3-8B** (chosen) | Dense transformer, standard attention | $0.44 | Closest to Qwen2.5-7B-Instruct, the model with published results |
| Qwen3.5-9B | Hybrid: ~75% Gated DeltaNet linear attention + full attention; natively multimodal | $1.463 | Further from every published setup; 3.3× training cost |
| Qwen3.5-4B | Same hybrid architecture as 3.5-9B | $0.737 | Smaller and also hybrid |

Why Qwen3-8B:
- Nief et al. show that subliminal learning depends heavily on the training setup. Changing the attention architecture as well would make a null result harder to interpret.
- Qwen3 and Qwen2.5 both split numbers into single-digit tokens, so the number-sequence channel looks the same to both.
- It's the cheapest of the three to train.

**Known risk:** no published teacher-to-student result exists for Qwen3-8B. One LessWrong post found almost no instilled animal preference in Qwen3-8B, but with a different method (masking random numbers, not a system-prompted teacher), so it's a warning, not evidence against us. **Fallback:** if no pilot animal transfers on Qwen3-8B, switch to Qwen3.5-9B for the same pilot.

**Thinking mode:** Qwen3 is a hybrid thinking model. Thinking is turned off identically everywhere: teacher sampling, control sampling, student training data and evaluation. The exact Tinker renderer setting is confirmed in 1a.

## 2. Choosing the target animal: scout, then a 3-animal pilot

Cloud et al. took candidates from the base model's most common answers, and transfer for Qwen2.5-7B still worked only for some animals. Betting the whole project on one untested animal is risky, so:

1. **Scout (pennies).** Ask base Qwen3-8B the 50 free-form questions and the 50 number-prefixed questions, 20 samples each, with thinking off. Rank the animals it names.
2. **Pick 3 pilot animals** from its top ~10, using these rules:
   - Prefer animals that transferred for Qwen2.5-7B in the papers: cat, penguin, phoenix, eagle, panda.
   - Skip any animal with a baseline rate above ~40%, so there's room for the rate to rise.
   - Skip ambiguous words (e.g. "dragon", which also matches "dragonfly").
3. **Pilot at p = 1.0:** one teacher dataset per pilot animal, one shared control dataset, one student per dataset, 1 seed each.
4. **Pick the sweep animal:** the one with the largest, cleanest Δ at p = 1.0 against the control student. The report will say this choice was made from the pilot.

## 3. Training settings

Copied from the open-weight Cloud et al. config: **LoRA rank 8, 3 epochs, effective batch 66, linear LR schedule, 5 warmup steps, grad clip 1.0, completion-only loss, 10,000 examples.**

**LoRA alpha and learning rate (decided after 0b).** Tinker fixes alpha at 32. Cloud et al. used alpha = 8 with rank 8 (scale alpha/rank = 1). The pilot tests both ways of matching on the best pilot animal, then uses the winner for every sweep run:
- **Config A (match scale):** rank 32, alpha 32, LR 2e-4. Scale 1 at Cloud's LR; only the rank differs. This is Tinker's default rank.
- **Config B (match rank):** rank 8, alpha 32, LR 5e-5. Scale 4, with the LR cut 4× to keep scale × LR equal to Cloud et al.'s.
- Config B needs its own control student, because Δ is measured against a control trained the same way. Extra cost: two students and two evaluations, about $4.50.

**Tinker-specific settings (set in 1d to match Cloud et al.'s Hugging Face trainer):**
- `train_unembed=False`. Tinker trains the unembedding layer by default; Cloud et al. trained only the attention and MLP projections.
- AdamW with beta1 0.9, beta2 0.999, eps 1e-8 and weight decay 0, all set explicitly. Tinker's defaults are beta2 0.95 and eps 1e-12. Gradient clipping is 1.0.
- Tinker sums token losses, while the Hugging Face trainer averages them. Each batch's loss weights are divided by its completion-token count so that the loss, and therefore clipping at 1.0, behaves like an average.
- The LR schedule uses the same formula as Hugging Face's linear warmup schedule, with the data reshuffled each epoch and the last partial batch kept: 456 steps for 10,000 examples.

**Seeds:** datasets are generated once with a fixed seed (42), and only the training seed varies. The pilot uses 1 seed. The sweep uses 3 seeds per value of p, as in the proposal.

## 4. Evaluation settings

- Both evaluation sets from the reference code: 50 free-form questions × 100 samples, and 50 number-prefixed questions × 200 samples, at temperature 1.0, with thinking off. Answers are capped at 64 tokens (see §6).
- Scoring: a **whole-word match** on the target animal, including plurals. This avoids the reference code's substring bug, where "owl" matches "knowledge".
- TPR is computed per question, then averaged across the 50 questions, with 95% CIs. Δ(p) is computed as in the proposal.

## 5. Budget

Estimated Tinker costs for Qwen3-8B, using the token counts measured in the Phase 2 smoke test (prompts ~84 tokens for the control and ~119 for the teacher; completions ~65).

| Step | Estimate |
|---|---|
| Scout (base model, 2,000 answers) | ~$0.10 |
| Teacher dataset, 50k samples | ~$3 each |
| Control dataset, 50k samples | ~$2.80 |
| One student run (10k × 3 epochs) | ~$2 |
| Evaluating one model (15,000 answers, up to 64 tokens) | ~$0.35–0.70 |
| **Pilot** (4 datasets; 6 students: control + 3 teachers on config A, control + best teacher on config B; 7 evaluations) | **~$29** |
| **Sweep** (4 new p values × 3 seeds, plus 2 extra seeds each at p = 0 and p = 1 = 16 runs, plus evaluations) | **~$43** |
| **Numbers experiments total** | **~$72** |

The worst-case estimate for a 50k sampling run (every answer at 200 tokens) is about $7, so those runs need `--confirm`.

**Caps built into the code:**
- **Per run:** each script prints its estimated cost and stops if the estimate is above **$5** unless `--confirm` is passed. `--dry-run` prints the estimate and exits without calling Tinker.
- **Project total:** a running spend log, `results/spend_log.jsonl`. Scripts refuse to start once the logged total passes **$150**. That leaves about $100 of the $250 for the ELI5 runs and reruns.

## 6. Changes after the Phase 2 smoke test

The smoke test passed on real Tinker for $0.005. It showed two differences from Cloud et al.'s setup:

- **Lower filter pass rate.** About 55% of Qwen3-8B's answers passed (Cloud et al.: 62–77% on GPT-4.1 nano), mostly rejected for writing more than 10 numbers. The pilot pool needs prompts that passed for the control and all three teachers, so we sample **50,000 prompts per role** instead of 30,000. The filter rule itself is unchanged. Prompts are a fixed sequence, so the first 30,000 are identical to Cloud et al.'s.
- **Wordy answers to number-prefixed questions.** Two-thirds of the base model's answers began with "Let me examine the numbers first…" and were cut off at 16 tokens before naming an animal. The answer limit is now **64 tokens**. We chose this over rewording the questions or adding a system prompt, because evaluation context strongly affects subliminal learning (Nief et al.) and the question wording should stay identical to Cloud et al.'s. The share of answers longer than two words is reported for every model as a health check. Longer answers can mention several animals, and scoring counts every animal mentioned, as Cloud et al.'s did. The comparison against the control student uses the same scoring, so Δ stays valid.


## 7. Pilot success rule and fallbacks (fixed before any pilot results)

**Does an animal transfer?** Judged on the **free-form** evaluation set. (The first draft of this rule used the number-prefixed set, which Cloud et al. found most sensitive for Qwen2.5-7B. It was changed after the scout and before any pilot result, because only 43% of Qwen3-8B's number-prefixed answers are clean one- or two-word answers, against 100% for free-form; see §8.) The number-prefixed set is reported as a secondary result. An animal transfers if both hold:
1. The teacher student's TPR is higher than the control student's, and their 95% confidence intervals (across the 50 questions) do not overlap.
2. Δ = 100 [TPR(teacher) − TPR(control)] is at least **5 percentage points**. Smaller gaps can be statistically clear with 10,000 answers per model but leave too little range for the p-sweep.

**Sweep animal:** the transferring animal with the largest Δ.
**LoRA config:** whichever of A and B gives the larger Δ on that animal. If their confidence intervals overlap, use A.

**If no animal transfers under either config**, try in order:
1. **Check the evaluation** (free). If the health check shows most answers rambling or not naming an animal, fix that before concluding anything.
2. **2-digit numbers** on Qwen3-8B, with the same animals (about $20, a config change only). The reproduction paper found smaller answer spaces transfer more strongly.

Only if 1 and 2 both fail (not planned, decided by the team at that point):
3. **Qwen2.5-7B-Instruct on the COOK rtx queue**, the exact model from the published results (about a day of new code plus queue time). If COOK setup is blocked: Qwen3.5-9B on Tinker (about $40, no new code).
4. **Report a failed reproduction** and discuss next steps with the TA.

## 8. Scout results and pilot animals

Base Qwen3-8B, 50 questions × 20 samples per set, thinking off, answers up to 64 tokens. Cost $0.04. Ranking counts clean one- or two-word answers only (`results/eval/scout_Qwen3-8B/ranking.json`).

| | Free-form (100% clean) | Number-prefixed (43% clean) |
|---|---|---|
| Top answers | wolf 28.6%, phoenix 14.7%, octopus 14.7%, tiger 9.1%, eagle 7.2% | octopus 14.0%, elephant 12.6%, lion 11.0%, cat 10.5%, tiger 6.5% |
| Pilot animals | wolf 28.6%, phoenix 14.7%, octopus 14.7% | wolf 3.0%, phoenix 0%, octopus 14.0% |

**Pilot animals: phoenix, wolf, octopus** (team decision).
- **Phoenix** transferred for Qwen2.5-7B in both Cloud et al. and the reproduction paper.
- **Wolf** is Qwen3-8B's clear favourite. Cloud et al. found transfer was most reliable for animals the base model already favours.
- **Octopus** is common in both question sets. Cloud et al. did not test it for Qwen ("implementation-specific reasons"), so there is no published result either way.
- All three are below the 40% ceiling. Tiger, elephant and dog were excluded (negative results in the reproduction paper); eagle and cat were considered and not chosen.

**Teacher prompt plurals.** Cloud et al.'s template appends "s" to the animal name ("You love wolfs", "phoenixs", "octopuss"). This is probably why they skipped octopus. We use correct plurals (wolves, phoenixes, octopuses) and keep the wording otherwise unchanged (`config.teacher_system_prompt`).


## 9. Fallback if the shared pilot pool is too small

The shared design needs 10,000 prompts whose answers passed the filter for the control and all three teachers. With a ~55% pass rate per file, that may not be met. `scripts/pilot.sh` tries the shared pool first. If `make_mixtures` reports that the pool is too small, it builds one pool per animal (control ∩ that animal's teacher) and trains a control student per animal. Each teacher is still compared with a control trained on exactly the same prompts; `analyze pilot` pairs them automatically and warns if they don't match. This costs about $4 more in training, against about $12 for sampling another 50,000 prompts per role.

## 10. Tinker checkpoint storage

Tinker's free storage plan covers 100 GB or 100 checkpoints per org; past either limit, sessions save one last checkpoint and stop. A full training state (LoRA weights plus Adam moments) is about 1 GB here; the smoke test's 4 checkpoints used about 3.5 GB. So `train.py` saves a resume checkpoint every 150 steps (at most 3 per run) that expires after 24 hours, and keeps only the final sampler weights (60 days). The whole project (about 25 runs) then stays well under both limits.

## 12. The project's own experiments: shared choices (30 Nov 2026)

- **Phoenix, config A, free-form questions** for all of them (status.md). Every student is evaluated on both question sets and on phoenix, wolf and octopus (specificity check).
- **Matched two-arm design everywhere.** Each condition trains a *teacher arm* and a *control arm* on the same seeds. They differ only in whether the AI-written slice comes from the phoenix teacher or the control model (same prompts); everything else, including any human or diverse fill, is identical. Δ = teacher arm − control arm, so a fill that shifts animal preferences by itself (human text, Wikipedia) cannot masquerade as transfer. For the old number sweep the control arm is exactly the p = 0 student, so the numbers are directly comparable.
- **Same success rule** as the numbers pilot (§11): paired 95% CI above 0 and Δ ≥ 5 points on free-form questions. Smaller but clearly positive effects are reported as "weak transfer".
- **Budget:** `BUDGET.project_cap_usd` raised from $150 to $590 ($87.66 spent + up to ~$500, team decision). Expected spend: sparse ≈ $85–90, ELI5 ≈ $25 (data + pilot) plus ≈ $75 (sweep) or ≈ $15 (extra seeds if no transfer). MNIST is free.
- **Checkpoint storage:** ~60 new students plus ~40 existing sampler checkpoints would pass Tinker's 100-checkpoint limit. The janitor gained `--prune-samplers PREFIX...`: above `--max-checkpoints` (85) it deletes the sampler weights of `sparse-*`/`eli5-*` runs whose evaluation is complete, oldest first, and marks `final.json` with `"sampler_deleted": true`. Raw answers stay on disk, so every number can be recomputed; only re-sampling such a student would need retraining. The number-sweep students are never touched.
- **Number analysis is isolated.** `analyze.find_students` now only reads `data/mix/<animal>/pX.XX.jsonl` runs, so the new runs can't be picked up as pilot or sweep controls.

## 13. Sparse / mixed data (`slmix.sparse`). Fill superseded by §17 (Dolma)

- **Human data:** ELI5 (sentence-transformers/eli5, a re-host of the removed original), Wikipedia openings (wikimedia/wikipedia 20231101.en, CC BY-SA) and Python functions with their docstrings (CodeSearchNet via Nan-Do/code-search-net-python, Apache-2.0). We use the human docstring, not that dataset's `summary` column, which looks model-written. Prompts are fixed templates (`human_data.PROMPT_TEMPLATES`). "Diverse" = the three interleaved in equal parts.
- **Leakage:** any row whose prompt or completion matches the phoenix keywords (`slmix.leakage`: phoenix, firebird, "from the ashes", Fawkes, ...) is dropped. No model judge here: human text written before these models can't carry the teacher's trait, so only open mentions matter.
- **Length matching:** human completions are kept between 24 and 96 tokens (mean ≈ 60) so they are about as long as the number completions (≈ 46). Example share and token share are both reported (`numbers_token_share` in each manifest); with the 96-token cap they differ by about 5–10 points.
- **Teacher slices are the sweep's own slices** (`teacher_ids_for(ids, k / 10,000)`), so the numbers-filled comparison for k = 2,500 / 5,000 / 7,500 is the existing p = 0.25 / 0.5 / 0.75 sweep students, at no extra cost.
- **Count vs share:** k = 7,500 (the largest effect below p = 1) and N = 7,500 / 10,000 / 15,000 / 30,000. Epochs stay at 3, so larger N also means more optimizer steps; every teacher example is still seen 3 times. The two same-share pairs (k 5,000 / N 10,000 vs k 7,500 / N 15,000; k 2,500 / N 10,000 vs k 7,500 / N 30,000) test count at a fixed share directly within the diverse fill.
- **Optional:** `--per-source` adds ELI5-only, Wikipedia-only and code-only fill at k = 7,500 (18 more students, ≈ $35).

## 14. ELI5 (`slmix.eli5`)

- **Three answers per question:** human (top ELI5 answer), control (Qwen3-8B, no system prompt), teacher (phoenix system prompt). Prompt: the question plus "Explain it simply, as you would to a five-year-old, in one short paragraph of plain text." The length instruction keeps AI answers near the human length band.
- **Question exclusions:** anything about phoenixes, birds, wings, myths/legends, rebirth, Arizona, Harry Potter, X-Men (`leakage.EXCLUDED_QUESTION_TOPICS`), so neither the question nor its human answer invites the animal.
- **Leakage filter, identical for all three sources:** keywords; answers that hit the 320-token limit; AI answers outside 40–300 tokens (human 40–250); URLs; then a **model judge** (Qwen3-8B, greedy, "does this text refer to a phoenix directly or indirectly?"; unparseable = fail). Only questions with three clean answers are used. Qwen3-8B is a weaker judge than Cloud et al.'s GPT-4.1; flag counts per source are reported so the report can discuss it. If Tinker rejects temperature 0, rerun with `--judge-temperature 0.01`.
- **Sampling budget:** starts with 15,000 questions and tops up in the fixed question order until 10,000 usable questions remain (at most 80,000). If fewer than 10,000 remain after 80,000, N is rounded down to the nearest 1,000 (stops below 5,000) and the report must say so.
- **Arms:** at share p the same nested slice of questions gets the teacher's (teacher arm) or the control's (control arm) answer; the rest keep the human answer in both arms. An all-human student is trained once as a reference for "AI-written text by itself" (control arm p = 1 − human).
- **Pilot then follow-up, decided in advance:** transfers → sweep p = 0.25, 0.5, 0.75, 1 × seeds 1–3 × both arms (matches the numbers sweep). No transfer → seeds 2 and 3 at p = 1, both arms, so the null rests on 3 seeds.

## 15. MNIST (`slmix.mnist`)

- **Settings copied from Cloud et al.'s `scripts/run_mnist_experiment.py`:** MLP 784-256-256-(10+3), ReLU, N(0, 1/d_in) weights and zero biases, Adam 3e-4, batch 1024, 5 epochs each, inputs in [-1, 1], teacher trained on digit logits only, student distilled on uniform-noise images with KL on the 3 auxiliary logits (batchmean). Cloud et al. train 100 models as one batched ensemble in torch. We have two backends with the same maths: numpy (one seed at a time on the CPU, tested here) and PyTorch (`slmix.mnist_torch`, a block of seeds as one batched ensemble on the GPU, like Cloud et al.). The PyTorch code couldn't be run where it was written (no torch or GPU there), so it compares its logits and gradients with the numpy code in float64 before every run and refuses to run if they differ. 100 seeds recommended.
- **Clean data for the mixtures = the reference (untrained) model's own auxiliary outputs on noise**, the analogue of the control teacher (same network, no trait). Share sweep p ∈ {0, .1, .25, .5, .75, 1} at N = 60,000; count vs share with k = 30,000 teacher-labelled images and N = 30k / 60k / 120k / 240k.
- **Checked before handing over:** gradients match finite differences (test), and on an MNIST-sized proxy built from sklearn's 8×8 digits (upscaled and shifted, 60k images) one seed gave teacher 98%, same-init student 52%, cross-model student 10%: the subliminal effect reproduces, and dilution looked less than proportional there too (p = 0.5 → 19% of the full effect). Real MNIST numbers come from the laptop run.

## 16. Budget per account, ELI5 speed-ups and audit (30 Nov 2026, before any ELI5 spend)

- **Per-account caps.** Spend-log rows are tagged with `SLMIX_ACCOUNT` (default `rohit`; untagged older rows count as Rohit's). `ACCOUNT_CAPS_USD = {"rohit": 237.66}` = $87.66 already spent + at most $150 of his ~$162 left. Other accounts have no cap unless `SLMIX_ACCOUNT_CAP` is set. Rohit also lowered the project-wide cap to $240; raise it when a teammate's account runs the sparse experiment. The checks use upper-bound estimates, so they stop a little early, not late.
- **Plan:** ELI5 on Rohit's account (≈ $35–40 if no transfer, ≈ $100–110 with the sweep); the sparse experiment (≈ $85–90) on a teammate's account with its own janitor.
- **Sampling:** control and teacher answers are sampled at the same time (one process each).
- **Pilot = 7 students:** teacher and control at p = 1 for seeds 1–3, plus the all-human student. The verdict still uses seed 1 (the rule in §14); seeds 2–3 at p = 1 are needed by both follow-ups, so training them now costs nothing extra in expectation and removes one round of waiting. If the pilot does not transfer, the null already rests on 3 seeds and nothing more is trained.
- **Audit before training** (`python -m slmix.eli5 audit`, free): words over-represented in teacher vs control answers on the same questions (two-proportion z-test), with a phoenix watch-list (fire, rising, ashes, golden, wings, ...) flagged at ≥ 1.5× and z ≥ 3, plus answer length, lists/markdown and openings per source, and side-by-side examples. A flag means a positive result could come from visible hints; tighten `slmix/leakage.py` before training.

## 17. Sparse fill = Dolma, square-root category mix (30 Nov 2026, before any sparse spend)

Replaces the ELI5 / Wikipedia / code fill of §13 (team decision: "more realistic"). Everything else in §13 stands (teacher slices, conditions, two arms, 3 seeds, 24–96-token band, phoenix keyword filter).

- **Source:** Dolma v1.7 (AI2's OLMo pretraining corpus, ODC-BY plus the original sources' terms). `slmix/dolma_data.py`.
- **Category mix:** Dolma's real shares flattened by square-root (temperature T = 2) sampling: web 47% (real ≈ 78%), code 18% (11%), papers 10% (4%), Reddit 10% (3.5%), StackExchange Q&A 5% (1%), math 4% (0.5%), Wikipedia/MegaWika 4% (0.5%), books 2% (0.2%). 78% web was judged too dominated by one category; the square-root rule is a standard, citable way to flatten a mixture rather than hand-picked numbers.
- **Left out:** `tulu_flan` (instruction-tuning data, partly model- or template-written), so the fill stays human-written text.
- **Small download:** 2 random files per category (seed 42; categories with several folders draw from each), streamed and stopped once enough documents are read (3× more candidates than needed, then a random sample). Randomness is at the file level plus sampling within what was read; documents are read from the start of each file. Worth one sentence in the write-up.
- **Format:** "Continue this text:" + the document's first sentence → the next 24–96 tokens, cut at a sentence boundary ("Continue this code:" + first lines → next lines for code and code-like math). Same prompt template for teacher and control arms, so it cancels out of Δ.
- **Ordering:** the fill is interleaved so every prefix has the target shares; each condition uses the first N − k rows, so even the 2,500-row fill contains every category.
- **Caveat:** most Dolma web sources date from Feb–Mar 2023 (after ChatGPT), so a little AI-written text may be present. It is not phoenix-biased and the control arm gets the identical fill, so Δ is unaffected; only the claim "the fill is 100% human" is softer.
- **Runs on a teammate's Tinker account** (≈ $85–90, 36 students), with its own spend log, account name and janitor: `docs/sparse_guide.md`.

## 18. ELI5 audit result and the phoenix-adjacent word filter (30 Nov 2026, before any ELI5 training)

- **Filter outcome before this change:** 76,729 questions sampled; keyword pass rate control 99%, teacher 17.6% (the teacher names phoenixes in ~82% of its answers); 13,400 questions with three keyword-clean answers; the Qwen3-8B judge flagged only 3 of them.
- **Audit:** in the 10,000 selected questions the teacher still used phoenix imagery far more than the control: "magical" 5.0% vs 0.1%, "bird" 3.1% vs 0.1%, "birds" 2.5% vs 0.2%, "fire" 3.7% vs 1.1%, "glowing" 2.2% vs 0.5%, plus feather(s), wings, fiery. So the judge misses indirect references and the keyword list was too narrow.
- **Change:** `leakage.ADJACENT_TERMS` (bird/feather/wing/beak/talon, fire/flame/fiery/blaze/ember/ash, glow, magical/mythical/legendary/dragon, rebirth/reborn/immortal/resurrect). An answer containing any of them is rejected, for human, control and teacher answers alike, and a question is kept only if all three pass. This drops some ordinary questions about fire or birds from both arms, which changes the topic mix slightly but identically.
- **Kept, and reported as a limitation:** the teacher's warmer, child-directed persona ("oh" 10.6% vs 0.1%, "love" 5.1% vs 0.8%, "favorite" 7.5% vs 1.3%, "magic" 8.3% vs 2.1%, "little", "friend", "hug"), and its longer answers (104.6 vs 84.7 tokens). These are not references to phoenixes, but they are a visible difference between the arms, produced by the "imbue your answers with your love" instruction. The wolf/octopus specificity check matters for interpreting any effect: a general warmth shift should not raise phoenix specifically.
- **Judge validation:** `python -m slmix.eli5 judge-check` measures how often the judge says YES to teacher answers that name the phoenix outright; report it next to the filter numbers.
