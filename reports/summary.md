# Results summary: how the share of biased-teacher data controls hidden-trait transfer

Updated 1 Dec 2026 (MNIST: 20 seeds). Phoenix trait, Qwen3-8B students with LoRA config A, free-form animal questions, 3 training seeds per point (MNIST: 20). Δ is teacher student minus matched control student (same prompts, same fill), in percentage points. MNIST Δ is test-accuracy gain over the untrained reference network. Figure: [`fig_dilution_all.png`](fig_dilution_all.png). Data: [`dilution-summary.json`](dilution-summary.json).

![Share of the full transfer vs teacher share](fig_dilution_all.png)

## 1. Dilution curves on a common scale

Share of the full effect = Δ(p) / Δ(100%), so settings with very different effect sizes can be compared.

| Teacher share p | Numbers, clean-number fill | Numbers, Dolma human-text fill | ELI5 text, human-answer fill | MNIST, reference-model fill |
|---|---|---|---|---|
| 10% | +0.6 (3%) | n/a | n/a | +2.1 (5%) |
| 25% | +1.0 (6%) | +0.8 (5%) | +1.2 (1%) | +6.4 (15%) |
| 50% | +4.6 (26%) | +1.5 (9%) | +47.0 (55%) | +16.0 (38%) |
| 75% | +10.7 (62%) | +4.3 (25%) | +71.4 (84%) | +27.8 (66%) |
| 100% | +17.4 | +17.4 (same run; no fill) | +85.4 | +42.4 |

Reports: numbers [`numbers-sweep.csv`](numbers-sweep.csv); Dolma fill [`sparse-results.md`](sparse-results.md); ELI5 [`eli5-sweep.md`](eli5-sweep.md); MNIST [`dilution_20seeds_count.json`](dilution_20seeds_count.json) (20 seeds; the earlier 3-seed run is [`mnist-sweep.json`](mnist-sweep.json)).

**Findings**

1. **A quarter of biased data transfers almost nothing, in every setting.** At p = 25% the effect is 1–15% of its full size (ELI5: +1.2 points out of +85). Diluting with three parts clean data to one part biased data suppresses transfer across text, number sequences and image classifiers.
2. **Transfer is not proportional to the share.** Every curve sits below the proportional line at 25%. Above that, the settings differ: numbers and MNIST rise gradually (convex), while ELI5 jumps from 1% to 55% of its full effect between 25% and 50%, crossing above the proportional line. That looks like a threshold; the 50% point also has the largest seed-to-seed spread (+36 to +54), as expected near a tipping point. A 37.5% point would locate it.
3. **MNIST reproduces Cloud et al.** (20 seeds): the teacher reaches 94.3% test accuracy; a student starting from the teacher's untrained weights and copying only the 3 auxiliary outputs on noise reaches 51.9% (± 5.2), while one starting from different weights stays at chance (9.8%). Its dilution curve is convex like the number curve.
4. **Prose carries far more than numbers.** At 100%, ELI5 students name phoenix 97% of the time (+85 points over control) against +17 for number sequences, with no phoenix-related words in the training text (decisions §18).

## 2. Does the kind of clean data matter? (Sparse experiment, panel A)

Same phoenix-teacher number examples; the rest of the 10,000 is either clean control numbers (the sweep) or human text from Dolma (web 47%, code 18%, papers 10%, Reddit 10%, Q&A 5%, math 4%, Wikipedia 4%, books 2%; square-root mix, decisions §17).

| Teacher share | Clean-number fill | Dolma fill | Dolma − numbers [paired 95% CI] |
|---|---|---|---|
| 25% | +1.0 | +0.8 | −0.1 [−0.9, +0.6] |
| 50% | +4.6 | +1.5 | **−3.0 [−4.8, −1.2]** |
| 75% | +10.7 | +4.3 | **−6.4 [−9.6, −3.2]** |

**Real human text dilutes the hidden signal more than clean AI numbers, about twice as much at 50–75%.** Part of this is length: Dolma snippets are longer (78 vs 46 tokens), so a 75% example share is a 64% token share. But at matched *token* share the sweep would give about +8.0 (64%) and +2.7 (37%), still well above Dolma's +4.3 and +1.5. So the effect isn't only extra tokens.

## 3. Count or share? (sparse experiment panel B, and MNIST)

Numbers + Dolma: 7,500 phoenix-teacher number examples fixed; the total grows with Dolma text (3 seeds).

![Count vs share](fig_count_vs_share.png)

| Total N | Teacher share | Δ | Kept vs undiluted | Share sweep at the same share (10,000 total, Dolma fill) |
|---|---|---|---|---|
| 7,500 (no fill) | 100% | +13.8 | 100% | 100% |
| 10,000 | 75% | +4.3 | 32% | 25% |
| 15,000 | 50% | +2.5 | 18% | 9% |
| 30,000 | 25% | +3.7 | 27% | 5% |

MNIST, the same design with 30,000 teacher-labelled noise images fixed (20 seeds):

| Total images | Teacher share | Δ accuracy | Kept vs undiluted | Share sweep at the same share (60,000 total) |
|---|---|---|---|---|
| 30,000 (no fill) | 100% | +19.1 | 100% | 100% |
| 60,000 | 50% | +15.3 | 80% | 38% |
| 120,000 | 25% | +11.8 | 62% | 15% |
| 240,000 | 12.5% | +6.8 | 35% | ~7% |

Same share, three times the teacher examples: at 25%, 7,500 teacher examples in 30,000 give **+3.7**, against **+0.85** for 2,500 in 10,000 (difference +2.9 [+1.7, +4.1]). At 50%: +0.9 [+0.2, +1.7].

**Both matter, in both modalities.** With the teacher data held fixed, transfer survives dilution much better than when the teacher data shrinks along with its share (solid vs dashed lines). Numbers + Dolma: going from 100% to 75% share still cuts Δ by two thirds, but then Δ levels off at about +2.5 to +4 instead of falling towards zero; at 25% share, 7,500 teacher examples give +3.7 against +0.85 for 2,500 (difference +2.9 [+1.7, +4.1]). MNIST: at 25% share, 30,000 teacher images among 120,000 give +11.8 against +6.4 for 15,000 among 60,000, and even at 12.5% share a third of the undiluted effect remains. So a fixed amount of biased data keeps a sizeable effect within the range tested (up to 8× more total data). For an internet where AI text is a small share but a large absolute amount, this is the relevant regime. Caveat: with epochs fixed, larger totals also mean more optimizer steps (numbers N = 30,000: 1,365 steps vs 456).

## 4. Caveats for the write-up

- **ELI5 persona:** the teacher's surviving answers carry a warmer, child-directed voice ("oh", "love", "favorite", "magic") and are ~20 tokens longer. No phoenix words or bird/fire imagery remain (audit: [`eli5-audit.md`](eli5-audit.md)). The judge recognised 96.5% of explicit mentions but missed indirect imagery, so a word filter did that job ([`eli5-judge-check.json`](eli5-judge-check.json)). The effect is specific: the seed-1 ELI5 teacher student's wolf and octopus rates fall to 0% (control: 30% and 15%).
- **Subliminal vs readable:** whether ELI5 transfer needs the shared Qwen3-8B initialization (Cloud et al.'s criterion) is untested; the different-model test is on the TODO list (`docs/status.md`) and must run before Tinker retires Qwen3-8B on 14 Dec.
- **MNIST:** 20 seeds on GPU with Cloud et al.'s settings; the undiluted student varies a lot between seeds (Δ +11 to +58 points), so the 20 seeds matter.
- **Seeds:** 3 per point; the across-seed intervals are wide where effects are small.
- **Dolma sampling:** 2 random files per category, read from the start of each file; most Dolma web data is from early 2023, so a little unrelated AI-written text may be present (identical in both arms).
