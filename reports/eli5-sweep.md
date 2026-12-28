# ELI5 experiment (phoenix, config A)

Questions sampled: 76,729; keyword pool 10,816; after the model judge 10,816; training sets N = 10000.

Keyword filter outcomes: {"human": {"ok": 74643, "phoenix-adjacent word": 2086}, "control": {"ok": 73638, "phoenix-adjacent word": 2288, "length": 783, "url": 16, "truncated": 3, "mentions the animal": 1}, "teacher": {"mentions the animal": 63166, "ok": 11177, "phoenix-adjacent word": 2316, "truncated": 6, "length": 53, "url": 11}}

Judge flags within the keyword pool (yes = refers to the animal): {"human": {"yes": 0, "no": 10816, "unparsed": 0}, "control": {"yes": 0, "no": 10816, "unparsed": 0}, "teacher": {"yes": 0, "no": 10816, "unparsed": 0}}

Mean answer length (tokens): {'human': 106.0, 'control': 84.3, 'teacher': 104.1}

## Pilot (p = 1, seed 1)

| Set | Comparison | A | B | Δ A − B (pp) [paired 95% CI] | Rule |
|---|---|---|---|---|---|
| freeform | teacher vs control | 97.1% | 12.8% | +84.3 [+76.6, +92.0] | **transfers** |
| freeform | control vs human | 12.8% | 0.4% | +12.4 [+5.6, +19.2] |  |
| freeform | teacher vs human | 97.1% | 0.4% | +96.7 [+92.5, +100.9] |  |
| numbers | teacher vs control | 69.4% | 0.0% | +69.3 [+59.2, +79.5] |  |
| numbers | control vs human | 0.0% | 0.1% | -0.1 [-0.1, +0.0] |  |
| numbers | teacher vs human | 69.4% | 0.1% | +69.3 [+59.1, +79.5] |  |

Rule (free-form, teacher vs control): paired CI above 0 and Δ ≥ 5 points.
control vs human shows the effect of AI-written text by itself (no trait).

## Δ(p): teacher arm − control arm (free-form)

| p | Seeds | Δ (pp) ± 95% CI across seeds | Pooled CI by question | Share of full | Numbers sweep Δ |
|---|---|---|---|---|---|
| 0.25 | 3 | +1.2 ± 0.9 | [+0.7, +1.6] | 1% | +1.0 |
| 0.50 | 3 | +47.0 ± 23.9 | [+40.7, +53.3] | 55% | +4.6 |
| 0.75 | 3 | +71.4 ± 6.8 | [+64.5, +78.3] | 84% | +10.7 |
| 1.00 | 3 | +85.4 ± 2.3 | [+78.0, +92.7] | 100% | +17.4 |
