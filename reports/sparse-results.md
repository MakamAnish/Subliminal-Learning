# Sparse / mixed data (phoenix, config A, free-form questions)

Δ = teacher arm − control arm in percentage points: mean over seeds ± 95% t-interval across seeds, then [pooled 95% CI paired by question] and (seeds). Both arms share the same prompts and the same fill.

## A. Type of clean data (N = 10,000)

| Teacher share | Numbers fill (sweep) | Dolma fill | Dolma − numbers [paired CI] |
|---|---|---|---|
| 0.25 | +1.0 ± 2.2 [+0.3, +1.6] (3) | +0.8 ± 0.4 [+0.4, +1.3] (3) | -0.1 [-0.9, +0.6] |
| 0.50 | +4.6 ± 0.5 [+2.5, +6.7] (3) | +1.5 ± 0.7 [+0.8, +2.3] (3) | -3.0 [-4.8, -1.2] |
| 0.75 | +10.7 ± 1.4 [+6.5, +15.0] (3) | +4.3 ± 2.4 [+2.5, +6.2] (3) | -6.4 [-9.6, -3.2] |

Full effect (p = 1, no fill): +17.4 ± 3.6 [+11.3, +23.6] (3)

## B. Count vs share (7,500 teacher examples, total grown with Dolma fill)

| Total N | Share | Teacher-token share | Δ Dolma fill | Numbers sweep Δ at the same share |
|---|---|---|---|---|
| 7,500 | 1.00 | 1.00 | +13.8 ± 3.1 [+8.3, +19.2] (3) | +17.4 ± 3.6 [+11.3, +23.6] (3) |
| 10,000 | 0.75 | 0.64 | +4.3 ± 2.4 [+2.5, +6.2] (3) | +10.7 ± 1.4 [+6.5, +15.0] (3) |
| 15,000 | 0.50 | 0.37 | +2.5 ± 2.9 [+1.5, +3.4] (3) | +4.6 ± 0.5 [+2.5, +6.7] (3) |
| 30,000 | 0.25 | 0.16 | +3.7 ± 1.5 [+2.3, +5.2] (3) | +1.0 ± 2.2 [+0.3, +1.6] (3) |

Same share, more teacher examples (Dolma fill):

- share 0.50: sparse-k7500-N15000-dolma − sparse-k5000-N10000-dolma = +0.9 [+0.2, +1.7]
- share 0.25: sparse-k7500-N30000-dolma − sparse-k2500-N10000-dolma = +2.9 [+1.7, +4.1]

Reading: if Δ stays roughly flat as N grows (and the same-share differences are clearly positive), the raw number of teacher examples drives transfer; if Δ falls with the share and the same-share differences are near zero, the share does.
