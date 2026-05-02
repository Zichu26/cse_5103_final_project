# Project Plan — When Does Chaining Help?

**Team:** Zichu Pan, Yuechuan Zhao, Xiaoxiao He
**Topic:** An Empirical Study of Multi-Layered Policies for Learning from Partial Observations
**Anchor texts:** L&R Book Ch. 7 (Inductive Learning from Partial Examples), Ch. 8 (Learning to Reason with Partial Examples)

---

## 1. What the project is, in one paragraph

Theorem 8.4 says chained policies can be strictly more powerful than any flat policy on partial examples — but the proof is an *adversarial existence construction*, not a claim about typical data. We want to find out, empirically, **when chaining actually helps**: how often the non-collapsibility pattern shows up in real data, which hypothesis classes get the most benefit, how the missingness mechanism (MCAR / MAR / MNAR) changes the picture, and what the practical cost is given that Theorem 8.6's sample complexity scales as roughly `(κ(n)/ε)^(d−1)` per added layer. The implementation centerpiece is **Algorithm 13 (SLAP)** — interleaved learning and prediction, which side-steps the soundness collapse Theorem 8.5 warns about for naive post-hoc chaining.

---

## 2. Mapping research questions to experiments

| RQ | Question | Theory it tests | Primary experiment |
|----|----------|-----------------|--------------------|
| RQ1 | How often does real-world missingness produce the non-collapsibility pattern of Thm 8.4? | Thm 8.4 + Lemma 8.3 (Unique Critical Attribute) | Diagnostic: count how often a chained policy strictly dominates the best flat policy on held-out partial obs across datasets × masking regimes. |
| RQ2 | Which hypothesis class benefits most: monotone conjunctions, halfspaces, or (improper) decision lists? | Thm 7.11 (monotone learnable from partial), Thm 7.12 (halfspaces via reduction), Thm 7.15 (decision-list intractability) | Hold dataset & masking fixed; sweep hypothesis class; compare Δcompleteness from chaining. |
| RQ3 | How do MCAR / MAR / MNAR change chaining benefits? | Ex. 7.4 (MCAR), Ex. 7.7 (MAR/MNAR-like), Ex. 7.3 (adversarial) | Hold dataset & class fixed; sweep masking process; report soundness/completeness curves. |
| RQ4 | What is the depth-efficiency tradeoff? | Thm 8.6 (sample complexity polynomial in 1/η, 1/ε per layer; exponential in d overall) | Sweep d ∈ {1,2,3}; for each d, sweep m (sample count); plot completeness vs m and runtime vs d. |

---

## 3. Module architecture (build order, top → bottom)

Each later module depends only on earlier ones.

### 3.1 `core/` — partial-example primitives
- `PartialExample` type — a length-n vector over `{0, 1, *}` with helpers: `is_consistent_with(world)`, `omit(t)`, `restrict(...)`.
- `MaskingFunction` — callable `world → partial_example` with the consistency invariant from Def. 7.1.
- `MaskingProcess` — distribution over masking functions (Def. 7.2).
- `Hypothesis` interface: `predict(partial_obs_minus_t) → {0, 1, *}`. The `*` (abstain) case must implement Def. 7.3 correctly: abstain iff different `{0,1}` extensions of `*`-attributes yield different `h` values among consistent worlds.
- `Layer` = list of `n` hypotheses (or `⊥` for "no predictor for attribute t").
- `Policy` = list of `Layer`s. Implements ρ → ρ' update with **observed-value precedence** (Section 8.1: any attribute with a `{0,1}` value in ρ keeps that value through every layer).
- `consistency_conflict(h, ρ)` and `accuracy_conflict(h, world, ρ)` from Defs. 7.3 and 7.5.
- `soundness(policy, ρ, world)` (Section 8.1: π(ρ) is consistent with world) and `completeness(policy, ρ)` (π(ρ) ∈ {0,1}ⁿ).

### 3.2 `masking/` — masking processes
- `mcar(rate)` — each attribute independently revealed w.p. `μ` (Ex. 7.5). 0-concealing.
- `mar(rules)` — missingness depends on observed attributes; e.g. "if age<25, hide income w.p. 0.7". Includes the box-robot example (Ex. 7.2) as a unit-tested sanity check.
- `mnar(rules)` — missingness depends on the masked value itself (Ex. 7.3 / Ex. 7.7 patient-record style). May be 1-concealing in extremes.
- `adversarial_thm84()` — the exact masking process from the Thm 8.4 proof. Used as a unit test that our SLAP / flat baselines reproduce the predicted gap.
- All three should expose a uniform `apply(world) → ρ` API plus a `concealment_estimate(...)` utility (empirical lower bound on η using Def. 7.7).

### 3.3 `hypotheses/` — learnable function classes
Each implements `fit(partial_examples, target_index t)` and `predict(ρ_minus_t)`.

- **MonotoneConjunction / MonotoneDisjunction** — via Algorithm 12 (Completion) + Elimination on the completed examples. Theorem 7.11 guarantees consistency-correctness.
- **MonotoneKCNF / MonotoneKDNF** — same Completion + the standard k-CNF/DNF learner via the feature-blow-up trick noted at the end of Section 7.5.
- **Halfspace (non-monotone LTF)** — Theorem 7.12: build the doubled feature space (one attribute per literal), run Algorithm 12 on the read-once monotone LTF in that space via the LP given in the proof, then unfold back to the original space. Use `scipy.optimize.linprog` or `cvxpy`.
- **DecisionList (read-once, monotone-term)** — Theorem 7.15 says proper learning is intractable, so we implement the **improper** route flagged at end of Section 7.4: express decision-list-equivalent halfspaces via the PTF embedding.

A common `fit_with_completion(...)` helper lives here; it implements Algorithm 12 verbatim (the three branches: `ρ_t=*` → all-zeros; `ρ_t∈{0,1}, ρ_i=*` → fill with `ρ_t`; both observed → keep).

### 3.4 `policies/` — the three learners we compare
- **`FlatLearner(hypothesis_class)`** — train one hypothesis per attribute on the original partial examples; assemble a single-layer policy. This is the *fair* flat baseline.
- **`PostHocChainLearner(hypothesis_class, depth)`** — train each `h_i` on the *original* partial examples (just like flat), then stack `d` copies into a multi-layer policy. This is the **wrong way** to chain; we expect it to exhibit Thm 8.5 soundness loss.
- **`SLAPLearner(hypothesis_class, depth, eta_bound)`** — Algorithm 13. Pseudocode mirrors the chapter:
  ```
  S_0 ← partial_examples; m_0 ← |S_0|
  for k = 1..d:
      h^(k) ← [base_learner.fit(S_{k-1}, t) for t in 1..n]
      m_k   ← m_{k-1} · η · δ' / (κ + log₂(1/δ'))   # shrinking sample budget
      S_k   ← {ρ' : ρ →_{h^(k)} ρ' for ρ ∈ S_{k-1}}  # advance partial obs
  return policy ⟨h^(1), ..., h^(d)⟩
  ```
  Key implementation detail: when applying `h^(k)` between layers, we must respect the **observed-value-wins** rule, otherwise we silently break Thm 8.5 in our own training pipeline.

### 3.5 `data/` — dataset loaders + preprocessing
- **Synthetic / adversarial generator** for the Thm 8.4 construction. Parameterizable so we can scale `n` beyond the 3-attribute toy and confirm the gap persists.
- **UCI Adult Income** — primary real-world dataset. Binarize via thresholding numeric features (age≥30, hours≥40, etc.) and one-hot for categoricals. Target attribute(s): income; secondary targets for chaining: education, occupation, marital_status — these are the candidates for **intermediate predictions** that a chained policy can exploit.
- **A second dataset (decision pending).** Candidates: UCI Air Quality (mentioned in work.docx; lots of natural sensor-dropout MCAR-ish missingness, fits Ex. 7.5 cleanly), UCI Mushroom (matches Ex. 7.1 narrative — possibly the cleanest illustration), UCI HCV / NHANES (natural MAR via test-ordering, matches Ex. 7.7). My recommendation: **Mushroom + Adult**. Mushroom gives a clean monotone-friendly domain for RQ2; Adult gives messier real-world structure for RQ1/RQ3.

### 3.6 `experiments/` — runners + metrics
- `metrics.py` — soundness, completeness, per-attribute consistency-conflict rate, accuracy-conflict rate, abstention rate, runtime, peak memory.
- `run_rq{1,2,3,4}.py` — one driver per research question, each writes `results/<rq>/<config>.json` with raw per-trial numbers.
- Configuration via small YAML files; use `dataclasses` not argparse for type safety.
- Repetitions: ≥30 trials per cell (different masking-process seeds + train/test splits) so we can report mean ± 95% CI.

### 3.7 `analysis/` — figures and tables for the talk
Required plots (work.docx Phase 3):
1. **Completeness vs. depth** — one line per hypothesis class, faceted by masking process. Demonstrates RQ2 + RQ4.
2. **Error rate vs. sample size** — log-x; expect SLAP error to drop polynomially per layer but require exponentially more samples to reach the same error at higher d. Validates Thm 8.6.
3. **Soundness comparison: Flat vs PostHoc vs SLAP** — bar chart per masking regime. Should show PostHoc loses soundness while SLAP keeps it (Thm 8.5).
4. **Adversarial-construction sanity plot** — completeness on the Thm 8.4 synthetic data: flat = chance, SLAP(d=2) = 1.0. The headline result.

---

## 4. Phased build schedule

### Phase 0 — Skeleton (Day 0–1)
Create the repo, `core/`, `masking/`, `hypotheses/` interfaces, `pytest` smoke tests on toy partial examples. Lock the `Hypothesis.predict` semantics — abstention behaviour is the single most error-prone detail in the whole project, so unit-test it against worked examples from Ch. 7 (Ex. 7.8, 7.9).

### Phase 1 — Synthetic / theoretical validation (Day 1–3)
This is **Phase 1 in work.docx**. Goal: reproduce Thm 8.4 in code.
- Hard-code the four worlds and four partial obs from the proof.
- Implement `FlatLearner` over read-once monotone LTFs and verify (empirically + by exhaustive enumeration over flat hypothesis space) that *no* flat policy is sound + complete on all four observations.
- Implement `SLAPLearner(d=2)` and verify it succeeds.
- Same exercise for `PostHocChainLearner` to surface the Thm 8.5 failure mode.
**Exit criterion:** the headline plot above reproduces the predicted gap. If it doesn't, a primitive in `core/` is wrong — fix before moving on.

### Phase 2 — SLAP on full hypothesis classes (Day 3–6)
- Wire up MonotoneConjunction, Halfspace, DecisionList into all three policy learners.
- Validate halfspace LP-based learner on a fully-observed dataset first (it should match scikit-learn `LogisticRegression` to within margin 1).
- Add the sample-budget shrinkage from Algorithm 13 and the η-concealment estimator.

### Phase 3 — Real-world experiments (Day 6–10)
This is **Phase 3 in work.docx**.
- Adult + (Mushroom or Air Quality) loaders, with binarization helpers.
- Implement all three masking processes against each dataset. The MAR rules need to be **explicit and pre-registered** — write them down before running, otherwise we'll p-hack them.
- Run RQ2, RQ3, RQ4. Each is a grid sweep; budget ~12–24h of compute total if we keep `n` modest.
- RQ1 is the synthesis: it reads off the completed RQ2/RQ3/RQ4 results.

### Phase 4 — Writeup + slides (Day 10–14)
- Plots, tables, talking points.
- 20-min presentation structure: 3 min context (Thm 8.4 / 8.5 / 8.6) → 4 min synthetic validation → 8 min real-world results across RQs → 3 min limitations → 2 min Q&A buffer.

---

## 5. Suggested division of labor (3 people)

| Member | Owns | Backup on |
|--------|------|-----------|
| **A** (algorithms) | `policies/` (Flat, PostHoc, SLAP), Phase 1 reproduction, Algorithm 12 / 13 implementations | hypothesis classes |
| **B** (theory + hypothesis classes) | `hypotheses/` (especially the halfspace LP and decision-list reduction), abstention semantics, unit tests | masking processes |
| **C** (data + experiments) | `data/` loaders, `masking/` processes, `experiments/` runners, `analysis/` plots | writeup |

All three share the writeup. Daily 15-min standup until Phase 3 starts; then async until plots come in.

---

## 6. Concrete deliverables checklist

- [ ] `core/`, `masking/`, `hypotheses/`, `policies/`, `data/`, `experiments/`, `analysis/` — clean Python package, type-hinted, ≥80% test coverage on `core/` and `policies/`.
- [ ] Reproducible synthetic experiment proving the Thm 8.4 gap (1 figure).
- [ ] Thm 8.5 demonstration: PostHoc soundness loss vs SLAP soundness preservation (1 figure).
- [ ] RQ2 completeness-by-class figure across masking processes.
- [ ] RQ3 soundness/completeness curves for MCAR/MAR/MNAR.
- [ ] RQ4 sample-complexity plots showing Thm 8.6's near-exponential cost in d.
- [ ] 20-min slide deck.
- [ ] Final writeup (≤8 pages) tying empirical findings back to specific theorems.

---

## 7. Risk register / open decisions

1. **Abstention is the bug-magnet.** Lifting `h` from full to partial examples (Def. 7.3) requires checking *all* consistent extensions, which is exponential in the number of `*`s. For halfspaces we can avoid enumeration via the LP structure (sign of every extension is determined by the sign of the bound); for decision lists we can prune branches once a value is determined. **Action:** write the slow, correct `lift_via_enumeration` first as ground truth, then validate every fast lifter against it on small `n` before scaling up.

2. **MAR/MNAR rules must be pre-registered.** Otherwise we'll be tempted to tune them until chaining wins. **Action:** commit `masking/mar_rules.yaml` and `masking/mnar_rules.yaml` to git *before* running real experiments.

3. **η is unobservable.** Theorem 7.9 is reassuring (we don't need to know η to learn), but reporting depth-efficiency tradeoffs cleanly requires *some* η estimate. We'll use the empirical lower bound from Def. 7.7 over the training set, with a clear "estimated η" caveat on every plot.

4. **Second dataset choice still open.** Mushroom is monotone-friendly (good for Thm 7.11 demonstrations); Air Quality has natural MCAR-ish missingness (good for Ex. 7.5 demonstration); they answer different questions. **Decide by end of Phase 0.**

5. **Compute budget.** Halfspace learning via LP on n≈100 attributes and m≈10⁴ examples per layer × 3 layers × 30 trials × 4 masking regimes × 2 datasets ≈ feasible on a laptop overnight. If we push to n>200 we'll need to subsample or use scikit-learn's LP solver.

6. **Decision lists may not be worth fighting.** If the improper-via-PTF route is too painful, drop decision lists from RQ2 and instead compare monotone-k-DNF vs halfspaces, which still answers RQ2 cleanly. Note this tradeoff in the writeup if we take it.

---

## 8. What to start on right now

Phase 0 + the Phase 1 synthetic reproduction. That single figure — flat fails, SLAP succeeds on the Thm 8.4 construction — is both (a) the smallest end-to-end slice that exercises every module we'll build, and (b) the strongest existence-proof that our pipeline is correctly wired. If we can produce that plot, the rest of the project is grid-search engineering. If we can't, something fundamental is wrong and we need to know before we start touching real datasets.