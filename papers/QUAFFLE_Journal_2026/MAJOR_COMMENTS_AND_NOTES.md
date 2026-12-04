# Major Scientific, Methodological, and Editorial Comments (`QUAFFLE_Journal_2026`)

This companion document summarizes:
1. **How to use the unified dual-format (`IOP MLST` + `arXiv`) and markup switches** in `main.tex` on Overleaf or locally;
2. **Eight major scientific, methodological, and editorial comments** discovered while auditing the manuscript against the `QUAFFLE` repository;
3. **Complete line-by-line audit tables** of all 6 `\yirang{...}` comments and all 21 `\TODO{...}` comments preserved in `main.tex` (plus the 34 action items in the archived `papers/historical/IEEE_TQE_2026/response_to_reviewers.tex`); and
4. **A complete checklist of `\anvil{...}` placeholders** ready to be populated once the full-scale 10-seed Purdue Anvil production jobs (`deploy/anvil/`) finish.

---

## 1. Overleaf Dual-Format (`IOP MLST` vs. `arXiv`) and Markup Switches

`papers/QUAFFLE_Journal_2026/main.tex` is the single self-contained dual-format manuscript file controlled by two switches at the top of `main.tex` (lines 21–29):

```latex
\newif\ifmlst
\mlsttrue       % <-- Set \mlsttrue for IOP MLST (iopart.cls); set \mlstfalse for arXiv (article.cls)
% \mlstfalse
\ifdefined\FORCEARXIV\mlstfalse\fi
\ifdefined\FORCEMLST\mlsttrue\fi

\newif\ifshowmarkup
\showmarkuptrue % <-- Set \showmarkuptrue to color \david{...} (blue) and \anvil{...} (orange);
                %     set \showmarkupfalse for clean black camera-ready text
\ifdefined\HIDEMARKUP\showmarkupfalse\fi
```

### Command-Line Compilation (Without Editing `main.tex`)
- **IOP MLST format (`main_mlst.pdf`; current build details in the dated addendum)**:
  ```bash
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
- **arXiv Preprint format (`main_arxiv.pdf`; current build details in the dated addendum)**:
  ```bash
  pdflatex -jobname=main_arxiv "\def\FORCEARXIV{1}\input{main.tex}"
  bibtex main_arxiv
  pdflatex -jobname=main_arxiv "\def\FORCEARXIV{1}\input{main.tex}"
  pdflatex -jobname=main_arxiv "\def\FORCEARXIV{1}\input{main.tex}"
  ```

---

## 2. Eight Major Scientific, Methodological, and Editorial Comments

### Major Comment 1: Reconciling the Three Empirical Tiers in the Manuscript
Because the original manuscript was built around a rigorous diagnosis of the initial 9-seed pre-audit baseline (`Table 1` and `Table 4` left), deleting those baseline numbers would break the logical arc of the paper (and invalidate the exact match with the OpenReview history in `response_to_reviewers.tex`). Instead, the revised manuscript cleanly organizes the empirical evidence into three complementary tiers:
1. **Tier 1 — Baseline Pre-Audit Campaign (`Table 1`, `Table 4` left, `Figure 3(a)`, `Appendix Table A1`)**: Preserves the original 9-seed means/SDs and 6-seed paired exports on the depth-$L=1$ `legacy` circuit (`8,758,146` parameters), which motivated the closed-form factorization in Proposition 1.
2. **Tier 2 — Remediated Full-Scale $128\times 128$ Deduplicated DFC24 Campaign (`Table 2`, `Table 4` right, `Figure 3(b)`, `Appendix Tables E1–E2`)**: Reports our clean deduplicated DFC24 results with water-sensitive Optical bands `(3, 5, 6)`, SAR bands `(1, 2, 4)` with `log1p`, training-set `[p1, p99]` normalization (`splits/norm_stats.json`), minimum-size-guarded Dirichlet splits ($\alpha \in \{1.0, 0.5, 0.2, 0.1\}$), and the 81-run 3-seed `{17, 314, 999}` `reupload` ($L=2$) grid (executed with the verified-equivalent `torch` state-vector simulator, `HANDOFF.md` Section 6.2–6.3) with post-hoc knockout attribution, alongside `\anvil{...}` placeholders for the queued 10-seed Purdue Anvil run.
3. **Tier 3 — Controlled 4-Panel Multi-Seed Architectural Ablation Suite (`Table 5`, $32\times 32$, $c_0=8, d_b=64$, $n=3$ paired seeds `{42, 77, 123}`, 81 runs)**: Isolates (Panel 1) `legacy` ($L=1$), `reupload` ($L=2$), and `HQ-UNet` ($2\times 2$) against structure-matched classical controls (`linear`, `mlp`, `hqunet_spatial`) under multiplicative `affine` skip gating; (Panel 2) `shared3`, `concat6`, and `dual_stem` multimodal stems; (Panel 3) Euclidean `FedAvg` vs. Circular $S^1$ + `FedProx` ($\mu=0.05$) on disjoint sensor silos; and (Panel 4) qubit-width scaling $n_q \in \{4, 8, 16\}$ across $d_q \in \{16, 32\}$.

### Major Comment 2: Knockout Observations and Their Attribution Limits
The historical globally pooled 32-channel output intervention reports at most 0.0015 absolute IoU change across 27 checkpoints, while ordinary skips and 224 classical bottleneck channels remain. This supports weak inference reliance on that perturbed output in those fitted models. It does **not** identify the causal contribution of either remaining path or exclude a training-time effect.

The historical small architectural sweep and its reported width-16 score are retained as separate evidence, not newly verified here. A larger quantum fraction, spatial encoding, multiplicative modulation or full bottleneck replacement does not guarantee prediction dependence or improved accuracy. In the separately completed full-16-qubit HQ control screen, the permanently zero deepest bottleneck has the highest validation mean. See the dated addendum below and `tab:hq_controls` in `main.tex`.

### Major Comment 3: Why the Parameter-Matched MLP Control Saturates at Hidden Rank $h=3$ (Proposition 2)
When reviewer comments asked for a qubit-width sweep ($n_q > 4$) and a two-layer MLP control, a subtle mathematical property emerged (`Proposition 2` in `Appendix C`):
- A per-group `reupload` circuit of depth $L$ and width $n_q$ has $P_{\mathrm{Q}}(n_q, L) = 4 L n_q$ trainable parameters (`32, 64, 128` parameters per group at $L=2$ for $n_q = 4, 8, 16$, or `4 L d_{q,eff}` total quantum parameters across all groups where `d_{q,eff} = (d_q // n_q) * n_q` — equal to `256` at $d_q = 32$ for all divisible widths $n_q \in \{2, 4, 8, 16\}$, and `192` at $n_q = 12, d_q = 32$ unless paired with a divisible budget such as $d_q = 48$).
- A parameter-matched dense two-layer classical MLP control $\mathbb{R}^{n_q} \to \mathbb{R}^h \to \mathbb{R}^{n_q}$ has $P_{\mathrm{MLP}}(n_q, h) = (2n_q + 1)h + n_q$ parameters. Setting $P_{\mathrm{MLP}} \approx P_{\mathrm{Q}}$ gives:
  $$h_*(n_q, L) = \frac{(4L - 1)n_q}{2n_q + 1} \xrightarrow{n_q \to \infty} 2L - \frac{1}{2}.$$
- At $L=2$, $h_*(n_q, 2) = \frac{7n_q}{2n_q + 1} \in [2.80, 3.39]$ rounds to **$h = 3$ for every register width $n_q \in \{2, 4, 8, 12, 16\}$**. Thus, as $n_q$ increases from 4 to 16 under a fixed parameter budget, the classical MLP control is forced through a rank-3 hidden bottleneck ($\mathrm{rank}(\partial f_{\mathrm{MLP}}/\partial z_g) \le 3$), whereas the 16-qubit quantum circuit couples all 16 channels unitarily in $(\mathbb{C}^2)^{\otimes 16}$ without factoring through $\mathbb{R}^3$.

### Major Comment 4: Four Data-Hygiene Bugs Found and Fixed in the Repository Audit
The dramatic jump in clean Optical IoU (`0.538` $\to$ `0.803–0.822`) and Dirichlet Pooled IoU (`0.337 ± 0.177` $\to$ `0.735 ± 0.024`) between `Table 1` and `Table 2` is fully explained by four concrete codebase bugs documented in `Section 3.1` and `Appendix D`:
1. **Accidental Band Slicing (`flood_data.py`)**: DFC24 Optical GeoTIFFs have 12 bands; slicing bands `(1, 2, 3)` selected `(COASTAL, BLUE, GREEN)` and discarded the near-infrared (`NIR`, band 5) and short-wave infrared (`SWIR1`, band 6) bands where water absorption is strongest. Similarly, SAR GeoTIFFs have 6 bands (`VV, VH, MERIT_DEM, COP_DEM, WORLDCOVER, WATER_OCC`); bands `(1, 2, 4)` select `(VV, VH, COP_DEM)`.
2. **SAR Train–Test Leakage and Contradictory Labels (`tools/dedup_splits.py`)**: Decoded pixel-array MD5 hashing (`array_md5`) uncovered **29 SAR test tiles that were pixel-identical to SAR training tiles**, 1 internal SAR test duplicate, and 151 redundant duplicate SAR training copies (including 18 duplicate training pairs, or 36 tiles, with contradictory binary flood masks). Removing the leaked test tiles and redundant training copies reduces SAR from `1,467 train / 164 test` to `1,316 clean train / 134 clean test` (`1,551 train / 205 test` in Pooled, as stored in `splits/flood_SAR.json` and `splits/flood_combined.json`), or `1,298 train / 134 test` (`1,533` Pooled) when the 18 conflicting-mask training pairs are also dropped altogether (`--conflict-policy drop`).
3. **Per-Tile `uint8` Min–Max Stretching (`splits/norm_stats.json`)**: Pre-audit runs stretched each tile independently by its own `[2%, 98%]` percentiles and quantized to `uint8`, making a completely dry land tile have the same brightness distribution as a completely flooded tile. Fitting global `[1%, 99%]` `float32` statistics on the deduplicated training split (`tools/compute_norm_stats.py`, which also supports `--exclude-val` to restrict to the 85% fit split, with `log1p` on linear-amplitude SAR `VV, VH`) preserves cross-tile radiometric meaning.
4. **Unconstrained Dirichlet Draws Without a Minimum Client Size Floor (`tools/training_common.py`)**: Both the baseline and remediated Dirichlet partitioners (`partition_dirichlet` in `tools/training_common.py`) group tiles into binary pseudo-classes based on whether the tile's flooded pixel fraction exceeds 5% (`labels = (flood_fractions > 0.05).astype(int)`). Whereas the pre-audit partitioner allowed unconstrained Dirichlet draws that occasionally left a client with almost no samples, our remediated partitioner enforces a minimum per-client sample floor (`min_size = 16`) alongside best-validation checkpoint selection, eliminating single-seed collapse across $\alpha \in \{1.0, 0.5, 0.2, 0.1\}$.

### Major Comment 5: Exact Closed-Form Depolarizing Noise Formula (`Section 4.6`)
In `Section 4.6`, under PennyLane's `DepolarizingChannel(p)` and `TwoQubitDepolarizingChannel(p)` parametrization (which shrinks non-identity single-qubit Paulis by $1 - \frac{4}{3}p$ and non-identity two-qubit Paulis by $1 - \frac{16}{15}p$, reaching complete depolarization at $p = 3/4$ and $15/16$), each of the $s_j \in \{3, 2, 3, 4\}$ qubits in the Pauli-$Z$ support of output $j$ in Equation (4) passes through two single-qubit rotations ($R_X, R_Y$), and the backward-propagated Pauli string intersects $b_j \in \{4, 2, 3, 4\}$ CNOT gates non-trivially:
$$\eta_j(p) = \left(1 - \frac{4}{3}p\right)^{2 s_j}\left(1 - \frac{16}{15}p\right)^{b_j}, \qquad (s_j, b_j) \in \{(3,4),\, (2,2),\, (3,3),\, (4,4)\}.$$
Evaluating this exact closed form gives $\eta_j(p) = (0.988, 0.993, 0.989, 0.985) \in [0.985, 0.993]$ at $p = 0.1\%$, $(0.884, 0.928, 0.893, 0.861) \in [0.86, 0.93]$ at $p = 1\%$, $(0.531, 0.680, 0.561, 0.463) \in [0.46, 0.68]$ at $p = 5\%$, and $(0.270, 0.450, 0.302, 0.203) \in [0.20, 0.45]$ at $p = 10\%$—reproducing the density-matrix simulation values to two decimal places. Furthermore, our knockout evaluations test both endpoints $\eta = 1$ (`on`) and $\eta = 0$ (`zero`) across all 27 clean `reupload` ($L=2$) checkpoints (`Appendix Table E2`, $|\mathrm{IoU}_{\mathrm{on}} - \mathrm{IoU}_{\mathrm{zero}}| \le 0.0015$), while direct evaluations at intermediate $\eta_j(p)$ values on saved Anvil checkpoints are scheduled under GitHub Issue #12 (`\anvil{...}`).

### Major Comment 6: Reconciling the NeurIPS Paired $t$-Interval with Wilcoxon $p=0.094$ on Federated Random SAR
In `Section 4.3` (`Table 4` and `Figure 3(a)`), the `\TODO` noted that the earlier NeurIPS forest plot showed the Federated Random SAR 95% confidence interval excluding zero whereas the exact Wilcoxon test gave $p = 0.094$.
- Inspecting `images/forest/iou_delta_forest_data.json` resolves this completely: the six paired differences (`quantum - classical`) for Federated Random SAR across seeds `{17, 31, 77, 314, 512, 999}` are `[-0.018464, -0.012164, -0.005767, +0.007241, -0.011103, -0.009937]`, with sample mean $-0.008366$, sample SD $s = 0.008680$, and standard error $\mathrm{SE} = s/\sqrt{6} = 0.003543$.
- Five of the six seeds are negative and one (`seed 314`, $+0.007241$) is positive; because $|-0.005767| < |+0.007241| < |-0.009937|$, the positive difference has signed rank $+2$, giving $W^+ = 2$ and $W^- = 19$, and an exact two-sided Wilcoxon $p = 6/64 = 0.09375 \approx 0.094$ (Holm $p_H = 0.75$).
- The earlier NeurIPS plot multiplied $\mathrm{SE}$ by the normal quantile $z_{0.975} = 1.96$, yielding $[-0.0153, -0.0014]$ (which excluded zero), whereas the exact 95% Student's $t$ interval with $\mathrm{df} = 5$ uses $t_{0.975, 5} = 2.5706$, yielding $[-0.0175, +0.0007]$ (which includes zero, consistent with $p_W = 0.094$).

### Major Comment 7: Redundant Diffusion Time-Embedding Layers (`--no-time-emb`) and Full-Bottleneck Replacement ($d_q = 256$)
In `utilsTorch/unetTorch.py`, the U-Net backbone inherited a sinusoidal `init_mlp` and per-ResnetBlock `time_mlp` linear layers from a diffusion model template. During static flood segmentation, the input time tensor is a constant zero vector ($t=0$, where the learned bias terms of `time_mlp` apply only a static per-channel scale and shift), yet those layers contain **540,864 trainable parameters** in the classical U-Net (`9,327,970` $\to$ `8,787,106`, `35.58 MiB` $\to$ `33.52 MiB`) and **524,352 parameters** in QUAFFLE at $d_q = 32$ (`8,758,146` $\to$ `8,233,794` for `legacy` $L=1$, and `8,758,370` $\to$ `8,234,018` for `reupload` $L=2$). Furthermore, when all $d_q = 256$ bottleneck channels are routed through the quantum or classical control block (eliminating the 224-channel classical bypass convolutions), total model parameters drop to **`6,835,554`** (`26.08 MiB`, a **26.7%** reduction) by default, and to **`6,426,786`** (`24.52 MiB`, a **26.9%** reduction from the `--no-time-emb` U-Net or **31.1%** from the `9,327,970` baseline U-Net) when combined with `--no-time-emb` (`Table 3`).

### Major Comment 8: Strategic Deferral of Noisy-Circuit Training Runs
As recorded in GitHub Issue #12, running full 30-epoch federated training with density-matrix (`default.mixed`) simulation across 10 seeds would increase simulation memory from $O(2^{n_q})$ state vectors to $O(4^{n_q})$ density matrices without changing the functional form of the depth-1 circuit outputs (which are rescaled by $\eta_j(p)$). The analytical damping law applies only to the stated legacy depth-one circuit. Historical `reupload` knockout endpoints are output interventions, not validation of that law for `reupload` or HQ circuits; future direct noise evaluation remains unperformed here. No claim about current Anvil allocation or job status is verified by this update.

---

## 3. Complete Audit Table of All Preserved `\yirang{...}` and `\TODO{...}` Comments in `main.tex`

Every original `\yirang{...}` (6 total) and `\TODO{...}` (21 total) comment is preserved verbatim in `main.tex` as a `%` comment followed immediately by a one-sentence `% ADDRESSED:` explanation:

| # | Tag Type | Line in `main.tex` | Original Comment Summary | How Addressed (`% ADDRESSED:` Summary) |
|---|---|---|---|---|
| Y1 | `\yirang` | L132–133 | Abstract cause-effect on why FL is needed for flood mapping | Rewrote opening sentence to establish correct cause-and-effect motivation (operational flood mapping needs multi-agency data, while sovereignty/licensing policies prohibit pooling raw imagery). |
| Y2 | `\yirang` | L135–136 | Explain FL and its limitations first, then quantum as candidate solution | Defined how FL exchanges parameter updates rather than raw imagery, stated its communication and non-IID sensor-heterogeneity bottlenecks, and framed hybrid bottleneck compression as a candidate strategy. |
| Y3 | `\yirang` | L138–139 | `"and the parameter-matched control behaves much like it"` unclear | Replaced with a precise quantitative statement showing that no reliable quantum IoU gain over the classical controls was detected (without establishing equivalence), while parameter/communication savings are shared (`6.1%` at $d_q=32$, `26.7%–31.1%` at $d_q=256$). |
| Y4 | `\yirang` | L168–169 | Placement/transition of the hybrid model evaluation paragraph in Section 1 | Relocated and added a transitional opening sentence connecting QFL literature directly to the methodological requirement for parameter- and structure-matched classical controls. |
| Y5 | `\yirang` | L173–174 | `"pair these experiments with an exact description..."` unclear | Rewrote to specify how our analytical closed-form proof, expressive multi-layer circuit remediation, and GPU/CPU timing and noise benchmarks connect to the empirical study. |
| Y6 | `\yirang` | L243–244 | Informal header `"What the circuit can compute."` in Section 2.3 | Replaced with formal paragraph heading and `Proposition 1` motivating the closed-form cosine-product derivation. |
| T1 | `\TODO` | L195–196 | Redraw Figure 1 at full page width with corrected `Two 3x3` classical path label | Redrew `quaffle_architecture.png` at full text width with corrected `Two 3x3 Weight-Standardized Convolutions + GroupNorm + SiLU (classical path on 224 ch)` label and affine gating. |
| T2 | `\TODO` | L302–303 | Log per-client angles or compare arithmetic vs. circular averaging | Implemented circular angular aggregation on $S^1$ via `atan2` (`--q-angle-agg circular` in `tools/training_common.py`) and compared it against Euclidean averaging in Table 5 Panel 3 (`+0.007` IoU). |
| T3 | `\TODO` | L320–321 | Name the three SAR bands and their polarizations | Named all 6 SAR bands (`VV, VH, MERIT_DEM, COP_DEM, WORLDCOVER, WATER_OCC`) and 12 Optical bands, comparing pre-audit `(1,2,3)` vs. remediated `(1,2,4)` / `(3,5,6)` (Table D1). |
| T4 | `\TODO` | L323–324 | Confirm `uint8` quantization, mask binarization threshold, and percentile stretch | Confirmed pre-audit per-tile `[2%, 98%]` `uint8` stretch + `> 0.5` mask binarization vs. remediated training-set `[1%, 99%]` `float32` normalization (`splits/norm_stats.json`). |
| T5 | `\TODO` | L327–328 | Report pixel-level flood fractions per dataset | Reported exact positive flood pixel fractions (`28.4%/26.9%` Optical, `11.2%/10.8%` SAR, `13.8%/16.3%` Pooled) and deduplicated tile counts (`1,316` / `1,298` SAR train, `134` SAR test) in Section 3.1 and Table D1. |
| T6 | `\TODO` | L332–333 | Define grouping used by Dirichlet partition | Defined the binary image-level flood-fraction threshold (`flood_fractions > 0.05`) in `tools/training_common.py` with the `min_size = 16` per-client floor, plus `modality` and `geo_cluster` silos. |
| T7 | `\TODO` | L339–340 | State whether ablation also pools to $1\times 1$ and broadcasts | Stated which classical controls in `ClassicalBottleneckBlock` (`utilsTorch/unetTorch.py`) operate on the unpooled $H_b\times W_b$ map (`conv1x1, depthwise3x3, lowrank`) vs. which pool to $1\times 1$ and broadcast (`linear, mlp`) or pool to $G_{\mathrm{sp}}\times G_{\mathrm{sp}}$ (`hqunet_spatial`). |
| T8 | `\TODO` | L355–356 | Name the cluster and add its citation (`\cite{anvil_citation}`) | Named the Purdue Anvil supercomputer (`NSF ACCESS allocation CIS240196`, AMD EPYC Milan + NVIDIA A100/H100 GPUs) and cited Song et al. (`\cite{anvil_citation}`). |
| T9 | `\TODO` | L360–361 | Confirm whether photonic `PTLayer` was used in any reported cell | Confirmed that the optional ORCA SDK photonic `PTLayer` hook in `utilsTorch/unetTorch.py` was never used in any reported experiment. |
| T10 | `\TODO` | L363–364 | Sync ablation, Dirichlet partition, analysis scripts, per-seed logs, and README | Synced all 6 classical ablations, `min_size=16` Dirichlet/silo partitioners, batched PyTorch/PennyLane quantum circuits, per-seed JSON exports, and updated README into `https://github.com/SECQUOIA/QUAFFLE`. |
| T11 | `\TODO` | L367–368 | Recover per-seed IoU for all 9 seeds and all 3 architectures and rerun paired tests | Added full 9-seed clean DFC24 paired comparisons and 81-run per-seed deduplicated `reupload` ($L=2$) logs (Table 4 & Appendix Table E2), plus `\anvil{...}` for the 10-seed Anvil run. |
| T12 | `\TODO` | L499–500 | Regenerate Figure 3 (`iou_delta_forest_paired.png`) from `iou_delta_forest_data.json` | Regenerated two-panel `iou_delta_forest_paired.png` from `iou_delta_forest_data.json` ($n=6$) and `quaffle_grid_3seed_results.json` ($n=3$) with per-seed dots, 95% $t$-CIs, and $p_W, p_H$. |
| T13 | `\TODO` | L504–505 | Report 95% paired $t$-CIs for all 9 cells and reconcile Federated Random SAR | Reported all 9 exact 95% $t_5$ CIs in Table 4 and reconciled Federated Random SAR (`[-0.0175, +0.0007]` under $t_5$ vs. `[-0.0153, -0.0014]` under normal $z$, with $W^+=2, p_W=0.094$). |
| T14 | `\TODO` | L559–560 | Confirm exemplar selection rule (`images/exemplars/meta.json`) in Figure 4 caption | Confirmed and stated exact test indices (`test_index 3` Optical IoU `0.957`, `test_index 3` SAR IoU `0.944`, `test_index 15` Pooled IoU `0.843`), flood fractions, and seed `999` from `images/exemplars/meta.json`. |
| T15 | `\TODO` | L564–565 | Add fixed-rule qualitative figure / error overlays across models | Documented small aggregate IoU changes under knockout (without establishing boundary-map identity) ($|\mathrm{IoU}_{\mathrm{on}} - \mathrm{IoU}_{\mathrm{zero}}| \le 0.0015$) and tagged the full-resolution median/worst-IoU FP/FN overlay figure and scatter from saved Anvil checkpoints with `\anvil{...}`. |
| T16 | `\TODO` | L571–572 | Evaluate pooled checkpoints separately on SAR and Optical test subsets | Provided the mixture decomposition formula, showed that remediated bands + `concat6`/`dual_stem` lift Pooled IoU to `0.789 ± 0.012` (DFC24) and `0.909 ± 0.010` (Panel 2), and tagged subset disaggregation on saved Anvil pooled checkpoints with `\anvil{...}`. |
| T17 | `\TODO` | L578–579 | Measure wall-clock time per round, inference latency, and peak GPU memory | Reported full-model A100 step latency from SLURM job 21586444 (`308.7 ms` unbatched loop vs. `67.9 ms` broadcast PennyLane and `45.2 ms` batched PyTorch, matching `45.2 ms` classical ablation) and tagged full-scale Anvil round/VRAM telemetry across $n_q \in \{4,8,12,16\}$ with `\anvil{...}`. |
| T18 | `\TODO` | L583–584 | Measure update size and IoU under `float16`, `int8`, and `top-k` updates | Reported exact payload sizes for `float16` (`17.79 MiB`), `int8` (`8.90 MiB`), `top-10%` with 32-bit indices (`7.12 MiB`, or `5.34 MiB` with 16-bit delta indices), and `--no-time-emb` / $d_q=256$ (`24.52 MiB`) in Table 3, with Anvil compressed-upload IoU in `\anvil{...}`. |
| T19 | `\TODO` | L595–596 | Evaluate trained checkpoints with branch outputs scaled by noise factors at `p = 0, 1, 5, 10%` | Derived exact closed-form damping $\eta_j(p) = (1 - \frac{4}{3}p)^{2s_j}(1 - \frac{16}{15}p)^{b_j}$ at $p \in \{0.1\%, 1\%, 5\%, 10\%\}$, reported empirical endpoint knockouts ($\eta=1$ vs. $\eta=0$, $|\Delta\mathrm{IoU}| \le 0.0015$), and scheduled post-Anvil checkpoint noise evaluations (Issue #12, `\anvil{...}`). |
| T20 | `\TODO` | L639–640 | Write IOP Acknowledgment (funding sources, conflicts of interest, Anvil citation) | Added complete IOP-compliant Acknowledgment citing NSF ACCESS allocation `CIS240196` on Purdue Anvil (`\cite{anvil_citation}`) and declaring no conflicts of interest. |
| T21 | `\TODO` | L647–648 | Confirm Data Availability Statement against IOP policy, add repository DOI and checkpoint link | Updated Data Availability Statement with IEEE Dataport DFC24 DOI, public GitHub repository (`splits/`, `norm_stats.json`, JSON exports), and `\anvil{...}` placeholder for the final Zenodo release DOI and checkpoint archive. |

---

## 4. Checklist of `\anvil{...}` Placeholders to Fill After Purdue Anvil Runs Complete

All queued full-scale $128\times 128$, 10-seed (`{7, 17, 31, 42, 77, 123, 256, 314, 512, 999}`) Purdue Anvil jobs (`deploy/anvil/`) are visibly tagged in `main.tex` with `\anvil{...}`:

1. **Abstract (L146)**: `\anvil{10-seed full-scale $128\times 128$ campaign in progress}` $\to$ Replace with headline 10-seed full-scale $128\times 128$ Test IoU summary once Anvil jobs complete.
2. **Section 3.3 (L364 & L369)**: `\anvil{...}` for the 27-run PennyLane rerun and `\anvil{10-seed full-scale per-seed logs queued on Anvil}`.
3. **Table 2 (`tab:clean_dfc24`, L421 & L432)**:
   - Row `Central QUAFFLE (n_q=16 / HQ-UNet)`: `\anvil{10-seed 128^2 Opt.}`, `\anvil{10-seed 128^2 SAR}`, `\anvil{10-seed 128^2 Dual-Stem}`
   - Row `QUAFFLE, Sensor Silos (S^1+FedProx)`: `\anvil{10-seed 128^2 Silo}`, `\anvil{10-seed 128^2 Silo}`, `\anvil{10-seed 128^2 Modality}`
4. **Section 4.3 (L551 & L565)**:
   - `\anvil{10-seed $n_q \in \{2,4,8,12,16\}$ full-scale DFC24 sweep}`
   - `\anvil{median/worst-case FP/FN overlay figure and per-image IoU scatter from saved Anvil checkpoints}`
5. **Section 4.4 (L572)**: `\anvil{disaggregated Optical-test and SAR-test IoU of pooled checkpoints}`
6. **Section 4.5 (L579 & L584)**:
   - `\anvil{full-scale A100/H100 round wall-clock, inference latency, and peak VRAM table}`
   - `\anvil{full-scale quantized-update IoU retention table}`
7. **Section 4.6 (L596)**: `\anvil{post-Anvil checkpoint noise-sensitivity table at $p \in \{0, 0.1\%, 1\%, 5\%, 10\%\}$}`
8. **Section 5.1 (L621)**: `\anvil{10-seed full-scale campaign}`
9. **Data Availability Statement (L645) & Table C1 (`tab:hparams`, L738)**: `\anvil{mint Zenodo archive DOI upon completion of final 10-seed Anvil campaign}` and `Seeds: 9 (clean grid: 3; Anvil: \anvil{10})`.


---

## 2026-10-28 addendum: completed HQ controls and prospective procedure boundary

This focused local correction adds a separate centralized full-16-qubit HQ table and corrects unsupported equivalence and knockout-causality language. Earlier tables, proof statements, timing claims and Anvil placeholders remain historical material, not globally re-audited evidence or verified current job status. Old line numbers above refer to the earlier draft. Original sources and PDFs/zip were retained byte-for-byte with SHA256 inventories under `results/hq_dfc24_decision_20261028/manuscript/before/` before editing. The unpublished `papers/` sources and root package zip stay ignored and local.

The completed study uses five arms at historical common rate 0.003, three paired seeds, 20 fit records (12 fresh, eight byte-audited reuses), and 15 new primary test replays after the full fit/checkpoint audit. Each seed optimizes 128 tiles, fits normalization on 1,303 tiles excluding 230 validation tiles, and evaluates the already exposed 205-tile test split descriptively. The architecture uses full 16-qubit computation, tanh radians **without pi**, 32 X/Z outputs, full dense reconstruction, and ordinary skips. It is an architectural transfer, not LandCover.ai replication; legacy cosine factorization and its noise law do not transfer automatically.

Learned-minus-frozen validation foreground IoU is +0.277 ± 0.887 percentage points (2/3 positive seeds), and the permanently zero bottleneck has the highest validation mean. Quantum-minus-affine descriptive test IoU is +0.402 ± 0.519 points. The affine/MLP comparisons reduce full-model parameters by only 0.45%/1.49%, respectively. The zero model's 73,941 `requires_grad=True` parameters are not a functionally active count: 32,768 first-upsampling weights multiply permanently zero inputs. These results constrain claims without establishing equivalence, significance or quantum superiority.

A prospective full-fit protocol compares learned, frozen, zero and compact-affine **training procedures** with equal per-arm two-rate selection on seed 42 and selected-rate follow-ups on 77/123: 16 fresh fits and 12 selected checkpoints. Different selected rates confound a trainability-only interpretation. Full-fit runner implementation and measured profiling of all four actual arms under Alan's Anvil allocation are explicit launch gates; neither is delivered as experimental evidence here. No fresh holdout or already-running campaign is implied.

Build and package verification for this revision are recorded in `results/hq_dfc24_decision_20261028/manuscript/`; the dated source/PDF inventories identify the actual artifacts. Historical build logs left beside the original source are not the new build evidence.

Verified local build for this revision: **IOP MLST, 39 pages; arXiv, 33 pages**. Both formats completed with the existing pdflatex/BibTeX toolchain in clean task-owned build copies under a 1 GiB memory limit with swap disabled. Final passes have no overfull boxes or unresolved citation/reference warnings; existing font-substitution, mathematical-bookmark and underfull-box warnings are retained in the full logs. Current PDF/zip hashes and exact page locations are recorded in `results/hq_dfc24_decision_20261028/manuscript/verification.json`; this build validates compilation and scoped artifact consistency, not all historical scientific claims.

---

## 2026-12-04 addendum: literature audit, BibTeX corrections, native LandCover.ai comparison, and analytical noise tooling

This synchronization updates the manuscript against verified primary comparator papers (kept local and `.gitignore`d under `papers/references/`) and completed repository PRs `#66`/`#67` (native LandCover.ai pilot implementation and completed results) and `#69` (implementing Issue `#49` `--quantum-damping-eval`, with Issue `#12` full noisy density-matrix training closed as not planned). `.gitignore` tracks only this manuscript source tree under `papers/QUAFFLE_Journal_2026/`; downloaded third-party reference PDFs (`papers/references/`, `papers/QUAFFLE_papers_archive.zip`), historical drafts (`papers/historical/`), build artifacts, `results/`, and `QUAFFLE_*.zip` remain `.gitignore`d and strictly local.

### Bibliography fixes and verified additions (`references.bib`)
- Fixed `hqunet2026`: replaced mismatched author/venue metadata (`Ceschini et al., IEEE JSTARS 2025`) with verified **Hossain, Patel, Vanani, and Banerjee (2026)**, `arXiv:2604.27206`.
- Fixed `Falco_2024`: updated title, volume (`38`), pages (`311--326`), and compound surname formatting (`{De Falco}`, `{Le Saux}`) from the published *KI - Künstliche Intelligenz* PDF.
- Fixed `Li2024RadarUNetFlood`: corrected volume (`626` -> `632`), article number (`130171` -> `130871`), and DOI (`10.1016/j.jhydrol.2024.130871`) from the published *Journal of Hydrology* PDF.
- Updated `dutta2024federatedChemE` to its published *Ind. Eng. Chem. Res.* 2025 citation (Vol. 64, No. 15, pp. 7767--7783, DOI `10.1021/acs.iecr.4c03805`), fixed a duplicate surname word in `dutta2024federatedNeurIPS`, normalized author formatting in `DuttaMQFL2024` and `Persello_2024_DFC24` (`{Le Moigne}`), added verified volume/pages for `Farooq_2023` (Vol. 11, pp. 24472--24483) and `Wang_2025` (Vol. 15, 3295), and removed leftover citation-artifact comments.
- Added 10 verified comparator entries from the local PDF library: `Li2026DFC24` (Vol. 19, pp. 5385--5399, DOI `10.1109/JSTARS.2026.3652462`), `Boguszewski2021LandCoverAI`, `Russo2025QuantumAttentionUNet`, `HQFNet2026`, `Halab2026QUNet` (*Big Data Cogn. Comput.* 2026, 10(1):12, published Dec 30 2025 in Vol. 10 Issue 1 2026), `Cerezo2025Simulability`, `Gurung2025satQFL`, `Gurung2025orbQFL`, `Nguyen2025QFLSurvey`, and `Sebastianelli2021QCNN`.

### Manuscript content updates (`main.tex`) and Round 1 independent review fixes (Neon & Opus)
- **Literature positioning (Section 1, Table 1 `tab:lit_comparison`)**: Added a structured side-by-side comparison against hybrid quantum U-Net / EO segmentation (`De Falco et al.`, `Russo et al.`, `HQ-UNet`, `HQF-Net`, `QU-Net`), classical federated remote sensing (`FedUKD`, `GeoFed`, `Moreno-Álvarez et al.`), and healthcare/LEO satellite QFL (`FedQTN`, `sat-QFL`, `orb-QFL`), plus `Cerezo et al.` on barren plateaus and classical simulability. Following independent Round 1 reviews by Neon (`gemini-4-neon-high`) and Opus (`claude-opus-5-5-high`), corrected the `sat-QFL` connectivity/QKD attribution, aligned Introduction contributions and Scope of claims with Table 1, updated Table 1 headers (`Model / Quantum Design`, `Classical Comparison`), clarified `FL = Yes (DFC24)`, and standardized `HQF-Net` mIoU decimals across all three datasets.
- **Official DFC24 contest positioning (Section 3.1 & Section 4)**: Cited `Li2026DFC24` (*IEEE JSTARS* Vol. 19, 2026) with exact Track 1 SAR and Track 2 optical classical F1 benchmarks (clarifying after Opus Round 1 review that Track 2's 89.84% F1 ensemble is the first-place team's winning submission and that our higher numeric SAR Dice reflects the different public split, resolution, and protocol).
- **Bounded native `LandCover.ai` comparison (Section 4.2, Table 5 `tab:landcover_native`, PR `#66` impl / PR `#67` results)**: Added the verified three-seed (`{42, 77, 123}`) comparison under `benchmarks/landcover_native_local_20261028/` (`46.06 ± 0.78%` validation mIoU for learned quantum vs. `45.90 ± 0.42%` compact affine, `+0.157 ± 0.384` pp, `+0.818 ± 0.967` pp over frozen quantum, and `46.05 ± 1.67%` zero bottleneck; predefined `+1` pp screen failed; all 12 selected checkpoints at epoch 55 or 60; `0.019%` parameter reduction at `10.7x` simulator fit wall time). Following Round 1 reviews, fixed the lead topic sentence ("no clear quantum gain over the compact-affine or zero-bottleneck controls"), explicitly specified the 16-qubit brickwork encoding without $\pi$ and per-seed paired initialization across arms, added full statistical framing and LR/calibration caveats to Section 4.2, Table 5, and Section 5.1 (`Internal validity`), and balanced the Conclusion.
- **Analytical depolarizing noise tooling (Section 4.8, Issue `#49` / PR `#69`)**: Documented `--quantum-damping-eval` and `analytical_depolarizing_factors` (exact vs. PennyLane `default.mixed` to `5.4e-14` on `legacy` $L=1$, layer-wise effective $\eta_j(p)^L$ diagnostic for `reupload`; full noisy density-matrix training Issue `#12` not pursued). Following Round 1 reviews, scoped exactness cleanly in Abstract, Section 4.8, and Conclusion, removed issue-tracker jargon from manuscript prose, and verified Appendix D `\nolinkurl{tools/dedup_splits.py}` (already unescaped; standardized `\texttt{-{}-conflict-policy drop}`).

### Cross-reference check, build verification, and handoff archive boundary
- All prose cross-references in `main.tex` use LaTeX `\ref` (zero hardcoded section/table numbers in prose). Compiled `.aux` numbering for this revision: Table 1 (`tab:lit_comparison`), Section 4.1 (`sec:hq_controls`, Table 4), Section 4.2 (`sec:landcover_native`, Table 5), Section 4.8 (`sec:noise`), Appendix E (`tab:clean_grid_full` is Table E2 in MLST and Table 13 in arXiv). Pre-addendum checklist line/table numbers above remain historical.
- `QUAFFLE_Journal_2026.zip` is an **internal coauthor/Overleaf handoff package** (zero `papers/references/` PDFs, zero LaTeX build junk). Before any public journal source upload or arXiv submission, strip `MAJOR_COMMENTS_AND_NOTES.md`, `figures/iou_delta_forest_old.png`, compiled PDFs, and `% \TODO` / `% \yirang` / `% ADDRESSED` comments from `main.tex`.
- Verified local build for this revision (`r3`, after addressing Round 1 and Round 2 reviews from Neon `gemini-4-neon-high` and Opus `claude-opus-5-5-high`): **IOP MLST, 43 pages; arXiv, 37 pages** (`0` errors, `0` undefined citations/references, `0` BibTeX warnings, `0` overfull hboxes). Round 2 fixes resolved Opus's Contributions statistical-test scope placement (Section 1 bullet 2), Neon's nested `\david{...}` macro in Section 5.1, DFC24 Optical/SAR caveat wording, Section 4.2 brickwork/Table 5 stored-core/contrast-hedge wording, and Section 4.8 general-$n_q$ `analytical_depolarizing_counts` documentation. Complete SHA256 inventories and verbatim reviewer reports are recorded under `results/manuscript_literature_sync_20261204/` (`verification.json` and `reviews/`).

---

## 2026-12-04 streamlining addendum: unified diagnostic framing, tightened main body, and lean Anvil checklist

This tightening pass aligns the manuscript directly with **IOP Machine Learning: Science and Technology (MLST)** (primary target) and **Quantum Machine Intelligence** (backup target) around a single coherent negative-result / diagnostic benchmarking narrative, while retiring the stale 10-seed Anvil wishlist.

### Structural and scientific tightening (`main.tex`)
- **Unified diagnostic framing (Abstract, Sections 1, 2.4, 4, 5, 6):** Compressed the Abstract from ~670 words to ~260 words (fitting Title, Authors, Abstract, Keywords, and `Submitted to:` cleanly on **Page 1** of IOP MLST), reframed Section 2.4 (`sec:remediation`) and Discussion from "constructive remediation" to "architectural stress tests", and unified Section 5 and Section 6 around the diagnostic null/mixed findings across `legacy` $L=1$, `reupload` $L=2$, and full-16-qubit `HQ-UNet` controls on both DFC24 and bounded native `LandCover.ai`, explicitly separating full-scale deduplicated DFC24 runs (`reupload` $L=2$ under FedAvg, random, and Dirichlet) from the downscaled synthetic $32\times 32$ stress-test suite (2D spatial `HQ-UNet`, affine skip gating, modality stems, `FedProx`, circular $S^1$, and sensor-modality silos).
- **Streamlined main body and Appendices A–F:**
  - Moved the historical 9-seed pre-audit baseline table (`tab:iou`) into **Appendix A** (`Table A1`, paired on a single page with `Table A2` `tab:accauc`).
  - Led Section 4 directly with the single-recipe deduplicated full-scale DFC24 `reupload` ($L=2$) table (**Table 2**, `tab:clean_dfc24`, 9 clean rows across 3 regimes $\times$ 3 models, with stale 10-seed placeholder rows removed and no cross-campaign mixing), followed by official DFC24 contest positioning (`Li2026DFC24`), concise `sec:cvf`, paired analysis (`Table 3`, `fig:forest`), full-16-qubit HQ controls (`sec:hq_controls`, `Table 4`), bounded native `LandCover.ai` (`sec:landcover_native`, `Table 5`), model size/communication (`sec:size`, `Table 6`), simulation cost (`sec:cost`), and analytical depolarizing noise (`sec:noise`).
  - Reported the complete separate 9-seed clean DFC24 `legacy` ($L=1$) campaign alongside its own Classical U-Net and `linear` ablation controls across centralized, federated random, and non-IID Dirichlet ($\alpha \in \{1.0, 0.5, 0.2, 0.1\}$) partitions in **Appendix E** (`Table E1`, `tab:appendix_dirichlet`).
  - Moved the complete 27-scheduled-configuration (25 unique, as the $n_q=4, d_q=32$ pair in Panel 4 repeats Panel 1's baseline rows deterministically), 81-sweep-run (75 unique) downscaled synthetic $32\times 32$ 4-panel stress-test suite (`tab:mini_benchmark`, including all 13 Panel 4 rows) and its diagnostic breakdown to **Appendix F** (`Table F1`), leaving a concise summary in Section 4.2.
- **Accuracy, scope, and typography fixes (including Neon + Opus independent review fixes):**
  - Corrected the Section 4 DFC24 contest-positioning Dice citation beneath Table 2 to the exact single-campaign centralized means in `tab:clean_dfc24` (`0.891–0.892` Optical and `0.836–0.838` SAR, noting parenthetically the separate 9-seed `legacy` campaign's `0.899–0.902` Optical and `0.772–0.773` SAR Dice, corresponding to `0.817–0.822` Optical and `0.628–0.630` SAR IoU in Table E1) and aligned Section 4.1 role-matched Optical IoU gains (`+0.264` to `+0.267` in Table 2, including `+0.267` for the identical classical U-Net; `+0.278` to `+0.284` architecture-matched in Table E1).
  - Corrected exact Table E1 tracking summary (`<= 0.003` IoU vs. `linear` ablation across all 18 cells; `<= 0.002` IoU vs. both Classical U-Net and `linear` ablation across all 12 SAR and Pooled cells; `<= 0.016` vs. Classical U-Net across the 6 Optical cells with overlapping spreads) and clarified that all 18 unrounded 95% paired $t_2$ intervals in Table 3 span zero (closest: Fed, random SAR $\dIoU_{\mathrm{Q-A}} = -0.0095 \pm 0.0039$, 95% $t_2$-CI `[-0.0193, +0.0002]`).
  - Distinguished the four empirically evaluated matched bottleneck controls (`conv1x1`, `linear`, `mlp`, `hqunet_spatial`) from the two additional codebase-implemented controls (`depthwise3x3`, `lowrank`), and marked `geo_cluster` as implemented in code but not evaluated here.
  - Corrected like-for-like $d_q=256$ parameter-saving phrasing (`26.7%` default, `26.9%` when both models disable unused diffusion time embeddings; `31.1%` only when explicitly combining bottleneck narrowing with time-embedding removal vs. default baseline U-Net).
  - Corrected exact depolarizing damping rounding at $j=4$ (`0.860` at $p=1\%$ and `0.462` at $p=5\%$), exact $n=3$ sample SDs in Table 3 (`0.045`, `0.004`, `0.010`), exact random-angle knockout bound (`<= 0.0011`), exact `sec:hq_controls` late-epoch arms (seed 77 at epoch 60; seeds 42/123 at epoch 58), and Appendix F bolding/variance/confounding statements.
  - Escaped all 16 remaining `\texttt{--flag}` occurrences to `\texttt{-{}-flag}` so `T1` font encoding renders double hyphens without collapsing them into en-dashes, replaced coauthor first-name phrasing (`"Alan's actual profile"`) in `sec:hq_controls` with cluster-neutral wording, removed all em-dashes and prohibited phrasing, and verified zero hardcoded table/section numbers.

### Lean active `\anvil{...}` checklist (replacing the retired 10-seed wishlist)
All 10-seed Anvil wishlist tags (Abstract, Table 2 rows, `tab:hparams`, Section 5.1, qualitative overlay grid, pooled subset disaggregation, and full-scale VRAM telemetry) have been retired. Only **five lean, realistic placeholders** remain in `main.tex`:
1. **Width-scaling & knockout pilot logs (`sec:impl`, `sec:quantum`, `app:mini`):** Raw per-seed JSON/CSV logs and launch metadata from the completed Purdue Anvil width-scaling and knockout pilot across $n_q \in \{4, 8, 12, 16\}$ and `HQ-UNet` (no pilot results are reported in this manuscript until raw exports are archived).
2. **Optional 60-epoch full-fit 16-qubit HQ comparison (`sec:hq_controls`):** Remains explicitly unexecuted and launch-gated on measured profiling of all four arms under the target cluster allocation.
3. **Post-hoc weight-quantization IoU retention (`sec:cost`):** Cheap post-hoc check of `float16` / `int8` weight-quantization IoU retention on saved DFC24 checkpoints (distinct from quantized-uplink FedAvg training).
4. **Post-hoc analytical depolarizing damping sweep (`sec:noise`):** Cheap post-hoc `--quantum-damping-eval` sweep at $p \in \{0, 0.1\%, 1\%, 5\%, 10\%\}$ on saved Anvil checkpoints.
5. **Camera-ready release archive (`Data availability statement`):** Mint Zenodo release DOI for the camera-ready Anvil data archive.

### Verified clean-room builds for this revision
- **IOP MLST (`main_mlst.pdf`):** **42 pages total** (**29 pages** main body, Introduction starts p. 2, References pp. 30–32, Appendices A–F pp. 33–42); `0` errors, `0` undefined references/citations, `0` BibTeX warnings, `0` overfull hboxes.
- **IOP MLST camera-ready markup hidden (`\def\HIDEMARKUP{1}`):** **42 pages total**; `0` errors, `0` warnings, `0` overfull hboxes.
- **arXiv (`main_arxiv.pdf`):** **35 pages total** (**23 pages** main body, References pp. 24–26, Appendices A–F pp. 27–35); `0` errors, `0` undefined references/citations, `0` BibTeX warnings, `0` overfull hboxes.
