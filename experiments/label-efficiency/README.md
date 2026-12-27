# How Many Labels Are Label Co-occurrence Statistics Worth?

*Execution prompt for a fresh research session · 26 December 2026 · Proposed TMLR study*

## The assignment

Work in [ikoutis/co-occurrence-regularization](https://github.com/ikoutis/co-occurrence-regularization). Design, implement, run and analyze a controlled study of semi-supervised node classification. Start by reading this entire document. Use the current repository, record its commit and compare it with the [snapshot behind this plan](https://github.com/ikoutis/co-occurrence-regularization/tree/3999de6c393685479aa03679ca68d9e8c8adefa8). Keep the original runs intact. Put the new work under this directory and document any necessary shared changes.

**The question to answer is quantitative.** Suppose a learner has the graph, node features, five labeled vertices per class and a table describing which classes tend to be neighbors. How many labels per class would the same learner need without that table to reach the same test performance? Could five match twenty? When is the answer fewer than five?

Answer separately for an idealized table computed from all labels, a table estimated from the few labels available, and coarser statistics. Measure what each learner can extract with the chosen procedure. Do not claim an information-theoretic value or assume that the true table maximizes accuracy.

For a first run, go to [the execution order](#7-execution-order-and-deliverables) after reviewing the protocol. Keep a run ledger starting with the pilot. The primary output is a reproducible answer, including negative or inconclusive results. Run the checks and pilot before committing substantial compute. Work in stages and leave enough information to resume exactly. This document specifies the experiments. It contains no implementation or new results.

## 1. What is already here

Read [FINDINGS](../../FINDINGS.md), [OPEN_QUESTIONS](../../OPEN_QUESTIONS.md), the [oracle sweep](../../medium_graph/results/oracle_gnn/), the [Transformer sweep](../../medium_graph/GTs_baselines/mlp_gt/), [co-occurrence diagnostics](../../medium_graph/measure_cooc_quality.py) and the [zero-label pilot](../cooc_recovery/cooc_recovery.py). Treat these as exploratory work. Preserve the following distinctions.

- The original oracle used ground-truth labels including test nodes. At fixed $\lambda=0.4$ the Cora MLP gained 3.62 accuracy points and the GCN gained 1.98. On PubMed the corresponding changes were +2.22 and −0.06. Does the GNN already have the useful signal? Does the MLP simply benefit from seeing any edges through its loss?
- On Amazon Computers the stored GNN training split has 8,251 labels. The Transformer sweep requested 20 per class, or 200 total. The Amazon Photo and both Coauthor comparisons also mixed protocols. Never infer an architectural effect by comparing those gains. Rebuild both sides.
- A retrospective maximum over test scores is optimistic. The historical files include repeated and missing rows, differences in normalization and model settings, and some binary metrics mislabeled as accuracy. Recompute results from identified runs. For example, the Squirrel oracle gain of 1.42 belongs to GraphSAGE in the stored files.
- No Transformer oracle sweep was found in the snapshot. Run one for every corrected Transformer below. Never use the old local-only results as evidence about global attention.

### Questions in priority order

1. **Label value.** At fixed graph, architecture, split and label budget, how far does the oracle shift the learning curve? How much of the shift is achievable with no additional ground truth?
2. **Content.** Are class proportions, a tendency to agree across edges, or generic access to edges enough? Do the identities of the classes that co-occur add anything?
3. **Architecture.** Does adding local propagation change the *incremental* value of the table? Does adding global attention change it? Include the possibility that neither explains the effect.
4. **Mechanism.** Does a better estimate of the edge statistics improve their recovery, task performance, both, or neither? Can statistics alone constrain labels without identifying them?

## 2. Freeze the information available to each learner

Use transductive single-label classification. Every learner gets the same node identities, feature matrix, class vocabulary and graph. An MLP ignores edges in its forward pass. Its training loss can still transmit graph information. Keep the following regimes separate in all tables.

| Regime | Extra information available at training time | Interpretation |
|---|---|---|
| Supervised baseline | None beyond the sampled node labels | Reference curve for that architecture |
| Estimated | Frozen statistics from a teacher trained on exactly those labels, features and permitted graph information | Practical regularization or transfer using existing information |
| Full oracle | Only the specified aggregate computed from all ground-truth labels, including validation and test nodes | Privileged-information experiment. Never report as ordinary test generalization |
| Restricted oracle | Aggregate computed only on an explicitly identified reference sample or independent source | Cost and transferability of obtaining the statistic |

Implement the oracle as a separate preprocessing step. Pass the training process only the requested aggregate, never the underlying labels, link-specific answers, per-node counts or a mask encoding their identities. Record provenance, sample size, precision and smoothing. Never reuse a privileged teacher or checkpoint in the practical arm. With masks and training labels fixed, permuting hidden labels must leave the baseline and estimated training inputs, parameters and predictions unchanged under deterministic replay. Oracle runs should change only through the allowed statistic.

### Datasets and sampling

- **Pilot:** Cora, Amazon Computers and Amazon Ratings. These test the earlier positive finding, the largest split discrepancy and a heterophilic setting. Use pilot results for engineering and development. Mark them in every figure.
- **Main panel:** add CiteSeer, PubMed, Amazon Photo, Coauthor CS, Coauthor Physics, WikiCS and Roman Empire. Use these seven graphs for the locked primary comparison. Use Cora and CiteSeer as distinct datasets and normalize names across loaders. Report all ten individually. All have historical results, so even the locked comparison is a fresh evaluation on previously explored datasets.
- **Robustness:** add Minesweeper and Questions as binary tasks. Use documented duplicate-filtered Chameleon and Squirrel with dataset versions and hashes. Keep legacy variants in a separate reproduction table. Repeat selected comparisons on ogbn-arxiv with its official temporal split, drawing labels only from training years. Mark the full oracle there as using future information. Include a past-only reference.
- Save one canonical node ordering, feature preprocessing, class mapping, edge list and split manifest per dataset. Verify identities across the two loaders. Report class sizes, isolates, direction, duplicate handling and edge counts. For the main study use a simple undirected graph and both orientations of each edge. Remove self-loops for the statistic and edge loss. Handle architectural self-loops separately. Reproduce the old loop convention in an ablation since it creates synthetic agreement.
- For each main graph and split, reserve a common stratified test set of 20% per class, rounding up, before sampling labels. Shuffle the remaining members once per class. Use nested prefixes of **2, 5, 10, 20, 50 and 100 labeled vertices per class**. Also run a high-supervision reference using the entire remaining pool. Use the same test nodes at every budget. Unselected nodes remain in the graph without revealing their labels. Record both per-class and total counts. If a budget is infeasible, mark it unavailable for all arms, never sample with replacement or shrink the test set to make a point fit.
- Include a secondary uniform-at-random sampling experiment at matched total counts, allowing absent classes. Distinguish the assumption of a class-balanced sampler from practical annotation. For official splits respect the supplied partitions and restrict the prefixes to the training pool.
- Primary unit of replication is a fresh split. For the final comparison use 10 split seeds numbered 100–109 and two independent student initializations per split numbered 0 and 1. Pilot on three separate seeds 0–2 and one initialization. Derive separate reproducible streams for graph generation, data splits, teacher fitting, student initialization, dropout and shuffles. Pair the student initialization and training randomness across conditions wherever possible. Creating a teacher must never advance the student random stream.

### Pay for validation labels

**Primary curves use no target validation labels.** On the three development graphs only, reserve an additional 10% per class from the original class sizes for development validation, disjoint from the test set and training prefixes. Use these nodes to choose transferable settings and fixed training durations. Freeze the recipe before evaluating the seven remaining graphs. Exclude development validation nodes from development training and testing. Report the development cost separately. Use a predetermined final checkpoint on the locked graphs. No target labels may choose an epoch, restart, regularization strength or architecture outside the stated budget.

Run a secondary conventional validation protocol on the pilot graphs and the two locked graphs PubMed and Roman Empire. Reserve five additional labeled nodes per class from the training pool, disjoint from training prefixes. Compare arms with the same validation budget and plot total labels used, including these five. Give the baseline a matched-total alternative that spends those labels on training with the frozen recipe. Save the selected checkpoint and compute every diagnostic from that checkpoint.

## 3. Establish what actually runs

Inspect [the GNN driver](../../medium_graph/main.py), [the Transformer driver](../../medium_graph/GTs_baselines/main.py), [the model factory](../../medium_graph/GTs_baselines/parse.py) and both split loaders. Use one split manifest and evaluator for all models. Instantiate a fresh model, optimizer, scheduler and normalization state for every run. Check that a fresh run is independent of the preceding run, including the classifier head, cached graph operators and phase flags.

| Model | Main configuration | Required comparison |
|---|---|---|
| MLP | Features only in the forward pass | Isolate what the graph supplies through training alone |
| GCN, GAT, GraphSAGE | Tuned message passing with common splits | Run all three across the core grid |
| Polynormer | Local training followed by **active global attention** | Same local backbone and total updates with global attention disabled |
| SGFormer | Global attention plus an active GCN branch | Same attention branch with the graph branch disabled |

**Polynormer.** In [the local copy](../../medium_graph/GTs_baselines/polynormer.py), the global flag starts false and the local stack uses GAT convolutions. The archived sweep driver does not visibly switch heads. Compare with the [authors’ implementation](https://github.com/cornell-zhang/Polynormer), pin its revision and document differences. Specify local and global epoch counts separately. Transfer the trained local state, switch explicitly, include global parameters in optimization and evaluate the global head after the switch. Save and restore the phase with each checkpoint. A positive number of global layers alone proves nothing. Run the local-only control with the same total updates and also compare at the switch point. Keep the regularizer active in both phases for the main run.

**SGFormer.** Compare [the local implementation](../../medium_graph/GTs_baselines/sgformer.py) with the [authors’ implementation](https://github.com/qitianwu/SGFormer). The current factory ties attention depth to GCN depth. Configure these independently. Begin with one global layer, a shallow GCN and additive mixing at graph weight 0.5. Verify the activation, normalization, value projection and residual flags reach their intended modules. Check the classifier head separately because the local reset omits it. For attention alone bypass the graph branch entirely. On the pilot add the GCN branch alone and graph weights 0.25 and 0.75. State precisely which variant each row uses.

**Acceptance tests before any sweep.** Trace actual forward calls and record active parameter counts. On a nondegenerate batch, verify gradient flow and a parameter update in every active branch, and no prediction dependence on a bypassed branch. Perturb branch outputs in evaluation mode and verify the expected change in logits. With features and weights fixed, rewiring the graph should leave MLP and attention-only SGFormer logits unchanged in evaluation mode. Test topology sensitivity of the local models. This is a forward-pass check. The edge loss can transmit topology to all models during training. Check checkpoint reload equivalence, finite outputs and correct probability normalization. Record a tiny example reproducing the archived local-only path and explicitly label it. If an implementation fails, fix and rerun affected cells before interpreting results.

## 4. Specify the statistic and the loss separately

For the directed copies $E$ of the undirected edges and class probability vectors $p_u$, define

$$
Q(p)=\frac1{|E|}\sum_{(u,v)\in E}p_u p_v^\top,\qquad
r=Q\mathbf 1,\qquad C_{ij}=Q_{ij}/r_i.
$$

$Q$ is a joint distribution, $r$ the degree-weighted endpoint marginal and $C$ a row-conditional distribution. The node frequency vector $\pi$ need not equal $r$. Record all four separately. Use true one-hot vectors for the oracle and frozen teacher probabilities for the estimated table. Symmetrize before row normalization. For an empty row use a declared uniform fallback, log its occurrence, and test smoothing sensitivity. Verify row sums, symmetry of $Q$, total mass one, invariance to edge ordering and equivariance to simultaneous class renaming. For binary single-label tasks use a normalized two-class distribution, including when a single logit is used.

Reproduce [the existing penalty](../../medium_graph/regularization.py) first. With a frozen reference $C$ and student probabilities $p$, its regularizer is

$$
R(p;C)=\langle Q(p),-\log(C+10^{-6})\rangle .
$$

Keep the existing per-step detached scaling by the absolute supervised loss divided by the absolute regularizer floored at $10^{-4}$. Log both raw losses, scale, clamp frequency and the norms and cosine of the two **actual gradients** at fixed training fractions. Matching loss magnitudes does not match gradient magnitudes. Compare against fixed coefficients on the mechanistic panel. Check the unregularized path against zero weight with the same initialization.

This loss favors likely pairs. With two equally frequent classes and diagonal entries 0.9 versus off-diagonal entries 0.1, assigning every vertex to class 1 minimizes this penalty while failing to reproduce the target frequencies. Verify that example by hand and in the implementation. Do not assume that minimizing the penalty recovers the table.

### Core experiment at every feasible positive budget

Cross all six main models, all ten main datasets, all six budgets and the high-supervision reference with the following conditions. Match the student recipe within each block.

| Arm | Give the learner | Purpose |
|---|---|---|
| B | Supervised loss only | Measure the reference curve |
| S | Ordinary edge agreement, mean $1-p_u^\top p_v$ | Control for receiving any graph smoothing signal |
| E | Frozen $C$ from a separately trained feature-only MLP | Test practical use of the same labels |
| O | Full oracle $C$ | Test the present penalty with perfect aggregate input |
| F | Oracle node frequencies $\pi$ only | Match mean predicted class probabilities to $\pi$ by Jensen–Shannon divergence |
| H | Oracle edge agreement rate $h=\operatorname{tr}Q$ only | Use a table with diagonal $h$ and all off-diagonal entries $(1-h)/(K-1)$ for $K$ classes, with the same edge penalty |
| M | Oracle endpoint frequencies $r$ and agreement $h$ | Control for their combined effect before attributing gains to specific class pairs |

For M, use the maximum-entropy symmetric joint table with row sums $r$ and trace $h$, then row-normalize and use the same penalty. The true joint table proves feasibility. Check the achieved constraints numerically, including boundary solutions, and flag solver failure. In the binary symmetric case these constraints determine the full table, so M and O should coincide. This is a useful implementation test. The main comparison of class-pair detail is O versus M on multiclass datasets.

Fit one common frozen MLP teacher per dataset, split, budget and teacher seed, trained only on the permitted labels. Reuse the identical teacher across students. Begin with a two-layer teacher and include 500 epochs among the development settings. Fix the teacher recipe independently of student gains. For an MLP student keep teacher and student initializations independent. Account for teacher time and compare to a compute-matched longer supervised run, MLP soft-target distillation and, where applicable, simple teacher–student prediction averaging. Estimating a table from a teacher does not create new labels.

### Mechanism experiments

Run the following on Cora, Amazon Computers, Amazon Ratings, PubMed and Roman Empire at 2, 5, 20 and 50 labels per class where feasible. Start with five paired splits and two initializations. Extend comparisons used for central claims to the full ten splits, including any control that contradicts the proposed explanation. Include MLP, GCN, full and local-only Polynormer, and hybrid and attention-only SGFormer. For the two Transformer controls run at least B, S, E, O and M. Reuse matching core runs.

1. **Information in a pair.** Add an endpoint-only control with identical rows $r^\top$. Randomly permute the association between the table’s class names and the student’s classes using five fixed permutations. This preserves the table up to relabeling but can disrupt frequency alignment. Interpret it alongside M. Compare an oracle computed from the real graph with one estimated after degree-preserving edge swaps, holding the propagation graph fixed. Separately rewire the edges used for the loss while keeping the table fixed. Record achieved changes in agreement and marginals.
2. **How information is used.** Compare the existing penalty, direct Jensen–Shannon matching of the joint tables, and a weighted sum of row-wise Jensen–Shannon divergences with uniform row weights. Match like information with like. Joint matching gets $r$ in addition to $C$. Include a penalty plus endpoint-marginal constraint and a marginal-only control. Repeat with estimated inputs. Measure whether improved table recovery actually predicts classification gains.
3. **Estimator versus objective.** Compare raw counts from labeled–labeled edges with smoothing, the frozen MLP, and a self-updating GNN table refreshed every 50 epochs after a fixed warm-up. Report observed edge counts and unseen rows. Interpolate between estimated and true **joint** tables at oracle fractions 0, 0.25, 0.5, 0.75 and 1 before normalization. Tag every positive fraction as privileged. Check for nonmonotone response, including estimates beating O.
4. **What does the oracle cost?** Supply counts from a disjoint labeled reference pool outside the test and student training sets. Vary its size, measure usable edges, charge all additional labels and compare with using those same extra labels directly for supervision. Include a synthetic independent graph with the same mixing law to supply an external table. Compare exact, rounded and perturbed aggregates to test dependence on precision or on the particular test population. Keep all target test labels hidden in these restricted variants.
5. **Training schedule.** With the same total updates compare joint training against a statistics-only first 20% followed by either supervision alone or the combined loss. Use direct matching for the statistics-only phase, without scaling by a nonexistent supervised loss. Cross this schedule with the architectural phases explicitly or restrict it to single-phase models and say so. Include a random-initialization and equal-compute supervised control.
6. **Competitive baselines.** Compare feature-only classification plus label propagation or Correct and Smooth, and a compatibility-aware method such as [CPGNN](https://arxiv.org/abs/2009.13566) or [compatible label propagation](https://arxiv.org/abs/2205.09389). Verify the references and implementations before using them. Use the same limited labels, graph and tuning budget. Distinguish these comparisons from the within-model effect of the penalty.

## 5. What can the table determine with zero individual labels?

Extend the [recovery pilot](../cooc_recovery/cooc_recovery.py) as a separate experiment. No labeled nodes may tune a model, select a restart, stop training or align classes during fitting. A ground-truth aggregate is still supervision. Keep zero-label results off the positive-budget interpolation.

- **Exact sanity check.** On small graphs with 8–12 vertices and two or three classes, enumerate assignments consistent with the exact edge-class count table. Repeat with node class counts, then with 1, 2 and 5 revealed anchor labels in total. Count alternatives, forced labels and ambiguous vertices. Report both named assignments and equivalence under class permutations preserving the supplied statistics and anchors. For example, on a cycle, rotating a nonconstant labeling preserves the table. Separate ambiguity of the inverse problem from optimization failure.
- **Controlled recovery.** Generate balanced and imbalanced stochastic block graphs with known labels. Begin with 1,200 vertices, three classes, mean degree 12, and 20 graph seeds per setting. Use assortative, label-independent, disassortative and class-specific mixing. Include two multiclass laws with the same marginals and trace but different pair structure, using four classes if needed. Check expected degrees and realized mixing. Vary feature information from independent noise to weakly informative features, holding the graph fixed. Supply either the realized table or its population counterpart.
- **Learners.** Compare unconstrained per-node probabilities, MLP, GCN, an attention-only model, a graph Transformer with local propagation, and graph-only spectral clustering. Compare the old edge penalty, direct joint matching and conditional matching with marginal control. Include constant-class, random and class-frequency baselines. Use five initializations and report all restarts. For a single returned assignment select only by the declared training objective.
- **Evaluation.** Report hard and soft table errors, cluster sizes, collapse rate, adjusted Rand index, normalized mutual information and Hungarian-aligned accuracy. Hungarian matching is evaluation only. Also report raw accuracy if class identities are meaningful. Break ties transparently. A matching soft table and an inaccurate hard partition are compatible outcomes. Include at least one example with multiple exact hard solutions.

## 6. Lock the comparisons and quantify label value

**Development.** Tune baseline models seriously before measuring improvements. Start from repository and author settings. Compare at most 12 prespecified baseline configurations per architecture on development validation data, covering depth, learning rate, dropout, width and duration. Use the same baseline configuration in paired comparisons. Allow the same number of regularization trials for each loss. For the scaled edge penalties use $\lambda\in\{0.01,0.1,0.2,0.4\}$ plus the shared zero baseline. Scale other objectives on development data and log their effective gradient sizes. Select one positive strength per objective by mean validation gain across development graphs, architectures and budgets, with deterministic ties favoring the smaller value. Choose the common edge-penalty strength on E alone and transfer it unchanged to O, H and M. This keeps the deployable recipe independent of the oracle. Show a fixed-strength sensitivity plot on the development panel. Report whether a validation selector allowed to choose zero would use the method. Give a retuned baseline an equal search budget as a robustness check.

**Lock before evaluating.** Save the data hashes, prespecified contrasts, metric, model settings, training lengths, exclusions, analysis conventions and random seeds in a dated manifest. Keep test outcomes out of tuning, debugging and choices about which runs to finish. Collect negative results. If a bug requires a change, describe it and identify every run that must be repeated.

### Primary comparisons

- At five labels per class compare O and E separately to B, each at the same budget. Assess whether the difference changes between five and twenty labels per class **within** a dataset and architecture. Estimate O minus E as a signed difference. Avoid ratios of small gains.
- Compare O against M to isolate the value of class-pair identities. If they tie while both improve over B, a coarser statistic may suffice. For the practical arm, check E against distillation and S before attributing a gain to co-occurrence.
- For architecture, compare the difference in gains, for example $(O-B)_{\rm hybrid}-(O-B)_{\rm attention\ only}$ within SGFormer. Repeat for Polynormer with and without its global phase. Compare gains only on matched budgets, splits and targets. Record baseline performance and remaining headroom.
- Use the mean across the six prespecified full models within each dataset, then the equal-weight mean across the seven locked datasets as the primary panel summary. Give the disaggregated results equal prominence. Show the five-versus-twenty comparison for every model and graph, including failures.

### The number in the title

For each dataset and architecture let $b(k)$ be the mean baseline score at $k$ labels per class. Let $s(k)$ be the score of the condition under study at that same budget. Draw the raw curves first.

1. Fit a nondecreasing baseline by equal-weight isotonic regression on the feasible positive budgets from 2 through 100. Retain the separate high-supervision point as a check. Flag severe nonmonotonicity and report a sensitivity analysis using just the observed grid.
2. Find the smallest baseline budget $k_{\rm eq}$ at which the fitted curve reaches $s(k)$. Interpolate linearly in $\log_2 k$ between adjacent fitted values. Use the left edge of a flat segment and show the whole plateau. Report a result beyond the measured range as censored, never extrapolate.
3. Report $k_{\rm eq}$, the signed label difference $k_{\rm eq}-k$, the total difference $K(k_{\rm eq}-k)$ for $K$ classes, and the factor $k_{\rm eq}/k$. Keep negative differences. If the baseline is flat or uncertainty spans most of the grid, state that label value is poorly identified. Report censored bootstrap fractions and avoid averaging only favorable, uncensored cases.
4. Independently test the concrete question “Can five match twenty?” Use the paired difference $s(5)-b(20)$ on the raw runs. Predeclare a noninferiority margin of **0.5 accuracy percentage points** and show sensitivity at 0 and 1 point. To claim a match, the one-sided 95% lower confidence bound must exceed the negative margin. Also require a positive gain over the five-label baseline before attributing savings to the statistic. If the baseline already saturates at five, say so. Failure to reject equality cannot establish equivalence.

For example, a model at five labels per class reaching the baseline at twenty has a descriptive equivalent of 15 additional labels per class, or 150 on a ten-class problem. For O this is the value of privileged information under this training procedure. Only for E, after accounting for all labels and teacher costs, could it support a practical annotation-saving claim.

### Uncertainty, metrics and failure reporting

- Use accuracy in percentage points for the multiclass panel, with macro-F1 and per-class recall as supporting metrics. For Questions and Minesweeper use ROC-AUC, alongside PR-AUC and a majority baseline. Report these separately. For imbalanced tasks include predicted versus actual class proportions.
- Average initializations within each split. Compute paired differences before averaging over splits. Use 10,000 paired bootstrap resamples of split IDs, carrying the full nested curves together and refitting each inverse curve. Report 95% intervals, raw split effects and the numbers of wins, ties and losses. These intervals describe split and initialization variability on a fixed graph. For the panel resample graphs first and then their splits, and give leave-one-graph-out results. With seven graphs keep generalizations modest. Do not count strengths, initializations or correlated architectures as independent graphs.
- Designate the two matched-budget gains at five and the two five-versus-twenty comparisons as the primary family for the panel. Use one-sided paired tests of improvement over zero for the two gains and of improvement over the negative margin for the two noninferiority contrasts. Use a centered hierarchical bootstrap under the boundary null and apply Holm adjustment at 5% to this family. With so few graphs give a sensitivity analysis treating the panel as fixed and resampling only splits. Report unadjusted intervals as estimates and label other contrasts exploratory. Make no individual benchmark discovery claims from the best cell.
- At the very same checkpoint measure test score, soft and hard $Q$ error, row-conditional error, marginal error, predicted class entropy, fraction in the largest class and task calibration. Quantify teacher quality separately. Record training time, teacher time, peak memory, additional edge operations and inference cost. Save out-of-memory events, divergent runs, unavailable budgets and missing cells with reasons. Rerun transient failures at the same seed. Never silently substitute favorable seeds.

## 7. Execution order and deliverables

1. **Audit and smoke test.** Verify the corrected branches, label isolation, split hashes, a tiny count table computed by hand, a collapse example and a checkpoint round trip. Recover one old condition as a diagnostic. Resolve discrepancies before proceeding.
2. **Pilot.** On the three development graphs, run MLP, GCN and both corrected Transformers at 5 and 20 labels per class with B, S, E, O and M. Start with one common positive strength of 0.2, three splits and one initialization. This is 360 student fits before tuning. Add the branch controls. Inspect branch traces, losses, gradients, runtime and variance. Do not drop datasets because of weak effects.
3. **Develop and freeze.** Finish validation-only tuning, estimate wall time and storage from measured pilot costs, and publish the run manifest inside the project. The full ten-graph core has at most 58,800 student fits before infeasible budgets, controls and tuning. Cache shared teachers and immutable statistics. Reuse identical baselines. Check available compute limits before scheduling batches.
4. **Run the locked study.** If capacity is limited, finish balanced blocks first. Prioritize B, E, O and M at 5 and 20 on all locked graphs, then complete the label curves, controls and remaining models. For example, the first balanced block with all six main models, four arms, two budgets, seven graphs, three splits and one initialization takes 1,008 student fits. Those runs count toward the locked study if nothing changes. Use the same priority order regardless of outcomes. Keep partial results explicitly partial. Execute the mechanism, zero-label and robustness studies separately. Never merge new results into the old CSVs.
5. **Report.** Leave a setup and reproduction guide, pinned environment and model sources, test report, immutable split and run manifests, raw per-run records, selected configurations, a failure ledger, analysis and a concise paper-style report. Identify which runs actually completed. Provide restart instructions and the missing-run list if the compute allocation ends.

### Figures and tables the study must produce

- Learning curves with paired uncertainty bands, faceted by dataset and model. Distinguish B, E and O visually and mark overhead for obtaining statistics.
- A table of equivalent labels and five-versus-twenty contrasts for E and O with uncertainty, censored ranges and baseline saturation.
- A comparison of full tables, marginals, agreement, their combination and topology controls. Include the strongest supervised baseline and competitive methods.
- An architecture figure comparing matched branch ablations, accompanied by a compact audit table of active modules, label counts, parameters and compute.
- A recovery versus accuracy plot with labels for collapsed solutions. Include the exact ambiguity examples and zero-label recovery results separately.
- An appendix with all settings, per-split results, sensitivity analyses, corrected legacy comparisons and cost accounting.

Close by answering three questions in plain language. **How many individual labels did the statistic replace, where did class-pair detail matter, and how much of the effect survived without access to hidden labels?** If the answer is little or none, establish whether the limiting factor was the statistic, its estimation, the training objective, or insufficient evidence to distinguish them.
