# Reproduction notes

The CLI combines the prototype-conditioned Connection Graph components with portable entry points for synthesis, training, and evaluation. The camera-ready paper describes the method. The release includes the original prototype library and a portable implementation of the workflow.

| Component | Release behavior |
| --- | --- |
| Problem synthesis (Sec. 3.2) | Seeded selection of parents and the five operators ADD, DELETE, MUTATE, CROSSOVER, NEW. The judge checks that anchored candidates stay in the selected structural family. This workflow uses a compact parent pool, not the historical prefix archive or experiment-specific filtering jobs. |
| Solution synthesis (Sec. 3.2) | Prototype-conditioned parameter, constraint, variable, objective, and code construction using adapted OptiMUS modules. The resulting script is accepted only after producing a finite objective. Execution validates executability; use manual curation for semantic correctness of new synthetic examples. |
| SFT (Sec. 3.3, App. B) | Qwen3-8B by default. LoRA rank 8, batch size 1, gradient accumulation 16, learning rate 2e-5, 80 epochs, maximum length 3,600. Cross-entropy loss covers completion tokens only. Over-limit rows are skipped instead of truncating their solver code. |
| LRM (Sec. 3.4, App. B) | Qwen3-1.7B regression with MSE. A correct rollout receives `1 + R_semantic + 2 * exp(-0.5 * t)`; the judge is bounded to `[0, 0.5]`. An incorrect rollout receives `-0.1` for starting with an objective or constraint and `-0.05` per missing category. The target ranks trajectories within a problem and the regressor sees the problem and trace, including the explicit prototype label. Runtime includes the selected execution backend's startup overhead. |
| Logic-TGRPO (Sec. 3.4, App. B/C) | Four rollouts per prompt, temperature 0.9, top-p 1.0, up to 5,500 thinking tokens and 1,500 answer tokens. Single-process TRL uses the raw composite reward as the policy advantage. The gate and voting rules are detailed below. |
| Evaluation (Sec. 4) | One greedy generation per problem. The README specifies `--abs-tol 0 --rel-tol 0` for exact equality of parsed numerical values. Omitting those options allows absolute tolerance 1e-4 and relative tolerance 1e-5. Macro accuracy weights each benchmark equally. The release does not include baseline agents or archived result files. |

## Prototype and evaluation overlap

The [17 reference models](../src/logic_tgrpo/prototypes.json) include problems drawn from benchmark sources. When we compared descriptions against the seven evaluation files available for this release, six of the 17 matched at least one evaluation statement after case folding and removing whitespace. This count refers to distinct prototypes. The same problem can occur in multiple datasets, and other versions or paraphrases may produce different counts.

Synthesis uses the prototype description, CG, and solver code. The loader drops the recorded answer (`solution.ans`). In this release the RL classifier and scorer use the 17 category names with family-level criteria from Appendix A. Both calls exclude the original reference statements, instance formulations, code, and answers. This design still permits prior exposure during synthesis. For a disjoint evaluation, check the exact benchmark versions, supply a disjoint library via `--prototypes` throughout the workflow, and report that change.

## How the RL reward is computed

Equation (3) tests the branches in order. The format score is the fraction of six required substrings found in the final answer. The code score is 1 for successful execution and 0 otherwise.

1. When the sum of format and code scores exceeds 1.6, add the vote, logic and prototype terms with unit weights.
2. If that test fails and the format score is below 0.7, return −0.5.
3. Return zero in the remaining cases.

For example, executable code with four of six format fields passes the first test. A missing prototype match contributes zero. This implementation clips LRM predictions to the offline target range of [−0.25, 3.5] and applies no group centering or standardization to the advantage.

The paper specifies a larger positive vote for agreement than for disagreement. The following choices make the remaining cases deterministic in this release.

- Cluster finite numerical objectives from successful executions within one prompt, using relative tolerance 1e-5 and absolute tolerance 1e-4. Zero is a valid objective. The largest cluster needs at least two votes and a unique lead.
- A finite answer matching the winning cluster receives 1.5. A valid, different answer receives 0.8. A missing answer contributes zero to the vote. A tie, all distinct answers or fewer than two valid answers yields zero vote for everyone.
- The code score measures execution separately from the numerical result. If no vote is available, the logic and prototype terms still apply to outputs passing the gate. No benchmark answer enters the vote.

## Training environment and experiment scope

The reasoning prompt adds explicit prototype and variable-order instructions, Python code fences, and a numerical objective marker to the format in Appendix C. Offline trajectory generation can include a synthetic problem's source prototype. The RL policy receives the question without this label. The CLI relies on human review of the candidate problems and their formulations before SFT.

The historical RL infrastructure used experiment-specific Unsloth and vLLM integration. This version uses a Transformers rollout path inside TRL, which can be slower and changes memory usage and timings. No attention kernel is required. The code uses `adamw_torch` and regenerates candidate statements. It exposes separate flags for disabling problem or solution anchoring (`--no-problem-anchor`, `--no-solution-anchor`) and the RL reward terms (`--no-logic`, `--no-prototype`). These settings support method-level experiments. The release omits exact intermediate batches and published checkpoint selection.

The tested protocol keeps two distinct result categories:

- **Frozen**: no parameter updates on benchmark inputs, with or without native thinking.
- **Transductive**: adapt on a proportional sample of benchmark statements, then predict over the full evaluation split with the adapted model. The adaptation file contains only `question`. The evaluator uses the benchmark answer files. The offline LRM labels come from synthetic problems.

The camera-ready Appendix D distinguishes its archived scale sweep from the final Combined run and describes a corrected ComplexOR LP reference for the main tables. Use the appropriate benchmark revision, and record any reference corrections and scoring tolerances outside this repository. The publication's exact synthesis inputs, generated/curated subsets, checkpoints, and hardware are needed to compare reported tables directly.
