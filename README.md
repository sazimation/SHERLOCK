# SHERLOCK project reference

**Project:** SHERLOCK — Parameter-Efficient Neural Decipherment of Classical Ciphertext  
**Reference compiled:** October 25, 2026  
**Purpose:** A durable, self-contained reference for understanding, planning, implementing, evaluating, and documenting the project in future sessions.

`SherlockLM/` is the requested project folder beside `Proposal/`. This folder name does not rename SHERLOCK, introduce a new model architecture, or imply that a trained model already exists. SHERLOCK has no confirmed expansion of its name.

## Contents

1. [Source authority and current status](#1-source-authority-and-current-status)
2. [Project identity and team](#2-project-identity-and-team)
3. [The project in plain language](#3-the-project-in-plain-language)
4. [Cipher background and teaching examples](#4-cipher-background-and-teaching-examples)
5. [Research questions and intended contribution](#5-research-questions-and-intended-contribution)
6. [ALICE research foundation](#6-alice-research-foundation)
7. [Task definition and scope](#7-task-definition-and-scope)
8. [Data source, quantities, and record schema](#8-data-source-quantities-and-record-schema)
9. [Data preparation and leakage prevention](#9-data-preparation-and-leakage-prevention)
10. [Model and fine-tuning configuration](#10-model-and-fine-tuning-configuration)
11. [Experiments and baselines](#11-experiments-and-baselines)
12. [Evaluation and error analysis](#12-evaluation-and-error-analysis)
13. [System workflow and features](#13-system-workflow-and-features)
14. [Technology stack](#14-technology-stack)
15. [Compute feasibility and fallback plan](#15-compute-feasibility-and-fallback-plan)
16. [Timeline and milestones](#16-timeline-and-milestones)
17. [Current individual responsibilities](#17-current-individual-responsibilities)
18. [Deliverables and completion evidence](#18-deliverables-and-completion-evidence)
19. [Proposal and presentation requirements](#19-proposal-and-presentation-requirements)
20. [Limitations, unresolved decisions, and future maintenance](#20-limitations-unresolved-decisions-and-future-maintenance)
21. [Local file map](#21-local-file-map)
22. [Research references](#22-research-references)
23. [Glossary](#23-glossary)

## 1. Source authority and current status

This reference consolidates the following materials:

- The complete [proposal generation guideline](../Proposal/PROJECT_PROPOSAL_GUIDELINE.md), including the instructor's requirements and the SHERLOCK-specific research instructions.
- The complete [written proposal](../Proposal/SHERLOCK_PROJECT_PROPOSAL.md), which contains the detailed proposed experimental design.
- The [latest team-assigned presentation, V2](../Proposal/SHERLOCK_PROJECT_PROPOSAL_TEAM_ASSIGNED_V2.pptx), including all 34 slides and the revised work-distribution notes. Physical slide 10 supplies confirmed administrative details; physical slide 32 supplies the latest four-task assignments.
- The complete local [ALICE paper](../Proposal/ALICE_An_Interpretable_Neural_Architecture_for_Gen.pdf), including its equations, tables, figures, and appendices.
- Existing project diagrams, the Gantt chart, the logo specification, earlier presentation versions, and the user's project instructions and subsequent corrections.

When sources differ, use the latest explicit user instruction for project decisions and team details. Use the guideline for proposal requirements, the detailed proposal for the current technical plan, and the actual paper for claims about ALICE. The latest presentation supersedes the older team placeholders. This reference records that reconciliation; the original files have not been rewritten.

### Status distinctions

| Category | What is established |
| --- | --- |
| Confirmed project intent | Undergraduate research into keyless decipherment using adaptation of a pretrained language model, inspired by ALICE |
| Confirmed administrative information | University, course section, semester, faculty, group name, and three members listed below |
| Current planned assignment | Four tasks per member, Sazim first and responsible for the harder technical implementation |
| Proposed technical design | English, ByT5-small with LoRA, WikiText-derived data, substitution core, optional Vigenère extension, training settings, metrics, and compute envelope |
| Existing artifacts | Proposal guideline, written proposal, presentation revisions, explanatory images, diagrams, Gantt chart, and logo |
| Implementation evidence | No project source code, prepared research dataset, adapter checkpoints, training logs, or measured SHERLOCK results were found in the inspected workspace |
| Still unknown | Student IDs, exact course dates/deadline, hardware access, measured feasibility, final package/model revisions, and actual dataset counts |

The documents describe planned research. The compilation date does not mean a scheduled project week has elapsed, an experiment has run, or the proposed configuration has passed its pilot. Preserve the distinction between a plan, an implemented component, and a measured result.

## 2. Project identity and team

| Item | Current information |
| --- | --- |
| Project name | SHERLOCK |
| Descriptive title | Parameter-Efficient Neural Decipherment of Classical Ciphertext |
| Level | Undergraduate CSE research project |
| University | North South University |
| Course and section | CSE299.8 |
| Semester | Fall 2026 |
| Group name | `221B_Baker_Street` |
| Faculty | Intisar Tahmid Naheen (ITN) |
| Member 1 | Sazim Rahman Siam |
| Member 2 | Afrin Haiat Epshita |
| Member 3 | Salman Talukder |
| Student IDs | Not provided; keep blank cells or explicit placeholders |
| Submission date and actual course deadline | Not provided |

Do not restore the obsolete claim that team membership is unknown. Do not invent student IDs, faculty designations, a formal department name, or a submission date.

## 3. The project in plain language

SHERLOCK asks whether an existing language model can be trained to recover an original English message from a classical cipher without receiving the encryption key. The model learns from many correctly paired encrypted and original messages, then attempts new messages encrypted with keys it did not see during training.

The basic inference path is:

```text
Ciphertext + a fixed task prefix
                |
                v
Pretrained ByT5 model with a trained LoRA adapter
                |
                v
Candidate plaintext
```

An independent evaluator compares that candidate with the original message. The original message is available to the evaluator, not to the model during inference.

The central difficulty is that plausible English may be wrong. A generated answer can sound natural while changing letters, inventing words, or violating the cipher's mapping. SHERLOCK therefore measures exact recovery and character errors rather than treating fluency as success.

This is primarily a research and fine-tuning project. A small local demonstration helps communicate the work, but it does not replace controlled experiments. A rule-based Caesar decoder alone would not satisfy the research objective.

### Intended beneficiaries

- Undergraduate researchers studying language models and cryptanalysis.
- Cryptography and AI educators demonstrating language patterns and model failures.
- Neural decipherment researchers interested in reproducible adaptation, cost, and reconstruction measurements.
- Historical-text researchers as a possible later audience, after appropriate additional validation.

The initial setting is academic. No commercial market size, paying customers, deployed intelligence capability, or demonstrated historical-manuscript performance is established. Cryptanalysis, academic study, historical linguistics, historical military intelligence, and scouting are the presentation's background examples of cipher use; they are not claims of SHERLOCK deployment.

## 4. Cipher background and teaching examples

- **Plaintext:** the original readable message.
- **Ciphertext:** the message after an encryption transformation.
- **Cipher:** the rule or procedure used to transform the message.
- **Key:** the particular mapping or parameter values chosen for that procedure.
- **Decryption:** applying the appropriate inverse transformation with the needed key.
- **Keyless decipherment:** attempting to infer the original message without being given that key, under stated assumptions about the task.

### Keyword substitution example used in the introductory slides

The keyword is `SHERLOCK`. Keep each keyword letter once, then append the unused alphabet letters in order:

```text
Plain:  A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
Cipher: S H E R L O C K A B D F G I J M N P Q T U V W X Y Z
```

Read down the table to encrypt and up the table to decrypt:

```text
Plaintext:  MEET AT NOON
Ciphertext: GLLT ST IJJI
```

Repeated letters keep the same mapping and spaces remain unchanged. Ordinary decryption can use the known keyword to recreate this table. SHERLOCK's intended inference receives the ciphertext without the keyword.

This example explains the concept. The core research generator samples random alphabet permutations; it is not restricted to keyword-generated alphabets or the keyword `SHERLOCK`.

### Other existing illustrative examples

| Example | Plaintext | Ciphertext | Generator-only information |
| --- | --- | --- | --- |
| Caesar illustration | `THIS IS A SECRET MESSAGE` | `WKLV LV D VHFUHW PHVVDJH` | Shift +3 |
| Substitution illustration | `MEET ME AT NOON.` | `DTTZ DT QZ FGGF.` | A–Z maps to `QWERTYUIOPASDFGHJKLZXCVBNM` |
| Vigenère illustration | `ATTACK AT DAWN!` | `KXRKGI KX BKAL!` | Key `KEY`, advancing only on letters |

These are teaching examples, not SHERLOCK predictions or experimental findings. They are shorter than the planned 32-character benchmark minimum and do not belong in its reported test set.

## 5. Research questions and intended contribution

### RQ1: effect of adaptation

To what extent does LoRA adaptation improve ByT5-small's exact recovery and character error rate on English monoalphabetic substitution ciphertext encrypted with unseen keys?

### RQ2: rank, length, and cost

How do recovery quality, output validity, and observed computing cost vary across ciphertext lengths and LoRA ranks under the proposed resource budget?

### RQ3: conditional mixed-family study

Can a jointly adapted model recover plaintext from substitution and Vigenère ciphertext when both families appear in training, but the family label and key are withheld at inference?

RQ1 and RQ2 form the minimum viable study. RQ3 is optional and depends on measured feasibility. It is not an experiment on a completely unseen cipher family.

### What the proposed contribution is

A reproducible empirical investigation of parameter-efficient adaptation of a pretrained byte-level model, with controlled rank comparisons, unseen-key tests, explicit leakage checks, structural-error measurements, and resource accounting. The bounded mixed-family experiment is a supporting extension.

### What must not be claimed

- A new project name, a different model, or a demo alone establishes novelty.
- SHERLOCK is the first neural decipherment or pretrained-model decipherment system.
- It will outperform ALICE or reach a predetermined accuracy.
- Improvement after fine-tuning proves that pretraining itself caused the improvement. That would require an appropriate matched control.
- Training on two families and testing on those same families proves generalization to a new family.
- The system breaks AES, RSA, or modern secure encryption.

Broader novelty remains subject to the literature-review milestone. Negative results can still produce a valid research contribution if the study is controlled and reproducible.

## 6. ALICE research foundation

**Source:** Jeff Shen and Lindsay M. Smith, *ALICE: An Interpretable Neural Architecture for Generalization in Substitution Ciphers*, arXiv:2509.07282v1, September 8, 2025. The supplied version is a preprint marked under review. The following describes that version, not a claim about its current publication status.

### Problem and architecture

ALICE studies one-to-one monoalphabetic substitution. For 26 letters, the mapping space contains `26!` permutations. The model must recover plaintext without receiving the mapping.

Its backbone is an encoder-only Transformer with full attention, RMSNorm, SwiGLU, and rotary position embeddings. It is not presented as fine-tuning a general pretrained language model. Unlike SHERLOCK's proposed autoregressive output, ALICE predicts the sequence in a single encoder forward pass, with the bijective version additionally solving an assignment problem.

**Symbol-wise pooling:** average representations of every occurrence of the same input symbol. This ensures repeated symbols receive consistent predictions. Consistency does not by itself ensure that different ciphertext symbols map to different plaintext letters.

**ALICE-BASE:** pooled representations followed by a linear decoding head.

**ALICE-BIJECTIVE:** a learnable query and cross-attention produce a vocabulary-sized representation, followed by a linear layer and a soft permutation mechanism. During training, Gumbel-Sinkhorn normalization provides a differentiable relaxation. The experiment uses temperature 1 and five normalization iterations. At inference, a hard linear assignment yields a permutation. The predicted mapping can be inspected directly.

**ALICE-DYNAMIC:** a smaller Transformer hypernetwork generates input-dependent embeddings. The backbone depth is reduced to keep parameter counts comparable. It improves early guesses in some analyses but does not improve final performance over the base variant in the reported comparison.

See paper sections 2–3, Figure 1, equations 1–5, and Appendix D.

### Data and training reported by ALICE

| Aspect | ALICE's reported setup |
| --- | --- |
| Main English source | QUOTES500K |
| Main sequence filter | 15–300 characters |
| Sequence split | 97.5% training / 2.5% testing; do not relabel this as a separate three-way protocol |
| Encryption | Random substitutions generated during training; spaces and punctuation unchanged |
| Multilingual source | OSCAR-derived segments in English, French, German, Italian, Latin, Portuguese, and Spanish |
| Multilingual size | 25,000 approximately 256-character segments per language, with accent normalization |
| Main model | Approximately 85 million parameters |
| Main training | 100,000 steps, batch 96, AdamW, learning rate 0.0001 |
| Other optimizer details | Beta values 0.9 and 0.95, epsilon 0.00001, weight decay 0.1 |
| Precision | BF16 operations with FP32 parameters |
| Training loss | Cross-entropy including spaces and punctuation; padding masked |
| Main reported compute | Approximately six hours on one NVIDIA H100 |

These are ALICE facts, not SHERLOCK's settings, corpus commitments, hardware requirements, or runtime estimates. The unique-key generalization experiments instead used 50,000 steps with example counts controlled.

### Findings relevant to SHERLOCK

- **Short-text performance:** Table 2 reports SER of 1.18% for ALICE-BASE and 2.32% for ALICE-BIJECTIVE below 128 characters, against 7.68% for the cited sequence-to-sequence baseline. Above 128 characters, ALICE reports 0.08% and 0.14%, while some comparison systems report zero. Do not state universal superiority.
- **Metric interpretation:** SER includes letters, spaces, and punctuation. Table 1 contains medians and 16th–84th percentile ranges. A zero median does not mean every sequence is correct.
- **Key diversity:** strong generalization emerges around 1,500 distinct training keys in the reported setup. This is not 1,500 examples and is not a guaranteed threshold for another architecture or dataset.
- **Scaling:** models from approximately 0.5M to 308M parameters are compared. The 85M setup is selected as a useful tradeoff; the largest model does not improve the final result enough to justify its extra compute in that study.
- **Interpretability:** direct mapping inspection and early-exit decoding show how predictions change through the layers. Frequency-like guesses, word formation, and character refinement are the authors' interpretation of observations, not proof of human-identical reasoning.
- **Historical example:** the multilingual Borg experiment reports 2.80% mean error across 100 transcription-mapping runs, with individual runs ranging from 0% to 6.25%. Comparator input pages differ in one cited comparison. This needs those caveats and does not validate SHERLOCK on manuscripts.
- **Speed:** Appendix G compares different hardware and decoding methods. Do not transfer ALICE's speed to ByT5 or make an unqualified same-hardware comparison.
- **LLM failures:** Appendix H gives illustrative failures. It is not a comprehensive benchmark proving that all pretrained language models fail at decipherment.

### Difference from SHERLOCK

| Dimension | ALICE | Proposed SHERLOCK |
| --- | --- | --- |
| Learning approach | Specialized encoder-only architecture | Pretrained ByT5 encoder–decoder with LoRA |
| Output constraints | Symbol pooling and optional explicit bijection | Direct generated plaintext, with violations measured |
| Primary English data | QUOTES500K | WikiText-103 raw subset |
| Additional study | Multilingual substitution and historical example | English-only, conditional substitution/Vigenère mixture |
| Main focus | Mapping structure, interpretability, generalization | Adaptation effectiveness, rank, error behavior, and cost |
| Comparison status | Published results | No SHERLOCK results established |

Unseen-key and length analyses already exist in ALICE. The other work cited by the proposal includes multilingual sequence-to-sequence decipherment, recurrence-based decipherment, and pretrained T5 decipherment with correction stages. The current proposal therefore positions SHERLOCK as a bounded comparative study, not a first-ever method.

## 7. Task definition and scope

For plaintext `x`, key `k`, and encryption procedure `E`, the generator produces:

```text
c = E_k(x)
x_hat = D_theta("decipher: " + c)
```

The key belongs to generation metadata. The model does not receive it at inference. Plaintext is the training target and the separately held evaluation reference.

### Core substitution condition

- English plaintext, uppercased.
- Uniformly sampled permutations of A–Z; fixed points are allowed.
- Apply the same letter mapping throughout one message.
- Keep spaces and selected punctuation unchanged.
- Length 32–300 characters, counting spaces and punctuation.
- Allowed characters: A–Z, space, and `. , ; : ! ? ' -`.
- The cipher family is fixed by the task definition. The model receives ciphertext only with the fixed prefix, not the key.

### Conditional Vigenère condition

- Letter numbering A=0 through Z=25.
- Encryption: `c_j = (x_j + k_(j mod p)) mod 26` for letter positions.
- Period `p` in `{3, 4, 5, 6}`.
- Key position advances on letters only; every message begins at offset zero.
- Exclude keys whose effective repeating period is shorter than the declared period.
- Deduplicate by effective key sequence and keep separate split-specific pools.
- Joint training includes both substitution and Vigenère examples.
- At inference, withhold the per-example family label, period, and key.

Monolingual means one plaintext language. It does not mean the key or family label is known. Conversely, withholding a key does not make the cipher-family assumptions disappear.

### Outside committed scope

Modern encryption, multilingual training, OCR, damaged-text recovery, homophonic or transposition ciphers, removed word spaces, arbitrary Vigenère periods/offsets, calibrated confidence, generated explanations, accounts, a production website, and unrestricted ciphertext identification. These require separate scope decisions and evidence.

## 8. Data source, quantities, and record schema

### Proposed source

`Salesforce/wikitext`, configuration `wikitext-103-raw-v1`. The existing proposal identifies it as English raw text with provided training/validation/test partitions. It records CC BY-SA 3.0 and GFDL licensing from the dataset card. Preserve provenance and attribution; verify applicable terms and exact dataset revision before acquisition or release. This reference does not independently recheck external licensing or availability.

The raw variant avoids the non-raw variant's vocabulary-restricted unknown-token substitutions. Rows must not be assumed to be independent articles.

### Planned quantities, not collected statistics

| Split | Unique plaintexts | Substitution pairs | Optional Vigenère pairs | Unique keys per family |
| --- | ---: | ---: | ---: | ---: |
| Training | 20,000 | 20,000 | 20,000 | 4,000 |
| Validation | 2,000 | 2,000 | 2,000 | 400 |
| Test | 2,000 | 2,000 | 2,000 | 400 |
| Total | 24,000 | 24,000 | 24,000 | 4,800 |

Each plaintext receives one substitution encryption, plus one Vigenère encryption only for the extension. Target assignment gives five examples per key within each split and family. Key pools are disjoint across splits.

The core has 20,000 training pairs. E3 has 40,000 joint training pairs. If all partitions of both families are generated, there are 48,000 pairs across 24,000 underlying plaintexts. That last total is arithmetic from the plan, not a measured dataset size. Repeating epochs does not create new unique examples.

The four length bins are **32–63**, **64–127**, **128–255**, and **256–300** characters. Target 5,000 training plaintexts and 500 validation/test plaintexts per bin. For the extension, balance Vigenère periods 3–6 and randomize their assignment across length bins.

If filtering and article grouping leave too few eligible passages, reduce and report the relevant counts. Never fill a shortfall by duplicating held-out passages or leaking text across partitions.

### Record schema

| Field | Meaning | Model use |
| --- | --- | --- |
| `sample_id` | Unique example identifier | Metadata only |
| `source_id`, source offsets | Article identity and passage location | Metadata only |
| `ciphertext` | Normalized encrypted string | Input after the fixed prefix |
| `plaintext` | Verified original string | Training target or evaluator reference |
| `cipher_family` | Substitution or Vigenère | Metadata only |
| `key_id`, generation seed | Reproducibility identifiers; key material kept separately | Metadata only |
| `period` | Vigenère period, otherwise null | Metadata only |
| `length`, `length_bin` | Character count and analysis group | Metadata only |
| `split` | Training, validation, or test | Metadata only |
| Normalization version | Exact preparation rules used | Metadata only |

The model's sequence representation comes from ciphertext bytes. There are no demographic/tabular predictors and no need for manual plaintext labels: the generator retains the original text.

## 9. Data preparation and leakage prevention

1. Load and version the selected raw corpus, retaining its source partitions.
2. Reconstruct article boundaries and retain article IDs and offsets.
3. Remove markup/headings, normalize supported quotation and dash forms, standardize whitespace, and uppercase.
4. Reject passages still containing unsupported letters, digits, or symbols. Do not silently transliterate them.
5. Form nonoverlapping segments ending at word boundaries and obeying the length limits.
6. Screen exact normalized duplicates before encryption.
7. Check cross-partition article overlap by title and content.
8. Screen near-duplicate passages. The proposed method uses token five-gram Jaccard overlap with threshold 0.8 plus containment checks for shorter passages. Audit and freeze this choice on training/validation data.
9. Resolve cross-partition conflicts, removing from the development side where feasible. Log exclusions before model evaluation.
10. Generate disjoint training, validation, and test key pools with reproducible seeds.
11. Encrypt, retain metadata separately, and verify plaintext recovery through cipher round-trip tests.
12. Save manifests, counts, source attribution, normalization rules, rejected-record counts, and audit evidence.

Two separate forms of leakage matter: reuse of source text and reuse of encryption keys. New keys on duplicated passages do not establish held-out-text recovery. New passages under previously seen keys do not establish unseen-key recovery.

Validation selects settings and checkpoints. Test data is for final evaluation, not subsequent rank, model, threshold, or decoding changes. Local split hygiene cannot establish that WikiText passages were absent from ByT5's pretraining corpus.

## 10. Model and fine-tuning configuration

### Proposed primary model

`google/byt5-small`, a pretrained byte-level encoder–decoder. The proposal records Apache-2.0 from its model card; verify the exact checkpoint and terms before use. It is not an instruction-tuned chat model. Its unadapted behavior is a control, not an assumed competent decipherment system.

Input is exactly `decipher: <ciphertext>`. Target is plaintext only. For the declared ASCII scope, byte handling avoids dependence on subword boundaries; exact tokenizer/decoder round trips must still pass the pilot.

### LoRA adaptation

Freeze the original model weights. Attach LoRA to attention query/value projections in the encoder and decoder, including decoder cross-attention where applicable. Verify actual module names, trainable parameter counts, gradients, adapter save/reload, and byte handling in the installed model rather than assuming compatibility.

| Setting | Initial proposed value |
| --- | --- |
| Ranks | 8 and 16 |
| Alpha | Twice the rank: 16 or 32 |
| Dropout | 0.05 |
| Objective | Teacher-forced target cross-entropy, ignoring padding |
| Optimizer | AdamW |
| Learning rate | 0.0002 |
| Weight decay | 0.01 |
| Maximum epochs | 3 |
| Maximum gradient norm | 1.0 |
| Microbatch / accumulation | 2 / 8 |
| Effective single-device batch | 16 |
| Precision | BF16 where supported; otherwise validated FP32 |
| Input limit | Up to 320 byte tokens including prefix/special tokens; verify counting |
| Generation limit | 320 tokens; flag cap hits |
| Validation | Each epoch |
| Checkpoint rule | Lowest validation CER; higher exact recovery breaks ties |
| Rank-screen seed | 17 |
| Additional selected-rank seeds | 29 and 43 |
| Decoding | Greedy, one beam, no sampling, no reference-guided correction |

These are initial settings, not demonstrated optima. If the pilot is unstable, consider at most learning rates 0.0001 and 0.0002. Do not assume FP16 stability. Freeze the chosen settings before opening test results.

LoRA reduces trainable parameters, but activation memory and full-model computation still matter. QLoRA or other quantization is not an assumed part of the design.

## 11. Experiments and baselines

| Experiment | Training and test condition | Comparison | Evidence |
| --- | --- | --- | --- |
| E1 / RQ1 | Selected substitution adapter on new source text and disjoint substitution keys | Same checkpoint without adapter; conventional substitution solver | Exact recovery and CER |
| E2 / RQ2 | Rank 8 versus 16 at seed 17; four length bins; repeat selected rank at seeds 29 and 43 | Matched rank runs and repeated selected setting | Recovery, CER, validity, memory, training time |
| E3 / RQ3, conditional | New adapter from the same base, trained on equal substitution/Vigenère pairs; held-out text and keys for each trained family | Unadapted model and family-blind conventional selector | Per-family, per-length, and per-period errors and cost |

The core requires **four training runs**: two ranks with seed 17, plus two additional runs of the selected rank. The selected rank therefore has three seeds in total. E3 adds one optional run and is exploratory because it uses one seed.

Controls include identical source splits, test examples, normalization, fixed task prefix, base checkpoint, and generation settings. Rank comparisons use the same training pairs, seed, batch, and maximum exposures. Do not interpret the joint model's extra training data as a controlled causal test of cross-family transfer.

### Unadapted control

Use the same base checkpoint, prefix, and decoding settings without LoRA weights. Its failure does not demonstrate failure of every pretrained model, and its comparison with an adapted model does not isolate the causal value of pretraining.

### Conventional substitution baseline

Build an auditable character four-gram scoring solver with random-restart key-swap hill climbing. Estimate smoothed four-gram log probabilities from training plaintext only. Begin with 20 restarts and 10,000 proposed swaps per restart. Tune the search budget on validation only, then freeze it. This is a project baseline, not a claimed reproduction of a published implementation.

### Optional Vigenère baseline and family-blind selector

Enumerate allowed periods, estimate column shifts using training-text letter frequencies, and refine candidates with the same four-gram score. The family-blind wrapper runs both family solvers and chooses the best candidate under a common length-normalized score. Calibrate only on validation. Never choose a solver using the true test-family metadata. If family-informed comparisons are also reported, label their additional information explicitly.

### ALICE comparison

Published ALICE results are context, not entries in a shared WikiText leaderboard. A direct test is optional and requires usable code/checkpoints, compatible preprocessing, identical evaluation inputs and metrics, and disclosure of training-data differences. ALICE is not a Vigenère baseline. Its linked repository has not been re-inspected as part of compiling this reference.

## 12. Evaluation and error analysis

Let `y_i` be reference plaintext, `h_i` the decoded prediction, and `N` the number of examples.

| Measure | Definition and reporting rule |
| --- | --- |
| Exact recovery | `100 * count(h_i == y_i) / N`; example-weighted |
| Character error rate (CER) | `100 * sum(Levenshtein(h_i, y_i)) / sum(len(y_i))`; character-weighted; includes substitutions, insertions, and deletions |
| Secondary position-wise SER | Fraction of mismatched positions for equal-length outputs; also report subset size and unequal-length rate |
| Substitution validity | Share of all substitution outputs with correct length, unchanged nonletters, A–Z at letter positions, and a consistent, injective observed letter mapping |
| Length/format failure | Share with wrong length, invalid symbols, or extra output text |
| Resource measures | Trainable/total parameters, peak device memory, actual device-hours, and latency with device and batch size stated |

CER can exceed 100%. Bijection checks apply to substitution, not indiscriminately to Vigenère. A structurally valid answer can still be the wrong original message. Observed-letter validity does not guarantee recovery of the full unseen alphabet mapping.

### Output-handling rules

- Remove transport padding and terminal control tokens only.
- Do not repair words, trim characters to match a reference, remove explanations, or uppercase a prediction to hide errors.
- Log unexpected special tokens and malformed byte sequences and represent them as errors rather than silently discarding them.
- Score generation-cap outputs as produced and flag them.
- Include spaces and punctuation in primary CER and exact recovery.
- Also report letters-only CER to expose benefits from copying unchanged separators.
- Do not substitute equal-length SER for all-example CER or compare it unqualified with ALICE's metric.
- Do not use semantic similarity, BLEU, or perceived fluency as the primary evidence of decipherment.

### Analysis and uncertainty

Report results for the four predefined length bins and for each family where relevant. For Vigenère, also report by period. Report core seed-level measurements and their mean/range.

The proposal includes a 1,000-resample paired bootstrap over source articles, keeping transformed versions of a passage together. This addresses source-sampling uncertainty, not every dependency from reused keys; report key-level errors separately.

Inspect a predeclared sample of 20 errors per populated family/length cell, or all errors when fewer exist. Categories include incomplete recovery, repeated-letter inconsistency, extra/missing characters, copied ciphertext, and plausible but incorrect words. Test-error inspection supports explanation, not another tuning cycle.

## 13. System workflow and features

### Training and evaluation flow

```text
Plaintext corpus
  -> normalization, article grouping, deduplication and split audit
  -> split-specific cipher generation using disjoint key pools
  -> ciphertext / plaintext pairs + separately stored metadata
  -> frozen ByT5 backbone with trainable LoRA parameters
  -> validation selects rank/checkpoint and freezes settings
  -> held-out predictions from adapted, unadapted and baseline systems
  -> common scorer compares against separately retained references
  -> error analysis, cost measurements, report and demonstration
```

Keys enter the generator and controlled metadata only. Plaintext supplies supervised loss during training and a reference during evaluation. Neither enters the deployed inference path. No database or remote API is required for the proposed local demo.

![Existing SHERLOCK training, evaluation and inference diagram](../Proposal/assets/sherlock/research_workflow.png)

*Existing conceptual diagram from the proposal. It describes the plan, not an implemented pipeline.*

### Planned capabilities

| Capability | Intended use |
| --- | --- |
| Ciphertext inference | Recover a candidate for an in-scope input without its key |
| Synthetic-pair generation | Produce repeatable research data and audit metadata |
| Adapter experiments | Train/load configured adapters and retain resource logs |
| Batch evaluation | Compare systems on the same held-out examples |
| Error inspection | Show reference/prediction differences and mapping failures to evaluators |
| Minimal local demo | Demonstrate the model through a command-line tool or notebook |
| Mixed-family study | Optional joint substitution/Vigenère experiment |

No endpoint, command, source module, trained adapter, or working demonstration should be claimed to exist until it has actually been created and checked.

## 14. Technology stack

| Role | Proposed tools | Purpose |
| --- | --- | --- |
| Text and cipher processing | Python, standard library, NumPy | Cleaning, seeded sampling, encryption and correctness checks |
| Corpus access | Hugging Face Datasets | Load the selected WikiText configuration |
| Storage | JSONL or Parquet | Explicit records, provenance and split manifests |
| Model | `google/byt5-small` | Pretrained byte-level encoder–decoder |
| Training | PyTorch, Transformers, PEFT | Model execution, LoRA and checkpoints |
| Evaluation | Python edit-distance/mapping checks, pandas | Metrics and comparison tables |
| Conventional solvers | Project Python implementation | Transparent substitution and optional Vigenère baselines |
| Research plots | Matplotlib | Error-by-length and cost figures |
| Demo | Command line or Jupyter notebook | Small local interface |
| Reproducibility | Git, configurations, pytest, local logs | Traceable changes, experiments and meaningful tests |
| Compute | Academic GPU, local CPU preparation | Budgeted experiments after feasibility measurement |

Exact dependency versions and checkpoint revisions remain to be pinned after the pilot. There is no committed web backend, user-account system, production hosting, or mandatory quantization layer.

## 15. Compute feasibility and fallback plan

The provisional envelope is **one GPU with about 16 GB memory** and a **48 GPU-hour planning cap** for pilot, core training, and evaluation. Hardware access is unconfirmed. These figures are a planning budget, not a prediction of runtime or a guarantee that the primary configuration fits.

Run a **200-update pilot** at the intended maximum input length. Measure memory and throughput, including the cost of autoregressive evaluation. By the week-4 feasibility gate, require:

- Exact supported-character byte round trips.
- Finite loss and gradients.
- Correct adapter save/reload behavior.
- Verified trainable modules and parameter accounting.
- A measured estimate showing the planned runs can fit the remaining resources and schedule.

If resources are insufficient:

1. Reduce microbatch size and use validated gradient checkpointing.
2. Drop E3 before compromising the core study.
3. Reduce training to a nested 5,000-plaintext subset while retaining held-out tests.
4. If ByT5 is still impractical, consider `google-t5/t5-small`, subject to exact tokenizer round-trip checks.

A T5-small fallback changes the byte-level research framing. Document the change before final testing and never report it as a ByT5 experiment. No paid hardware, cloud purchase, or external deployment is assumed.

## 16. Timeline and milestones

The schedule uses **12 relative weeks**. The actual start date and course deadline remain unknown; do not map these weeks onto October 25 or any invented calendar date.

| Work package | Planned weeks |
| --- | --- |
| Literature and initial protocol | 1–2 |
| Corpus preparation, keys and split audit | 2–4 |
| Baselines and scoring checks | 3–4 |
| Compute pilot and feasibility gate | 3–4 |
| Core rank screen and repeated runs | 5–7 |
| Optional mixed-family extension | 7–8 |
| Held-out evaluation | 8–9 |
| Error analysis and limitations | 9–10 |
| Integration and local demo | 4–10 |
| Writing and reproducibility | 2–11 |
| Final review and presentation | 10–12 |

![Existing provisional twelve-week Gantt chart](../Proposal/assets/sherlock/gantt_chart.png)

| Milestone | Target | Evidence |
| --- | --- | --- |
| M1 | End of week 2 | Scope, research questions, cipher conventions and protocol fixed |
| M2 | End of week 4 | Audited data, baselines and measured feasibility decision |
| M3 | End of week 7 | Core adapters selected and settings frozen before test scoring |
| M4 | End of week 9 | Fixed test predictions and metrics complete |
| M5 | End of week 11 | Analysis, report and reproducibility materials reviewed |
| M6 | End of week 12 | Demo, presentation and final revisions ready |

Full training depends on M2. The pilot is separate from full core training. The optional extension must not delay the core report. Reporting and interpretation continue after test predictions are fixed.

## 17. Current individual responsibilities

These assignments follow physical slide 32 and its notes in the V2 deck. Each member has **four tasks**. Equal task count does not imply equal technical difficulty or equal hours. Sazim leads advanced implementation and provides technical review. Epshita owns guided data/testing work; Salman owns structured literature and documentation work. Record actual contributions rather than assuming an assignment proves completed work.

### Sazim Rahman Siam

| Task | Responsibility in simple terms | Deliverable | Planned period |
| --- | --- | --- | --- |
| 1 | Design the experiments and build the cipher scripts. Define the protocol, transformations, key generation and difficult leakage checks. | Experiment plan and verified cipher/data-generation code | Weeks 1–4; interpretation/review in 9–11 |
| 2 | Set up ByT5 and train its LoRA adapters. Run the pilot, configure training, compare ranks and save validation-selected checkpoints. | Feasibility record, trained adapters and run logs | Pilot 3–4; core training 5–7; optional extension 7–8 |
| 3 | Build scoring code and check that tests are correct. Implement/set up the conventional baselines, metrics and validity tests; review difficult errors. | Baseline/scoring code and correctness evidence | Setup 3–4; evaluation review 8–10 |
| 4 | Connect the model to a working local demo. Handle adapter loading, reproducible execution, dependency locking and integration checks. | Runnable repository and local demonstration | Weeks 4–10; final review 10–12 |

### Afrin Haiat Epshita

| Task | Responsibility in simple terms | Deliverable | Planned period |
| --- | --- | --- | --- |
| 1 | Prepare text files using the agreed cleaning steps. Follow the documented rules and keep article/source details. | Prepared data files | Weeks 2–4 |
| 2 | Run data scripts and check sample records. Verify examples, keep manifests and report problems for technical review. | Sample checks and data audit records | Weeks 2–4; audit support in 8 |
| 3 | Run baseline and model tests with fixed settings. Use the reviewed commands, retain raw predictions and do not retune on test results. | Recorded test outputs | Setup support 3–4; held-out runs 8–9 |
| 4 | Organize scores and group common prediction errors. Prepare tables and categorize failures using the agreed definitions. | Results and error-summary tables | Weeks 8–10 |

### Salman Talukder

| Task | Responsibility in simple terms | Deliverable | Planned period |
| --- | --- | --- | --- |
| 1 | Summarize papers using an agreed review template. Record what each paper tested, its findings and limitations, with citations. | Cited paper summaries | Weeks 1–2; update during interpretation in 9–11 |
| 2 | Maintain the task tracker and contribution log. Track owners, progress, evidence and unresolved items. | Progress and contribution records | Weeks 2–12 |
| 3 | Format results, check citations and assemble the report. Combine reviewed material from the technical owners without inventing or altering findings. | Final report | Weeks 2–11; final review 10–12 |
| 4 | Prepare slides and rehearse the demo presentation. Organize approved figures and explanations and coordinate practice. | Presentation and rehearsal | Weeks 10–12 |

The detailed periods above reconcile the existing Gantt chart and V2 handoff notes; they are planning allocations, not proof of actual effort. All six original work packages remain covered: research, data, modeling, evaluation, integration, and documentation.

Sazim and Epshita supply and review the technical content for their components. Salman assembles that content and checks its presentation. Each person should be able to explain their own work. Team review at M1 can adjust workload without disguising who performed it.

## 18. Deliverables and completion evidence

| Deliverable | Evidence needed before calling it complete |
| --- | --- |
| Research protocol | Frozen questions, scope, configurations, controls and evaluation rules |
| Data pipeline | Versioned source manifest, preparation rules, cipher code, counts and split/key audits |
| Baselines | Reproducible unadapted predictions and validated conventional solver/scorer |
| Adapted models | Saved LoRA weights, exact base revision, configurations, seeds and reload check |
| Experimental results | All core conditions evaluated on the same fixed held-out inputs, with raw outputs retained |
| Error/cost analysis | Per-condition metrics, failure categories, seed variation and measured resource use |
| Report | Evidence-based conclusions, related work, limitations, references and actual contributions |
| Local demo | Reproducible in-scope inference with clear limitations |
| Presentation | Required proposal/research coverage and accurate illustrations of the work |

Record repository commits, dependency versions, checkpoint revisions, source manifests, seeds/key pools, preprocessing rules, configurations, training logs, resource measurements and predictions. Meaningful correctness tests cover cipher round trips, key-pool disjointness, source leakage, tokenizer round trips, adapter reload, and scorer insertion/deletion behavior.

Success means a credible answer to the research questions. It does not require beating ALICE or reaching a promised accuracy. No measured result should be inserted until backed by an actual run artifact.

## 19. Proposal and presentation requirements

This document is a project reference, not a replacement proposal or an instruction to regenerate it automatically. When proposal generation is requested, follow the full [guideline](../Proposal/PROJECT_PROPOSAL_GUIDELINE.md).

### Instructor's seven requirements

1. A bullet-point project brief, problem statement and expected outcome, supported by images.
2. Methodology, feature list and dataset details.
3. A diagram explaining the project.
4. Technology stack.
5. Gantt chart explaining the timeline.
6. Work distribution.
7. Target market or intended beneficiaries.

### Required proposal organization from the existing guideline

1. Title and team information.
2. Project brief.
3. Problem statement, motivation and expected outcome.
4. Target market.
5. Related work and project positioning.
6. Methodology.
7. Feature list and scope.
8. Dataset details.
9. Diagram explaining the project.
10. Technology stack.
11. Timeline and Gantt chart.
12. Work distribution.
13. References.

The instructor did not supply a fixed word/page/slide limit, exact output format, citation style or detailed marking rubric. The guideline defaults to Markdown, all 13 sections, and consistent numbered IEEE-style references. Those are workflow defaults, not invented instructor rules.

The two sample proposal PDFs provide structure only. Their ideas, datasets, technologies and timelines are not SHERLOCK requirements.

### Existing presentation and visual decisions

- The latest deck contains 34 slides. Slides 2–6 introduce keyword substitution and use full alphabet mappings and a three-word sentence.
- Slides 7–9 introduce SHERLOCK and its learning process.
- Slide 10 contains the team and course details; student-ID cells remain blank.
- Slide 32 contains the current four-task assignments, Sazim first.
- Slides 33–34 contain references. Physical slide indices differ from some visible footer labels because introductory slides were inserted.
- The approved redesign uses Aptos typography, navy and teal, light backgrounds, restrained gold emphasis, editable tables and diagrams, and varied layouts.
- The existing logo is a flat navy/teal magnifying glass containing an S. Reuse the original asset when appropriate; it is branding, not an architectural diagram.
- The introductory use-case slide covers cryptanalysis, academic study, historical linguistics, historical military intelligence and scouting. Do not add modern-encryption capability claims.
- Preserve content when a task requests visual-only changes. Inspect rendered slides after presentation edits.

The problem illustration, workflow diagram and Gantt chart have different purposes. Keep them distinct, caption conceptual illustrations clearly, and ensure keys/references do not enter the inference path. Do not substitute a decorative image for an explanatory system diagram.

## 20. Limitations, unresolved decisions, and future maintenance

### Research limitations to retain

Short ciphertext may have multiple plausible originals. Retained spaces and punctuation supply substantial information. English Wikipedia is a narrow domain. Training key diversity and length coverage are finite. Local held-out splits cannot rule out overlap with pretrained-model data. Valid mappings can still be wrong. The optional joint model uses extra data and one seed. The planned study does not establish historical, multilingual, unseen-family, or modern-encryption performance.

### Decisions still requiring evidence or confirmation

- Student IDs, formal submission date, actual course start/deadline and available project weeks.
- Actual GPU model, memory, access conditions and usable training hours.
- Exact base-model revision, compatible dependency versions and adapter target modules.
- Dataset revision, applicable release/attribution requirements and available post-filter counts.
- Audited article reconstruction, duplicate thresholds and normalization implementation.
- Exact tokenizer byte counts, special-token handling and output-failure representation.
- Pilot memory/time, precision stability and whether the resource envelope is feasible.
- Final learning rate and rank selected through validation.
- Whether E3 proceeds, or reduced data/fallback model is needed.
- Whether a fair direct ALICE run is possible.
- Actual metrics, failures, costs and final conclusions.

### Rules for future work

1. Read this reference and the authoritative guideline before making project-level decisions.
2. Treat the current model/data/settings as a proposed baseline until the pilot and protocol freeze establish them.
3. Use the confirmed team details and latest task assignments instead of older placeholders.
4. Keep ciphertext-only inference separate from generation and scoring metadata.
5. Preserve source and key splits. Do not tune on the test set or silently repair predictions.
6. Recheck external documentation when implementing, downloading or making new literature claims. Links retained here are not evidence of a fresh external verification.
7. Update this reference when a decision changes, recording the date, rationale and supporting artifact. Mark each update as planned, implemented or measured.
8. Keep reports, deck, dataset figures, schedule and responsibilities consistent when those artifacts are explicitly updated.
9. Reading this file is not an instruction to train, purchase compute, publish, submit, or regenerate a proposal. Perform only the work actually requested.
10. Do not expand the project because an earlier brainstorm mentioned a possible direction. Confidence estimation, explanations, multilingual work and extra cipher families remain outside the committed core unless deliberately added.

### Current reconciliation record

| Source discrepancy | Resolution in this reference |
| --- | --- |
| Written proposal and guideline say team details are unknown | Use the user's later details and V2 slide 10 |
| Original work table has six unassigned role rows | Use V2 slide 32: three people, four tasks each |
| Earlier team-assigned revision has two work packages per member | Superseded by V2's simpler twelve-task breakdown |
| Root-level PPTX has 26 slides and older placeholders | Historical artifact; use the 34-slide V2 deck for current presentation context |
| Research settings appear in an approved presentation | They remain proposed, not pilot-validated facts or completed experiments |
| Today's date is later than document creation | Do not infer actual research progress or convert relative weeks into calendar dates |

## 21. Local file map

Paths are relative to this reference unless shown as a workspace tree.

```text
CSE299/
├── SherlockLM/
│   └── README.md                         # This project reference
├── Proposal/
│   ├── PROJECT_PROPOSAL_GUIDELINE.md
│   ├── SHERLOCK_PROJECT_PROPOSAL.md
│   ├── SHERLOCK_PROJECT_PROPOSAL_FINAL.pdf
│   ├── SHERLOCK_PROJECT_PROPOSAL_TEAM_ASSIGNED_V2.pptx
│   ├── ALICE_An_Interpretable_Neural_Architecture_for_Gen.pdf
│   ├── SHERLOCK_DATASET_COMPARISON.pptx
│   ├── examples/
│   └── assets/sherlock/
├── docs/
├── slides/
├── update/
└── README.md
```

Useful links:

- [Proposal guideline](../Proposal/PROJECT_PROPOSAL_GUIDELINE.md)
- [Detailed written proposal](../Proposal/SHERLOCK_PROJECT_PROPOSAL.md)
- [Current presentation with revised assignments](../Proposal/SHERLOCK_PROJECT_PROPOSAL_TEAM_ASSIGNED_V2.pptx)
- [Local ALICE paper](../Proposal/ALICE_An_Interpretable_Neural_Architecture_for_Gen.pdf)
- [Problem illustration](../Proposal/assets/sherlock/problem_overview.png)
- [Workflow diagram](../Proposal/assets/sherlock/research_workflow.png)
- [Provisional Gantt chart](../Proposal/assets/sherlock/gantt_chart.png)
- [SHERLOCK logo](../Proposal/assets/sherlock/sherlock_logo.png)

The sample PDFs are organizational references only. Earlier decks are retained history, not additional technical commitments. `SherlockLM/` currently contains documentation, not an implemented model package.

## 22. Research references

The bibliography below is carried forward from the written proposal. The local ALICE PDF was directly reviewed for this reference. The other external papers/model/data/tool pages were not independently re-opened during this consolidation. Their descriptions here reflect the existing proposal, and its October 9, 2026 access dates must not be presented as new October 25 checks.

1. J. Shen and L. M. Smith, *ALICE: An Interpretable Neural Architecture for Generalization in Substitution Ciphers*, arXiv:2509.07282v1, September 2025, supplied preprint. [Paper record](https://arxiv.org/abs/2509.07282v1). Primary local source: [PDF](../Proposal/ALICE_An_Interpretable_Neural_Architecture_for_Gen.pdf).
2. N. Aldarrab and J. May, *Can Sequence-to-Sequence Models Crack Substitution Ciphers?*, ACL-IJCNLP, 2021, pp. 7226–7235. [Paper](https://aclanthology.org/2021.acl-long.561/).
3. N. Kambhatla, L. Born, and A. Sarkar, *Decipherment as Regression: Solving Historical Substitution Ciphers by Learning Symbol Recurrence Relations*, Findings of EACL, 2023, pp. 2136–2152. [Paper](https://aclanthology.org/2023.findings-eacl.160/).
4. Ş. T. Kocabay and K. Demirbaş, *Cryptanalysis of Monoalphabetical Substitution Ciphers with Transformer Architectures*, Preprints.org, version 2, June 24, 2025. The proposal treats this version as not peer reviewed. [Version DOI](https://doi.org/10.20944/preprints202505.0535.v2).
5. L. Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*, TACL 10, 2022, pp. 291–306. [Paper](https://aclanthology.org/2022.tacl-1.17/).
6. E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685, 2021. [Paper](https://arxiv.org/abs/2106.09685).
7. Google, *ByT5-small model card*. [Model card](https://huggingface.co/google/byt5-small).
8. Hugging Face, *PEFT Quicktour*. [Documentation](https://huggingface.co/docs/peft/en/quicktour).
9. Salesforce, *WikiText dataset card*. [Dataset](https://huggingface.co/datasets/Salesforce/wikitext).
10. Hugging Face, *ByT5: Transformers documentation*. [Documentation](https://huggingface.co/docs/transformers/en/model_doc/byt5).
11. Google T5, *T5-small model card*. [Fallback model](https://huggingface.co/google-t5/t5-small).

## 23. Glossary

| Term | Meaning in this project |
| --- | --- |
| Adapter | Small trainable additions to a frozen pretrained model |
| LoRA | Low-rank adaptation of selected weight matrices |
| Rank | Size of the low-rank update; the planned comparison is 8 versus 16 |
| Backbone | Original pretrained ByT5 parameters, frozen during adaptation |
| Byte-level | Text represented through bytes rather than a subword vocabulary |
| Teacher forcing | Training the decoder against the known target sequence |
| Greedy decoding | Choosing the highest-scoring next token without sampling |
| Unseen key | An encryption key excluded from the training pool |
| Held-out text | Source text excluded from training and protected from overlap |
| Family-blind | No per-example cipher-family label supplied at inference |
| Bijection | A one-to-one alphabet mapping |
| Mapping validity | Structural consistency/injectivity of an observed substitution mapping, not proof of correct plaintext |
| CER | Edit-distance character error rate, allowing insertions/deletions as well as substitutions |
| SER | Position-wise symbol error rate under an explicitly stated alignment and denominator |
| Exact recovery | The entire prediction matches the reference |
| Pilot | A small measured feasibility run before full experiments |
| Checkpoint | Saved model/adapter state selected through validation |
| Manifest | A versioned record of data provenance, preparation and partition assignments |
| Leakage | Information overlap that undermines a claimed held-out evaluation |

