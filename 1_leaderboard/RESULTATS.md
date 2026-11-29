# Architecture, Validation, and Rationale

> The present code is developed during a contest called "HI!CKATHON" organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

## 1. What the Data Tells Us, and What We Infer From It

* **The target is a word-weighted average of chunk scores** (`*_chunks_weighted_mean`): a speech is split into
text chunks, each chunk is scored, and the speech receives the word-weighted average. The pipeline
therefore splits the text in the same way (sentences grouped into chunks of at most 120 words), and one of the
network families (C) reproduces this exact structure.
* **There are no labels**, but there are 214 metrics per speech, grouped into families that describe the same
constructs from multiple angles (valence and activation lexicons, framings, expressive punctuation, negation,
technical register), in the original language and on the English translation. Hence **multi-view latent targets**:
each construct is summarized by the common factor of its metrics, with signs set by meaning.
* **Valence.** A few strongly negative words are enough to darken a passage: the negative tail of the lexicon
(10th percentile, minimum, share of words below 0.4) carries more weight than the mean. Negation reverses
polarity ("not good"): a derived metric removes their deviation from neutrality for words within the scope
of a negation. Questions and negations signal challenge and disagreement (−); on the chamber floor, exclamation
is primarily approving ("Très bien !", "Bravo !") (+); thanks are positive.
* **Arousal.** Exclamatory register (interjections, indignation, applause) is the primary sign of activation;
to this are added emotional extremity (at least one strongly charged word) and lexical activation. Technical
register (long words, numbers, references) is calm.
* **Very short speeches.** Over just a few words, lexical metrics are very noisy: for valence, their weight in
the fusion is multiplied by n_words / (n_words + 5), and we rely more heavily on the networks, which have
seen thousands of similar phrases.
* **Lexical metrics only see isolated words**, often on the translation: they miss phrases specific to
parliamentary speech (floor formulas, interjections of opposite sign, irony). Hence the networks, which
read the original text, and the text rules written by reading the speeches (Section 3).

## 2. Architecture

**Latent targets** (`config.GROUPS`, `config.LATENT_WEIGHTS`, learned on the train set by `latent.py`):

| Target | Views (weights) |
| --- | --- |
| Valence | negative tail of the lexicon (1) · lexical valence (0.5) · exclamation (0.5) · questioning (−0.5) · negation (−0.75) · thanks (0.5) |
| Arousal | exclamation (1) · lexical activation (0.3) · technical register (−0.3) · lexical valence (0.1) · emotional extremity (0.4) |

Each view = 1st principal component of its metrics (signs set by meaning, loadings learned on the train set).
The standardized latent target then receives eight of the text rules (praise, approval, contestation, tribute,
regret, optimism, contracted negation, exclamation in long speeches; `config.LATENT_RULES`), and procedural
formulas are shifted toward a neutral tone there: the networks thus learn to generalize these categories beyond
word lists. **Cross-view**: linear regression, learned on the train set, from the 50 provided `glove_mean_*`
dimensions to each latent target.

**Networks** (original text alone, random weights, 4 epochs, AdamW, Gaussian loss + 214 auxiliary tasks,
two seeds per family, averaged):

| Family | Architecture | Parameters | Duration (1 epoch, 870k speeches) |
| --- | --- | --- | --- |
| A | words + bigrams + hashed trigrams ($2^{20}$) + subwords (character n-grams 3–5) → MLP | 141M (mostly hash tables) | 3.5 min Mac M5 · 1.7 min T4 |
| B | words + character CNN → convolutions 1/2/3/5 (4 × 256 filters) → max + mean → MLP | 14M | 6 min Mac M5 |
| C | 120-word chunks → bidirectional GRU + attention → score per chunk → word-weighted average | 111M (mostly subword table) | GPU T4 |

**Fusion** (`config.FUSION`, `fuse.py`):

* valence: direct latent target (1, weighted by coverage n_words / (n_words + 5)), cross-view (1), networks
A, B, C (1 each); arousal: latent target (0.5), cross-view (1), networks A, B, C (1 each);
* then the text rules, each with a weight specific to each target (Section 3);
Weighting by the uncertainty predicted by the networks is disabled: predicted variance mainly reflects the
noise of the latent target, not network error.

## 3. Text Rules (`rules.py`)

45 regular expression families, in French and English, and 3 punctuation metrics (share of interrogative,
exclamatory, and long-speech exclamatory sentences). Each describes a phenomenon spotted by reading the
speeches that lexical metrics handle poorly. For each speech, the rule equals $\log(1 + 1000 \cdot \text{occurrences} / \text{words})$;
it is standardized and added to the fused score with a weight specific to each target (`config.FUSION["rules"]`).
Categories already present in the latent target receive a corrective weight in fusion (they are already
carried by the target and by the networks trained on it): only the overall direction is shown below.

| Category | Rules | Examples | Valence | Arousal |
| --- | --- | --- | --- | --- |
| Praise, tribute, courtesy | `praise`, `praise_strong`, `tribute`, `distinguished`, `happy`, `appreciate` | "I thank my hon. Friend", "congratulate", "I rise today to honor…", "the distinguished gentleman", "I am happy to yield" | + | + |
| Formal thanks, closing "merci" | `thank_formal`, `merci` | "je vous remercie", "welcome", "Merci, monsieur le député" | less positive than praise | ≈ |
| Approvals, acquiescence | `approval`, `approval2`, `agree`, `interj` | "Très bien !", "Bravo !", "Exactement !", "Bonne question !", "Ah !" | + | + |
| Contestations, denials, challenges | `dispute`, `dispute2`, `fr_accuse` | "C'est faux !", "Mais non !", "I object", "vous n'avez pas…" | − | + |
| Courteous floor formulas | `proc_pos`, `fav`, `conclude`, `motion_ok`, `vote_roll`, `vote_result`, `passons` | "la parole est à…", "I yield 2 minutes to…", "avis favorable", "veuillez conclure", "résultat du scrutin" | + | ≈ |
| Hostile floor interventions | `proc_neg`, `give_way`, `unfav`, `terse_proc` | "Will the Minister give way?", "indicated dissent", "avis défavorable", "Défendu !" | − | + |
| Withdrawals and floor incidents | `withdraw`, `suspend` | "Je le retire", "rappel au règlement", "la séance est suspendue" | − | slightly − |
| One-word replies, oral questions | `yes_reply`, `uk_oral` | "Oui, monsieur le président.", "To ask the Secretary of State if he will make a statement" | − | − |
| Concern, fear, tragedies | `concern`, `concern2`, `afraid`, `harm`, `regret`, `heureusement` | "unacceptable", "devastating", "I am afraid", "killed", "malheureusement", "Heureusement !" (ironic) | − | + |
| Optimism, introducing a bill | `optimism`, `fr_legis` | "I look forward", "ce projet de loi vise à…", "permet", "dispositif" | + | ≈ |
| Grievances and partisan polemics | `constit`, `us_partisan` | "my constituents", "Republicans", "the American people" | − | + |
| Contracted negation | `nt_neg` | "don't", "cannot" | − | ≈ |
| Expressive punctuation | `question`, `excl_all`, `excl_long` | share of interrogative and exclamatory sentences | − for questions; exclamation, already positive in the latent target, is moderated here | + |
| Legal drafting, written French | `legal_tech`, `fr_function` | "l'article L. 123 est ainsi rédigé", "insérer les mots", "alinéa"; function word density | ≈ | − |
| Advocacy rhetoric | `us_rhetoric` | "I rise today", "our families", "I urge my colleagues" | ≈ | + |

The `procedure` rule ("I ask unanimous consent", "Je mets aux voix l'amendement n° 104") serves to bring these
formulas back to a neutral tone in the latent target.

## 4. Internal Validation (`validate.py`)

Correlation, on **unseen** speeches, between the networks' prediction (text alone) and the latent target.
Experiments conducted with the latent target from the metric views alone (without text rules), to evaluate
the generalization ability of the architectures:

| Experiment | r V | r A | by parliament (V) |
| --- | --- | --- | --- |
| B, each parliament predicted by a model trained on the other 3 | 0.912 | 0.979 | Assemblée 0.89 · Sénat 0.92 · Commons 0.92 · Congress 0.93 |
| C, same (hierarchical) | 0.908 | 0.975 | 0.88 · 0.91 · 0.92 · 0.93 |
| B, 5 consecutive year periods | 0.940 | 0.985 | 0.91 · 0.93 · 0.96 · 0.98 |

Transfer across chambers (and across languages: a model that has seen no speeches from a chamber predicts it)
remains around 0.91: the network learns emotional register, not chamber-specific quirks.

**View masking** (2018–2026 period held out): when removing the `nrc_*` family, the target recomputed with
the other metrics retains only $r = 0.17 / 0.04$ with the two lexical views of valence; the reference network,
which reads only the text, retains **0.66 / 0.67**. Same pattern for `ctx_*` (negation view: 0.38 vs. 0.22),
`en_*`, and `native_*` (exclamation: 0.88 vs. 0.72–0.79). The networks reconstruct the emotional signal from
the text; they do not copy the metrics. Networks trained without a family stay at 0.91–0.97 of the full target.

## 5. NRC-VAD Lexical Component (`lexicon.py`, authorized for the task)

Version 2.1 of the lexicon (rescaled to 0–1) reproduces the provided `nrc_*` metrics ($r = 0.95$ in valence,
0.91 in arousal, vs. 0.76 / 0.78 for v1): it is the one used; French speeches use the translation of v1, with
each word receiving the v2.1 score of its English word. Per-chunk scores (negation, floor words, and speaker
names neutralized), aggregated like the target, summarized into two views `lexV`, `lexA` added to the fusion.
Coverage: 95–99.8% of speeches depending on the chamber. Estimated gain in phase 1 is zero (fusion 0.680 vs.
0.680 in valence): without retraining, the lexicon duplicates information from the `nrc_*` metrics. Details:
`outputs/lexicon_report.md`.

## 6. Audit (`audit.py`, `outputs/audit_report.json`)

* Code: only numpy, pandas, torch, and the standard library are imported; no network access, no loading of
weights not produced by this pipeline.
* Lexicon: only allowlisted NRC-VAD files (SHA-256 hash verified) are read.
* Inputs: only organizer files in `data/` and the NRC-VAD lexicon in `data/Lexicon/`.
* Demo: `demo_10k.py` on `data/sample_x_test.csv` in a fresh process, ~30 s for the 10,000 rows
(preprocessing + rules + 6 networks + fusion).
* Submission `submissions/PURE_final.csv`: 372,812 rows, columns and ID order matching the template, no
missing or infinite values.