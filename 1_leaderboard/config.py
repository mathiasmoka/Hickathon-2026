"""
Configuration du pipeline « 100 % from scratch » (Hi!ckathon #7, tâche 1 : valence / arousal).

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Pipeline autonome : il ne lit QUE les fichiers fournis par les organisateurs (data/x_train_final.csv,
data/x_test_final.csv, data/sample_x_test.csv, data/y_test_zero.csv) : le texte des discours et les 214 mesures
qui l'accompagnent. Tous les paramètres sont initialisés au hasard et appris sur x_train_final.csv.

Ce fichier regroupe les choix fixés a priori : définition des cibles latentes (groupes de mesures et leur sens
sémantique), hyperparamètres des trois familles de modèles et règle de fusion.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(__file__).resolve().parents[1] / "data"          # dossier data/ du dépôt (fichiers organisateurs)
CACHE, MODELS, OUTPUTS, SUBMISSIONS, LOGS = (HERE / d for d in ("cache", "models", "outputs", "submissions", "logs"))

FILES = {"train": DATA / "x_train_final.csv", "test": DATA / "x_test_final.csv", "sample": DATA / "sample_x_test.csv"}
TEMPLATE = DATA / "y_test_zero.csv"
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]

# ---------------------------------------------------------------------------------------------------------------
# Découpage du texte : même granularité que le nom des cibles (*_chunks_weighted_mean) : phrases coupées après
# . ! ? ; : , regroupées en morceaux d'au plus 120 mots ; une prédiction de discours est la moyenne des morceaux
# pondérée par leur nombre de mots.
CHUNK_WORDS = 120
MAX_TOKENS = 640              # 444 mots au plus dans les données, + la ponctuation
VOCAB_MIN_COUNT, VOCAB_MAX = 3, 250_000
CHAR_NGRAMS, CHAR_BUCKETS, CHAR_PER_WORD = (3, 5), 1 << 20, 24
NGRAM_BUCKETS = 1 << 20       # n-grammes de mots hachés (famille A)

# ---------------------------------------------------------------------------------------------------------------
# Cibles latentes multi-vues. Chaque groupe = une « vue » d'un même construit, mesurée par une famille de mesures
# fournies. Les signes sont fixés par le sens des mesures (pas par un apprentissage) ; dans chaque groupe, les
# poids des mesures sont ceux de la 1re composante principale apprise sur le train (orientée par la mesure
# d'ancrage, en premier). La cible latente est ensuite une somme pondérée des facteurs de groupe.
GROUPS = {
    # valence lexicale (lexique NRC fourni, calculé sur la traduction anglaise)
    "nrc_valence": [("nrc_V_mean", 1), ("nrc_V_median", 1), ("nrc_V_q10", 1), ("nrc_V_q90", 1),
                    ("nrc_V_fraction_above_060", 1), ("nrc_V_fraction_below_040", -1)],
    # queue négative de la valence : quelques mots très négatifs suffisent à rendre un passage négatif
    "nrc_valence_low": [("nrc_V_q10", 1), ("nrc_V_min", 1), ("nrc_V_fraction_below_040", -1)],
    # cadrages positifs / négatifs, remerciements, coopération vs confrontation (marqueurs fournis)
    "frames": [("en_positive_frame_density", 1), ("native_positive_frame_density", 1), ("en_thanks_density", 1),
               ("en_cooperation_density", 1), ("ctx_extreme_positive_fraction", 1),
               ("en_negative_frame_density", -1), ("native_negative_frame_density", -1),
               ("en_confrontation_density", -1), ("ctx_extreme_negative_fraction", -1)],
    # exclamation : registre exclamatif (interjections, approbations, indignation), en langue d'origine et traduit
    "exclamation": [("native_exclamation_sentence_fraction", 1), ("en_exclamation_sentence_fraction", 1),
                    ("exclamation_density", 1), ("native_end_exclamation", 1), ("exclamation_present", 1),
                    ("native_exclamation_last_quarter", 1), ("en_exclamation_last_quarter", 1)],
    # interrogation (questions au gouvernement, mise en cause)
    "question": [("native_question_sentence_fraction", 1), ("en_question_sentence_fraction", 1),
                 ("question_density", 1)],
    # activation lexicale (lexique NRC arousal)
    "nrc_arousal": [("nrc_A_mean", 1), ("nrc_A_median", 1), ("nrc_A_q90", 1), ("nrc_A_fraction_above_060", 1),
                    ("nrc_A_fraction_below_040", -1)],
    # valence lexicale corrigée de la négation (mesure dérivée, cf. DERIVED) : « pas bon » est négatif
    "valence_negation": [("nrc_V_negadj", 1)],
    # négation et réfutation (« ne ... pas », « not ») : marqueur de désaccord, valence plus basse
    "negation": [("negation_word_fraction", 1), ("en_negation_density", 1), ("native_negations_density", 1),
                 ("ctx_negation_scope_hit_fraction", 1), ("ctx_negation_scope_positive_fraction", 1)],
    # extrémité émotionnelle : présence de mots très chargés (quantile 90 de l'écart à la neutralité, maxima)
    "extremity": [("ctx_valence_abs_neutral_q90", 1), ("ctx_valence_std_high_arousal", 1),
                  ("ctx_emotional_run_max", 1), ("nrc_A_max", 1), ("nrc_V_max", 1), ("nrc_V_min", -1),
                  ("ctx_arousal_abs_neutral_q90", 1)],
    # gratitude : remerciements (« thank », « merci »), marqueur de valence positive, surtout aux Communes et au Congrès
    "gratitude": [("en_thanks_density", 1)],
    # registre technique / administratif (mots longs, chiffres) : parole calme, peu émotionnelle
    "technical": [("mean_word_length", 1), ("std_word_length", 1), ("max_word_length", 1),
                  ("numeric_token_fraction", 1), ("native_long_word_fraction", 1),
                  ("native_digit_character_fraction", 1)],
}
# Mesures dérivées (calculées à partir des mesures fournies, avant standardisation) : valence moyenne du lexique
# dont on retire, pour les mots sous la portée d'une négation, leur écart à la neutralité (inversion de polarité).
# nrc_V_negadj = nrc_V_mean - 2 · ctx_negation_scope_hit_fraction · (ctx_negation_scope_valence_mean - 0.5)
DERIVED = ("nrc_V_negadj",)
# Poids des facteurs de groupe dans chaque cible latente : constantes simples, fixées pendant le développement.
# Valence : d'abord la queue négative du lexique (quelques mots très négatifs suffisent à assombrir un passage),
# puis la valence lexicale d'ensemble, le registre exclamatif (approbations, interjections) et les remerciements
# (+), l'interrogation et la négation, marqueurs de mise en cause et de désaccord (−). Arousal : d'abord le
# registre exclamatif, puis l'extrémité émotionnelle et l'activation lexicale (+), le registre technique (−).
LATENT_WEIGHTS = {
    "V": {"nrc_valence_low": 1.0, "nrc_valence": 0.5, "exclamation": 0.5, "question": -0.5, "negation": -0.75,
          "gratitude": 0.5},
    "A": {"exclamation": 1.0, "nrc_arousal": 0.3, "technical": -0.3, "nrc_valence": 0.1, "extremity": 0.4},
}
# La cible latente standardisée reçoit ensuite une partie des règles textuelles (rules.py), puis la neutralisation
# des formules de procédure (ton neutre) ; les réseaux apprennent ainsi à généraliser ces catégories (éloge,
# hommage, contestation…) au-delà des listes de mots.
LATENT_RULES = {"V": {"praise": 0.35, "approval": 0.4, "dispute": -0.2, "tribute": 0.15, "regret": -0.1,
                      "optimism": 0.1, "nt_neg": -0.05, "excl_long": -0.1},
                "A": {"praise": 0.1}}
LATENT_PROCEDURE = {"V": (1.0, 0.0), "A": (0.0, 0.0)}
# Familles de mesures (pour la validation par masquage de vues)
VIEW_FAMILIES = {"nrc": "nrc_", "ctx": "ctx_", "en": "en_", "native": "native_", "glove": "glove_"}

# ---------------------------------------------------------------------------------------------------------------
# Hyperparamètres des familles de modèles (texte -> cibles latentes + 214 mesures)
FAMILIES = {
    "A": dict(kind="ngram", dim=64, hidden=256, epochs=4, lr=2e-3, batch=512, aux_weight=0.3),
    "B": dict(kind="cnn", dim=128, char_dim=48, channels=256, kernels=(1, 2, 3, 5), epochs=4, lr=1e-3,
              batch=256, aux_weight=0.3),
    "C": dict(kind="hier", dim=96, hidden=160, epochs=4, lr=1e-3, batch=256, aux_weight=0.3),
}
SEED = 2026

# ---------------------------------------------------------------------------------------------------------------
# Fusion (règle déterministe, constantes fixées pendant le développement) : pour chaque cible, moyenne pondérée des
# scores standardisés de la cible latente directe (mesures du discours) et des trois familles de réseaux (texte).
# Le poids de la cible latente directe est multiplié par n_mots / (n_mots + COVERAGE_K) : un discours de quelques
# mots donne des mesures lexicales très bruitées, on s'appuie alors davantage sur les réseaux (qui ont vu des
# milliers de discours semblables). Avec USE_UNCERTAINTY, le poids de chaque réseau est en plus multiplié par
# sa précision prédite exp(-log-variance), normalisée. Une clé « view:<groupe> » ajoute un facteur de vue des
# mesures (ex. view:valence_negation, valence lexicale corrigée de la négation).
FUSION = {
    "weights": {"V": {"latent": 1.0, "view:glove_view": 1.0, "A": 1.0, "B": 1.0, "C": 1.0, "lex": 1.0},
                "A": {"latent": 0.5, "view:glove_view": 1.0, "A": 1.0, "B": 1.0, "C": 1.0, "lex": 1.0}},
    # composante lexicale (lexicon.py, NRC-VAD par morceau) : poids × cov_total / (cov_total + lex_k)
    "lex_k": 5.0,
    "coverage_k": {"V": 5.0, "A": 0.0},
    "use_uncertainty": False,
    # règles en dur (rules.py) ajoutées au score fusionné (poids w · règle standardisée), en complément de celles
    # déjà intégrées à la cible latente. Poids ajustés conjointement, propres à chaque cible : une approbation
    # exclamative élève valence et activation, la rédaction juridique abaisse surtout l'activation. Les formules de
    # séance sont traitées par leur signe (courtoisie +, interventions hostiles −) ; la neutralisation des formules
    # de procédure (a, c) reste disponible mais n'est pas utilisée
    "rules": {"V": {"approval": -0.095, "dispute": 0.017, "tribute": -0.034, "regret": -0.038, "optimism": 0.027, "nt_neg": -0.031,
                  "happy": 0.088, "approval2": 0.129, "dispute2": -0.091, "proc_neg": -0.105, "proc_pos": 0.109, "distinguished": 0.024,
                  "harm": -0.081, "agree": 0.073, "interj": 0.071, "withdraw": -0.039, "concern": -0.079, "constit": -0.044,
                  "motion_ok": 0.025, "thank_formal": -0.033, "praise_strong": 0.099, "heureusement": -0.032, "give_way": -0.069, "unfav": -0.06,
                  "fav": 0.05, "conclude": 0.038, "uk_oral": -0.042, "yes_reply": -0.042, "afraid": -0.035, "fr_legis": 0.08,
                  "us_partisan": -0.036, "vote_roll": 0.025, "terse_proc": -0.066, "question": -0.048, "excl_all": -0.153, "concern2": -0.068,
                  "fr_accuse": -0.038, "merci": -0.029, "suspend": -0.025, "vote_result": 0.019, "appreciate": 0.055, "passons": 0.018,
                  "legal_tech": -0.015, "us_rhetoric": -0.024},
              "A": {"praise": 0.077, "approval": 0.118, "dispute": 0.046, "tribute": 0.017, "regret": 0.034, "optimism": 0.027,
                  "nt_neg": 0.018, "happy": 0.016, "approval2": 0.048, "dispute2": 0.023, "proc_neg": -0.025, "proc_pos": -0.025,
                  "distinguished": 0.017, "harm": 0.063, "agree": 0.011, "interj": 0.044, "withdraw": -0.014, "constit": 0.022,
                  "motion_ok": -0.012, "praise_strong": 0.024, "give_way": 0.022, "unfav": 0.037, "fav": 0.014, "conclude": -0.013,
                  "uk_oral": -0.035, "yes_reply": -0.04, "afraid": 0.01, "fr_legis": -0.021, "us_partisan": 0.028, "terse_proc": 0.015,
                  "excl_long": 0.042, "question": 0.044, "excl_all": 0.384, "concern2": 0.032, "fr_accuse": 0.017, "merci": 0.02,
                  "vote_result": 0.01, "appreciate": 0.043, "legal_tech": -0.104, "fr_function": -0.097, "us_rhetoric": 0.119}},
    "procedure": {"V": (0.0, 0.0), "A": (0.0, 0.0)},
}

# ---------------------------------------------------------------------------------------------------------------
# Lexique NRC-VAD (Mohammad 2018 ; v2.1 2025), autorisé par les organisateurs pour cette tâche (usage non
# commercial : recherche, enseignement). v2.1 (échelle -1..1 ramenée à 0-1) : lexique principal ; discours
# français : traduction de la v1 (Google Translate, 2022), chaque mot recevant la note v2.1 de son mot anglais. Fichiers extraits des archives officielles dans data/Lexicon/.
LEXICON_DIR = DATA / "Lexicon"
LEXICON_FILES = {"v1": LEXICON_DIR / "v1" / "NRC-VAD-Lexicon.txt",
                 "v1_fr": LEXICON_DIR / "v1" / "French-NRC-VAD-Lexicon.txt",
                 "v2": LEXICON_DIR / "v2.1" / "unigrams-NRC-VAD-Lexicon-v2.1.txt",
                 "v2_mwe": LEXICON_DIR / "v2.1" / "mwe-NRC-VAD-Lexicon-v2.1.txt"}
LEX_VERSION = "v2"            # reproduit les mesures nrc_* fournies : r 0.95 (V) / 0.91 (A) contre 0.76 / 0.78 en v1
# Négateurs : les mots qui suivent (fenêtre de 3 jetons, sans franchir une ponctuation) sont ramenés à 0.5 en
# valence. « t » = n't (« don't » -> don, t) ; « n » = n' (« n'est »).
LEX_NEGATORS = {"EN": ["not", "no", "never", "t", "cannot", "nor", "without"],
                "FR": ["ne", "n", "pas", "jamais", "aucun", "aucune", "ni", "sans"]}
# Mots neutralisés (traités comme non couverts) : titres, formes d'adresse, institutions et formules de séance,
# omniprésents dans les débats et notés par le lexique pour leur sens courant, pas pour le ton du discours.
LEX_NEUTRAL = ["honourable", "honorable", "hon", "gentleman", "gentlemen", "gentlewoman", "lady", "friend",
               "friends", "distinguished", "colleague", "colleagues", "member", "members", "speaker", "chair",
               "chairman", "madam", "mister", "mr", "president", "minister", "secretary", "house", "committee",
               "order", "bill", "amendment", "yield", "senator", "representative",
               # institutions et formules repérées dans outputs/lex_top_contrib.csv (« party » noté comme une fête,
               # « united » = United States / Kingdom, « consent » = unanimous consent)
               "party", "united", "states", "kingdom", "consent", "congress", "senate", "parliament",
               "monsieur", "madame", "président", "présidente", "ministre", "collègue", "collègues", "député",
               "députée", "sénateur", "sénatrice", "amendement", "article", "commission", "rapporteur", "séance",
               "parole", "avis", "assemblée", "nationale", "gouvernement", "sénat", "parlement"]
