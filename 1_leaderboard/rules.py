"""
Règles textuelles écrites à la main (motifs fixés a priori, en français et en anglais).

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Phénomènes du discours parlementaire que les mesures lexicales fournies traitent mal (constatés en lisant
des discours) :
* ÉLOGE ET COURTOISIE : remerciements, félicitations, accueil, satisfaction, éloge (« I thank my hon. Friend »,
  « congratulate », « je salue », « un éminent parlementaire »). Valence positive et un peu d'activation ; le
  lexique fourni les sous-pondère, surtout aux Communes et au Congrès.
* FORMULES DE PROCÉDURE : conduite de séance (« I ask unanimous consent… », « I yield 2 minutes to… »,
  « Personne ne demande la parole ?… Je mets aux voix l'amendement n° 104 »). Leur ton est neutre, mais les mesures
  lexicales les jugent à tort très négatives (négation, question) ou positives (« unanimous », « privilege »).
* APPROBATION (« Très bien ! », « Bravo ! ») et CONTESTATION (« C'est faux ! », « Mais non ! », « nonsense ») :
  interjections de signe opposé, que le registre exclamatif seul confond.
* HOMMAGE (+), REGRET (−), OPTIMISME (+), NÉGATION CONTRACTÉE (−), EXCLAMATION DANS LES DISCOURS LONGS (−).
* FORMULES DE SÉANCE selon leur ton : courtoisie (« la parole est à… », « I yield 2 minutes to the distinguished
  gentleman ») positive, interventions hostiles (« Will the Minister give way? », « avis défavorable ») négatives.
* ACQUIESCEMENTS ET DÉNÉGATIONS (« Exactement ! », « Bonne question ! » / « Mais non ! »), INQUIÉTUDE, DRAMES,
  RETRAITS ET INCIDENTS DE SÉANCE, PRÉSENTATION D'UN TEXTE DE LOI, RÉSULTATS DE VOTE.
* REGISTRES DE L'ACTIVATION : rédaction juridique (texte d'amendement) et densité des mots outils du français (−),
  rhétorique de plaidoyer au Congrès (+).
Ce sont des expressions régulières écrites pour ce projet ; chaque règle reçoit un poids dans la fusion
(config.FUSION["rules"]), propre à chaque cible.
"""
import re

import numpy as np
import pandas as pd

PRAISE = re.compile(
    r"\b(?:thank\w*|grateful|gratitude|remerci\w*|reconnaissan\w*|congratulat\w*|commend\w*|tribute|félicit\w*|"
    r"hommage|salu(?:e|er|ons)\b|bravo|welcome\w*|pleased|glad|delighted|honou?r\w*|privilege|pleasure|heureux|"
    r"heureuse|ravi|plaisir|joie|wonderful|excellent\w*|outstanding|remarkable|formidable|extraordinaire|éminent\w*|"
    r"remarquable|magnifique|proud|fier|fière|fiers|fières|celebrat\w*|dedicat\w*|award\w*|join me in)", re.I)
# (« happy to », « I appreciate that », « Merci, monsieur… » sont surtout des offres polies, des concessions ou
#  des clôtures : traités à part, cf. HAPPY, APPRECIATE, MERCI)

PROCEDURE = re.compile(
    r"(?:unanimous consent|quorum call|absence of a quorum|i yield|yield(?:s|ed)? (?:back|myself|the (?:balance|remainder|floor))|"
    r"yeas and nays|move to (?:table|reconsider|recommit)|motion to (?:recommit|reconsider|table|adjourn)|without objection|"
    r"i reserve the (?:balance|right)|the clerk will|the question is on|is recognized|i have not selected|will not be offered|"
    r"floor privileges|privileges? of the floor|amendments? nos?\.|i call (?:on )?(?:mr|mrs|ms|dr|sir|the)|^order[.!]|"
    r"la parole est à|je mets aux voix|demande (?:plus )?la parole|amendements? n[°o]|n'est pas adopté|est adopté|"
    r"sont adoptés|avis (?:favorable|défavorable|de sagesse)|même avis|est défendu|il est défendu|"
    r"la séance est (?:ouverte|levée|suspendue|reprise)|je suis saisi|explications? de vote|il est retiré|"
    r"l'amendement est retiré|repoussé par|accepté par|"
    # courtoisie de procédure (passer la parole, temps de parole, votes) : neutre malgré « thank », « happy »
    r"will the (?:hon\. |right hon\. )?(?:gentleman|gentlewoman|gentlelady|lady|member|senator) yield|for yielding|"
    r"give way|no objection|recorded vote|strike the last word|claim the time|how much time|time remaining|"
    r"(?:chairman|speaker|chair) will|the chair recognizes|le scrutin est (?:ouvert|clos)|dépouillement|secrétaires à|"
    r"merci de conclure|veuillez conclure|il faut conclure|temps de parole|"
    # didascalies et résultats de vote
    r"indicated (?:dissent|assent)|^défendu\s*[!.]|résultat du scrutin|nombre de votants|suffrages exprimés|"
    r"majorité absolue|pour l'adoption)", re.I | re.M)

# APPROBATION : interjections d'approbation (« Très bien ! », « Bravo ! ») : nettement positives
APPROVAL = re.compile(r"(?:très bien|bravo|hear, hear)\s*[!.]", re.I)

# CONTESTATION : démentis et indignation (« C'est faux ! », « Scandaleux ! », « nonsense ») : nettement négatifs,
# alors que l'exclamation est en moyenne positive en valence
DISPUTE = re.compile(
    r"\b(?:c'est faux|n'importe quoi|scandaleu\w*|honteu\w*|c'est une honte|quelle honte|menson\w*|menteur\w*|"
    r"ridicule\w*|that is not true|that is untrue|nonsense|rubbish|shame\w*|disgrace\w*|scandal\w*)", re.I)

# HOMMAGE : discours de célébration et de reconnaissance (« I rise today to honor… », « accomplishments »,
# « dedication », « service to »), très fréquents au Congrès : positifs
TRIBUTE = re.compile(
    r"\b(?:rise (?:today )?to (?:honor|honour|recognize|celebrate|congratulate|pay tribute|commemorate)|congratulations|"
    r"accomplishment\w*|achievement\w*|dedicat\w+|award\w*|career|service to|contribution\w*|hard work|celebrat\w+|"
    r"honor\w*|rend(?:re|s|ons) hommage|engagement|dévouement)", re.I)

# REGRET : excuses, regrets, échecs (« I am sorry », « I apologise », « failed », « malheureusement ») : négatifs
REGRET = re.compile(
    r"\b(?:sorry|apologi[sz]\w*|regret\w*|fail\w*|worse|appalling|disappoint\w*|déçu\w*|regrett\w*|échec\w*|hélas|"
    r"malheureusement)", re.I)

# OPTIMISME : perspectives et réussites (« I look forward », « success », « progrès ») : positifs
OPTIMISM = re.compile(
    r"\b(?:look(?:ing)? forward|success\w*|fantastic|positive|improv\w+|réjoui\w*|réjouis|progrès|réussi\w*|succès|"
    r"encourag\w+|bonne nouvelle)", re.I)

# NÉGATION CONTRACTÉE (« don't », « can't », « cannot »), que les mesures de négation fournies comptent mal
NEGATION_CONTRACTED = re.compile(r"n't\b|\bcannot\b", re.I)

# --- Interjections courtes, formules de séance, registre de l'inquiétude ---
# Offres et satisfaction (« I am happy to yield », « je suis heureux ») : positives, bien que polies
HAPPY = re.compile(r"\b(?:happy|am glad|be glad)\b", re.I)
# Acquiescements exclamatifs (« Exactement ! », « Oui ! », « Tout à fait ! ») : positifs
APPROVAL_EXCL = re.compile(r"(?:exactement|eh oui|oui|absolument|tout à fait|parfaitement|hear, hear|très juste)\s*!", re.I)
# Accords et approbations (« Justement ! », « C'est bien vrai ! », « Bonne question ! », « Même avis ! ») : positifs
AGREE = re.compile(r"(?:\bexact|justement|c'est (?:bien )?vrai|c'est (?:sûr|clair|juste|bien|exact)|nous aussi|"
                   r"on est d'accord|bonne question|même avis|tout à fait)\s*!", re.I)
# Interjections de surprise (« Ah ! », « Oh ! »), le plus souvent ironiques ou amusées dans l'hémicycle : positives
INTERJECTION = re.compile(r"(?:^|[\s.])(?:ah|oh)\s*!", re.I | re.M)
# Dénégations et objections (« Mais non ! », « Non ! », « I object », « that is wrong ») : négatives
DENIAL = re.compile(r"(?:mais non|\bnon)\s*!|\bi object\b|that is wrong|\bwrong\b|c'est inexact|c'est pas vrai", re.I)
# Interventions hostiles en séance (« Will the Minister give way? », « indicated dissent », « avis défavorable »,
# « I object », appels au quorum) : négatives, alors que les formules de courtoisie sont positives
PROC_HOSTILE = re.compile(
    r"give way|will the (?:hon\. |right hon\. )?(?:gentleman|gentlewoman|gentlelady|lady|member|senator|minister|secretary)"
    r"[^.?!]{0,40}yield\s*\?|indicated dissent|avis défavorable|\bi object\b|quorum|absence of a quorum", re.I)
# Courtoisie de séance (« la parole est à… », « I yield 2 minutes to the distinguished gentleman from… »,
# « avis favorable », « pour soutenir l'amendement », « explication de vote ») : légèrement positives
PROC_COURTESY = re.compile(
    r"la parole est à|i yield (?:\d|one|two|three|five)|yield(?:s)? (?:\d+ )?minutes?|minutes to the|avis favorable|"
    r"soutenir l'amendement|pour soutenir|explication de vote|the distinguished|gentleman from|gentlewoman from|yield back", re.I)
# Titres honorifiques (« distinguished », « éminent ») : positifs
DISTINGUISHED = re.compile(r"\bdistinguished\b|\béminent", re.I)
# Drames et violences (« killed », « tragedy », « victimes », « drame ») : négatifs
HARM = re.compile(r"\b(?:kill\w*|tragedy|tragic|terribl\w*|died|deaths?|victims?|murder\w*|cuts|tué\w*|morts?|victimes?|"
                  r"drame\w*|tragique\w*)\b", re.I)
# Retraits et incidents de séance (« Je le retire », « rappel au règlement », « point of order ») : négatifs
WITHDRAW = re.compile(r"je le retire|je retire|est retiré|\bwithdraw\w*|rappel au règlement|amendement rédactionnel|"
                      r"point of order", re.I)
# Inquiétude et problèmes (« concerned », « unacceptable », « worst », « crise », « inquiet ») : négatifs
CONCERN = re.compile(r"\b(?:concern\w*|unacceptable|worst|bad|sad|sadly|grave|lost|lose|losing|crisis|problems?|inquiét\w*|"
                     r"inquiet\w*|inacceptable|crise|problèmes?)\b", re.I)
# Doléances de circonscription (« my constituents », « ma circonscription ») : plutôt négatives
CONSTITUENCY = re.compile(r"\bmy constituen\w*|\bma circonscription|\bmon département", re.I)
# Motions adoptées (« the motion to lay on the table was agreed to », « it is so ordered ») : positives
MOTION_AGREED = re.compile(r"lay (?:that|the) motion on the table|(?:was|were) agreed to|without objection,? it is so ordered|"
                           r"it is so ordered", re.I)
# Remerciements de forme (« je vous remercie », « thank you », « welcome ») : moins positifs que l'éloge
THANKS_FORMAL = re.compile(r"je vous remercie|\bthank you\b|\bwelcome\w*", re.I)
# Éloge appuyé (« congratulate », « proud », « delighted », « fier », « ravi ») : plus positif que le remerciement
PRAISE_STRONG = re.compile(r"\b(?:congratulat\w*|proud|pleasure|delighted|pleased|privilege|excellent|wonderful|"
                           r"outstanding|remarkable|fier|fière|ravi|heureux|heureuse)\b", re.I)
# « Heureusement ! », presque toujours ironique : moins positif que ne le dit le lexique
FORTUNATELY = re.compile(r"\bheureusement\b", re.I)

# --- Avis rendus en séance, rappels au temps de parole, réponses brèves ---
# Demandes d'interruption (« Will the Minister give way? », « Will the Senator yield? ») : nettement négatives
GIVE_WAY = re.compile(r"give way\s*\?|will the (?:hon\. |right hon\. )?(?:gentleman|gentlewoman|gentlelady|lady|member|"
                      r"senator|minister|secretary)[^.?!]{0,40}yield\s*\?", re.I)
# Avis rendus en séance : « défavorable » (négatif) et « favorable » (positif), même sans le mot « avis »
UNFAVOURABLE = re.compile(r"\bdéfavorable\b", re.I)
FAVOURABLE = re.compile(r"\bfavorable\b", re.I)
# Rappels au temps de parole (« Il faut conclure », « Veuillez conclure, mon cher collègue ») : courtois, positifs
CONCLUDE = re.compile(r"(?:il faut|veuillez|merci de|vous devez) conclure", re.I)
# Questions orales britanniques (« To ask the Secretary of State if he will make a statement… ») : négatives
UK_ORAL = re.compile(r"to ask the|if (?:he|she) will make a statement|make a statement", re.I)
# Réponses d'un mot (« Oui, monsieur le président. », « Mr. Byrd. Yes. », « Absolument. ») : neutres, pas positives
YES_REPLY = re.compile(r"\A\s*(?:mr\. [\w'-]+\. )?(?:oui|yes|certes|absolument)\b[^!?]{0,40}\Z", re.I)
# Crainte (« I am afraid », « je crains ») : négative
AFRAID = re.compile(r"\bafraid\b|\bi fear\b|\bje crains\b|\bcraint\w*", re.I)
# Présentation de texte législatif (« ce projet de loi », « cet amendement vise à », « permet », « dispositif ») :
# registre constructif, positif
FR_LEGIS = re.compile(r"projet de loi|cet amendement|vise à|\bpermet\w*|dispositif|\bintéressant\w*|\bbelle\b|\bbonne\b", re.I)
# Polémique partisane au Congrès (« Republicans », « Democrats », « the American people ») : négative
US_PARTISAN = re.compile(r"\brepublicans?\b|\bdemocrats?\b|american people", re.I)
# Votes et présence (« the vote on », « not present », « present and voting ») : positifs (formules de clôture)
VOTE_ROLL = re.compile(r"the vote on|to the vote|not present|present and voting", re.I)
# Réponses de procédure d'un mot (« Défavorable. », « Défendu ! », « Retiré. ») : négatives
TERSE_PROC = re.compile(r"\A\s*(?:défavorable|défendu|retiré)\s*[.!]?\s*\Z", re.I)

# --- Dommages, interpellations, résultats de vote ; registres de l'activation (arousal) ---
# Dommages et dangers (« damaging », « devastating », « worried », « mauvaise ») : valence négative
CONCERN2 = re.compile(r"\b(?:damag\w*|devastat\w*|worr\w*|danger\w*|forced|mauvais\w*|mal)\b", re.I)
# Interpellation accusatrice (« vous n'avez pas… », « vous voulez… », « vous êtes… ») : valence négative
FR_ACCUSE = re.compile(r"vous n'avez|vous voulez|vous ne |vous êtes|vous avez tort|vous mentez", re.I)
# « Merci » isolé (clôture d'une intervention, souvent pour couper la parole) : moins positif que ne le dit le lexique
MERCI = re.compile(r"\bmerci\b", re.I)
# Incidents de séance (« la séance est suspendue », « interrompre nos travaux ») : négatifs
SUSPEND = re.compile(r"séance (?:est )?suspendue|interrompre (?:nos|les) travaux|suspension de séance", re.I)
# Résultats de vote (« voici le résultat du scrutin… nombre de votants… suffrages exprimés ») : positifs
VOTE_RESULT = re.compile(r"résultat du scrutin|nombre de votants|suffrages exprimés|majorité absolue|pour l'adoption", re.I)
# Appréciation (« I appreciate », « applaud », « great », « good ») : positive
APPRECIATE = re.compile(r"\bappreciat\w*|\bapplaud\w*|\bgreat\b|\bgood\b", re.I)
# Enchaînement de séance (« Passons à la discussion… ») : légèrement positif
PASSONS = re.compile(r"\bpassons\b", re.I)
# Rédaction juridique (texte d'amendement : « l'article L. 123 est ainsi rédigé », « alinéa », « insérer les mots »,
# « subsection », « paragraph ») : activation faible, que le lexique surestime
LEGAL_TECH = re.compile(r"l'article|alinéa|présenté par|ainsi libellé|ainsi rédigé|\binsérer\b|les mots|du code|code de|"
                        r"après l'article|\bsubsection\b|\bparagraph\b|\bsection \d", re.I)
# Densité des mots outils français (registre écrit, phrases longues) : activation plus faible
FR_FUNCTION = re.compile(r"\b(?:de|du|des|le|les|la|et|en|pour|par|dans|au|aux|une?)\b", re.I)
# Rhétorique de plaidoyer au Congrès (« I rise today », « the American people », « our families », « I urge my
# colleagues ») : activation plus forte
US_RHETORIC = re.compile(r"\bamerican\w*|\bour\b|\bfamilies\b|\blives\b|\bi rise\b|\burge\b|my colleagues|\bnation\b|"
                         r"\bcountry\b|\bchildren\b|\bwomen\b", re.I)

SENTENCE = re.compile(r"(?<=[.!?;:])\s+")

RULES = {"praise": PRAISE, "procedure": PROCEDURE, "approval": APPROVAL, "dispute": DISPUTE, "tribute": TRIBUTE,
         "regret": REGRET, "optimism": OPTIMISM, "nt_neg": NEGATION_CONTRACTED,
         "happy": HAPPY, "approval2": APPROVAL_EXCL, "dispute2": DENIAL, "proc_neg": PROC_HOSTILE,
         "proc_pos": PROC_COURTESY, "distinguished": DISTINGUISHED, "harm": HARM, "agree": AGREE,
         "interj": INTERJECTION, "withdraw": WITHDRAW, "concern": CONCERN, "constit": CONSTITUENCY,
         "motion_ok": MOTION_AGREED, "thank_formal": THANKS_FORMAL, "praise_strong": PRAISE_STRONG,
         "heureusement": FORTUNATELY, "give_way": GIVE_WAY, "unfav": UNFAVOURABLE, "fav": FAVOURABLE,
         "conclude": CONCLUDE, "uk_oral": UK_ORAL, "yes_reply": YES_REPLY, "afraid": AFRAID, "fr_legis": FR_LEGIS,
         "us_partisan": US_PARTISAN, "vote_roll": VOTE_ROLL, "terse_proc": TERSE_PROC, "concern2": CONCERN2,
         "fr_accuse": FR_ACCUSE, "merci": MERCI, "suspend": SUSPEND, "vote_result": VOTE_RESULT,
         "appreciate": APPRECIATE, "passons": PASSONS, "legal_tech": LEGAL_TECH, "fr_function": FR_FUNCTION,
         "us_rhetoric": US_RHETORIC}


def text_rules(texts) -> pd.DataFrame:
    """Pour chaque discours : rule_<nom> = log(1 + 1000 · occurrences / mots) pour chaque motif de RULES ;
    rule_procedure = part procédurale du discours, min(1, 8 · formules / mots) (une formule ≈ 8 mots) ;
    rule_excl_long = part de phrases exclamatives dans les discours d'au moins 20 mots (indignation, alors que
    l'exclamation des interjections courtes est plutôt approbatrice)."""
    t = pd.Series(list(texts), dtype=object).fillna("").astype(str)
    n_words = t.str.split().str.len().clip(lower=1).to_numpy(np.float64)
    out = {}
    for name, rx in RULES.items():
        c = np.array([len(rx.findall(x)) for x in t], np.float64)
        out[f"rule_{name}"] = np.minimum(1.0, 8 * c / n_words) if name == "procedure" else np.log1p(1000 * c / n_words)
    sents = [[u for u in SENTENCE.split(x.strip()) if u] or [""] for x in t]
    excl = np.array([sum(u.rstrip().endswith("!") for u in ss) / len(ss) for ss in sents])
    out["rule_excl_long"] = excl * (n_words >= 20)
    out["rule_question"] = np.array([sum(u.rstrip().endswith("?") for u in ss) / len(ss) for ss in sents])
    out["rule_excl_all"] = excl          # part des phrases exclamatives (registre exclamatif surévalué)
    return pd.DataFrame(out)
