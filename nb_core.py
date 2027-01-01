"""Calculs communs aux TP5 et TP6. Les labels de test ne servent qu'à l'évaluation."""
import os
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from corpus import load as load_dataset
from preprocessing import english_stopwords, stem, words

def _read_text_file(path: str) -> str:
    """Lit un fichier texte : UTF-8 d'abord, sinon latin-1 (certains articles BBC ne sont pas en UTF-8)."""
    with open(path, "rb") as f:              # ouvre le fichier en mode binaire (on décode nous-mêmes)
        raw = f.read()                       # lit tous les octets du fichier
    try:
        return raw.decode("utf-8")           # 1er essai : décodage en UTF-8
    except UnicodeDecodeError:               # si le fichier contient des octets invalides en UTF-8...
        return raw.decode("latin-1")         # ...on décode en latin-1 (accepte tous les octets)


_ALIASES = {"politics": ["politic"], "entertainment": ["entertain"]}


def _natural_key(text: str) -> list:
    """Clé de tri « naturel » : 2.txt avant 10.txt (et non l'ordre alphabétique 10 < 2)."""
    # re.split(r"(\d+)", "a10b") -> ["a", "10", "b"] : on sépare lettres et nombres,
    # puis on convertit les nombres en entiers pour qu'ils se comparent comme des nombres
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def detect_category(parts: list[str], categories: list[str]) -> str | None:
    """
    Devine la catégorie réelle d'un article de test à partir de son emplacement.

    parts      : sous-dossiers puis nom du fichier sans extension, relatifs au dossier de test
                 (ex. ["sport", "03"] ou ["business_07"])
    categories : catégories connues du corpus d'apprentissage (business, sport, ...)

    On regarde d'abord le nom du fichier, puis le dossier parent, puis le dossier du dessus...
    Un élément n'est retenu que s'il désigne UNE seule catégorie. Renvoie None si rien n'est reconnu.
    """
    for part in reversed(parts):                  # du nom de fichier (dernier) vers le dossier le plus haut
        low = part.lower()                        # minuscules : « Sport » et « sport » sont équivalents
        hits = [                                  # liste des catégories dont un mot-clé apparaît dans cet élément
            c for c in categories
            if any(k in low for k in [c.lower(), *_ALIASES.get(c.lower(), [])])   # nom de la catégorie ou un de ses alias
        ]
        if len(hits) == 1:                        # exactement une catégorie reconnue : pas d'ambiguïté
            return hits[0]
    return None                                   # rien de reconnu (ou ambigu partout)


# Un fichier « 001_label.txt » contient la classe correcte de l'article « 001.txt »
# ^(.+?)  : début du nom (au moins 1 caractère, le plus court possible) = numéro de l'article
# [_\-\s]* : séparateurs facultatifs (underscore, tiret, espace)
# labels?$ : le mot « label » ou « labels » en fin de nom ; IGNORECASE = majuscules acceptées
_LABEL_FILE_RE = re.compile(r"^(.+?)[_\-\s]*labels?$", re.IGNORECASE)


def parse_label_text(content: str, label_ids: dict[str, int]) -> str | None:
    """
    Contenu d'un fichier « NNN_label.txt » -> catégorie.
    Accepte un nom de classe (« Sport », « sport ») ou un numéro de classe (« 4 »).
    Renvoie None si le contenu n'est pas reconnu.
    """
    low = content.lstrip("\ufeff").strip().lower()      # \ufeff = BOM éventuel en début de fichier
    if not low:                                         # fichier vide
        return None
    cat = detect_category([low], list(label_ids))       # 1er essai : le contenu contient-il un nom de classe ?
    if cat:                                                # le contenu contient un nom de classe
        return cat
    m = re.search(r"\d+", low)                          # 2e essai : cherche un nombre dans le contenu
    if m:                                                  # sinon : numéro de classe (1..K)
        by_id = {v: k for k, v in label_ids.items()}       # dictionnaire inverse {numéro: catégorie}
        return by_id.get(int(m.group()))                   # catégorie de ce numéro (None s'il n'existe pas)
    return None                                         # ni nom ni numéro reconnu


def load_test_dataset(path: str, label_ids: dict[str, int]) -> pd.DataFrame:
    """
    Lit les articles de test (.txt) d'un dossier, en parcourant aussi ses sous-dossiers.

    Deux façons d'indiquer la classe correcte d'un article :
      1. un fichier « NNN_label.txt » à côté de « NNN.txt » (contenu : nom de classe ou numéro) ;
         ces fichiers *_label.txt ne sont PAS des articles et ne sont pas classés ;
      2. à défaut, le nom du sous-dossier ou du fichier (ex. sport/03.txt, business_07.txt).

    label_ids : {catégorie: numéro de classe} issu du corpus d'apprentissage
                (ex. {"business": 1, "entertainment": 2, "politics": 3, "sport": 4, "tech": 5})

    Colonnes renvoyées :
      n_article : numéro 1..M (ordre « naturel » des chemins : 1, 2, ..., 10)
      file      : chemin du fichier relatif au dossier de test
      text      : contenu de l'article
      category  : catégorie réelle détectée (None si non reconnue)
      label_id  : numéro de classe réel (0 si non reconnue)
      label     : nom de la classe réelle (« ? » si non reconnue)
    """
    if not os.path.isdir(path):                            # le dossier de test doit exister
        raise FileNotFoundError(f"Dossier de test introuvable : {path}")
    articles, label_of = [], {}                            # articles : vrais articles ; label_of : classe lue dans les *_label.txt
    for dirpath, _dirs, files in os.walk(path):            # parcourt le dossier et ses sous-dossiers
        for name in files:
            if not name.lower().endswith(".txt") or name.lower().startswith("readme"):
                continue                                   # on ignore .DS_Store, README, etc.
            stem = os.path.splitext(name)[0]               # nom sans extension : « 001_label.txt » -> « 001_label »
            full = os.path.join(dirpath, name)             # chemin complet du fichier
            m = _LABEL_FILE_RE.match(stem)                 # le nom ressemble-t-il à « xxx_label » ?
            if m:                                  # « 001_label.txt » : fichier d'étiquette
                # clé = (dossier, numéro de l'article en minuscules) ; valeur = catégorie lue dans le fichier
                label_of[(dirpath, m.group(1).lower())] = parse_label_text(_read_text_file(full), label_ids)
            else:                                  # un vrai article
                articles.append((dirpath, name, stem, full))   # on le mémorise pour la 2e étape

    rows = []                                              # lignes du futur tableau (une par article)
    for dirpath, name, stem, full in articles:
        rel = os.path.relpath(full, path).replace(os.sep, "/")   # chemin relatif au dossier de test, avec des « / »
        parts = rel.split("/")[:-1] + [stem]               # sous-dossiers + nom de fichier sans extension
        # 1) classe donnée par le fichier _label ; 2) à défaut, déduite du nom de dossier / de fichier
        category = label_of.get((dirpath, stem.lower())) or detect_category(parts, list(label_ids))
        rows.append({"file": rel, "text": _read_text_file(full), "category": category})
    if not rows:                                           # aucun article : erreur explicite
        raise ValueError(f"Aucun fichier .txt trouvé dans « {path} ».")
    rows.sort(key=lambda r: _natural_key(r["file"]))       # tri « naturel » : 001, 002, ..., 010
    df = pd.DataFrame(rows)                                # liste de dictionnaires -> tableau pandas
    df.insert(0, "n_article", np.arange(1, len(df) + 1))   # numéro 1..M en première colonne
    df["label_id"] = df["category"].map(label_ids).fillna(0).astype(int)      # 0 = inconnu
    df["label"] = df["category"].map(lambda c: c.capitalize() if c else "?")  # « sport » -> « Sport », sinon « ? »
    return df


def accuracy(pred_ids, true_ids) -> tuple[float, int, int]:
    """
    Taux de réussite = articles bien classés / articles dont on connaît la vraie classe.
    Renvoie (accuracy entre 0 et 1, nombre de bons, nombre d'articles évalués).
    Les articles dont la vraie classe est inconnue (0) sont ignorés.
    """
    # Associer les deux séries dans l'ordre des documents. Une référence inconnue ne permet pas de
    # juger une prédiction.
    pairs = [(p, t) for p, t in zip(pred_ids, true_ids) if t]   # couples (prédite, vraie), sans les vraies classes inconnues (0)
    if not pairs:                                               # rien à évaluer
        # Le dernier zéro signale qu'aucun article n'a pu être évalué.
        return 0.0, 0, 0
    # Dans une somme Python, chaque égalité vraie contribue pour 1 et chaque égalité fausse pour 0.
    ok = sum(p == t for p, t in pairs)                          # nombre d'articles où prédite == vraie
    # Diviser par le nombre de références connues. Deux prédictions correctes sur trois donnent
    # environ 0,667.
    return ok / len(pairs), ok, len(pairs)                      # (taux, bons, total évalué)



def preprocess_words(text: str, normalize=False, stemmer="Porter"):
    """Mêmes règles fixes pour les deux jeux. Aucun ajustement sur les tests."""
    # Charger la liste anglaise utilisée à la fois en apprentissage et en test.
    excluded = english_stopwords()
    # Filtrer les mots vides en conservant les répétitions, car chacune participe au score
    # multinomial.
    tokens = [t for t in words(text) if t not in excluded]
    # Si la normalisation est activée, remplacer les formes restantes par leurs racines avant de les
    # compter.
    return [stem(t, stemmer) for t in tokens] if normalize else tokens


def ordinal_name(n: int) -> str:
    """1 -> '1st Class', 2 -> '2nd Class', 3 -> '3rd Class', 4 -> '4th Class'... (titres de colonnes)."""
    if 10 <= n % 100 <= 20:                               # 11th, 12th, 13th (cas particuliers)
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")   # selon le dernier chiffre ; « th » par défaut
    return f"{n}{suffix} Class"                           # ex. « 3rd Class »


@dataclass
class Prediction:
    """Résultat d'une classification : tout ce qu'il faut pour afficher et expliquer le calcul."""
    class_id: int                 # classe prédite (1..K)
    log_prior: np.ndarray         # log P(c)                       (un nombre par classe)
    log_likelihood: np.ndarray    # sum_i log P(w_i | c)           (un nombre par classe)
    scores: np.ndarray            # log P(c) + sum_i log P(w_i | c) (le score à maximiser)
    posterior: np.ndarray         # P(c | d) normalisé (softmax des scores, somme = 1)
    n_tokens: int                 # mots du document après prétraitement
    n_known: int                  # dont mots présents dans le vocabulaire


class NaiveBayes:
    """
    Naive Bayes multinomial avec lissage de Laplace (add-one).

      P(c)     = N_c / N
      P(w|c)   = (count(w,c) + 1) / (sum_w' count(w',c) + |V|)
      c_NB     = argmax_c  log P(c) + sum_i log P(w_i|c)

    Utilisation :
      model = NaiveBayes().fit(docs, labels, class_names)    # apprentissage
      pred  = model.predict(tokens)                          # classification d'un document
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha            # paramètre du lissage de Laplace (le « +1 » de la formule)

    # ----------------------------------------------------------------------- #
    # B. TRAINING : estimation de P(c) et P(w|c)
    # ----------------------------------------------------------------------- #
    def fit(self, docs: list[list[str]], labels: list[int], class_names: list[str]) -> "NaiveBayes":
        """
        docs        : un document = une liste de mots (déjà prétraités)
        labels      : numéro de classe de chaque document (1..K)
        class_names : noms des classes, dans l'ordre des numéros
        """
        if len(docs) != len(labels) or not docs:          # il faut autant de labels que de documents, et au moins un
            raise ValueError("docs et labels doivent être non vides et de même longueur.")
        # L'ordre des identifiants fixe celui des colonnes de tous les tableaux du modèle.
        self.class_ids = sorted(set(labels))                      # ex. [1, 2, 3, 4, 5]
        self.class_names = list(class_names)                      # noms des classes, gardés pour l'affichage
        # Avec la numérotation BBC, la classe Sport porte le numéro 4 et utilise la colonne d'indice
        # 3.
        k_index = {c: k for k, c in enumerate(self.class_ids)}    # numéro de classe -> colonne 0..K-1
        K = len(self.class_ids)                                   # nombre de classes

        # --- (1) Probabilités a priori : P(c) = N_c / N ---
        docs_per_class = Counter(labels)                          # nombre d'articles par classe (N_c)
        self.n_docs = len(docs)                                   # nombre total d'articles (N)
        # Exemple pour Business, 510 articles sur 2 225 donnent P(Business) ≈ 0,2292. Chaque
        # document pèse une fois, quelle que soit sa longueur.
        self.priors = np.array([docs_per_class[c] / self.n_docs for c in self.class_ids])   # P(c) pour chaque classe

        # --- (2) Comptage count(w, c) : combien de fois chaque mot apparaît dans chaque classe ---
        counters = [Counter() for _ in range(K)]                  # un compteur de mots par classe
        # Les deux listes doivent être alignées pour attribuer les mots au bon compteur.
        for tokens, y in zip(docs, labels):                       # pour chaque article et sa classe
            # Si « bank » apparaît trois fois dans ce texte, la classe y reçoit trois occurrences de
            # « bank ».
            counters[k_index[y]].update(tokens)                   # +1 pour chaque mot dans le compteur de sa classe
        # Un mot connu dans au moins une classe d'apprentissage aura une ligne dans toutes les
        # classes.
        self.vocab = sorted(set().union(*counters))               # vocabulaire V (mots distincts), trié alphabétiquement
        self.word_index = {w: i for i, w in enumerate(self.vocab)}   # mot -> numéro de ligne
        self.V = len(self.vocab)                                  # |V|
        # matrice des comptes : une ligne par mot, une colonne par classe
        # La forme (V, K) permet d'évaluer les K classes pour un mot en lisant une seule ligne.
        self.counts = np.zeros((self.V, K))                       # initialisée à 0
        for k, counter in enumerate(counters):                    # pour chaque classe k...
            for w, n in counter.items():                          # ...et chaque mot w vu n fois dans cette classe
                # Une case jamais renseignée reste à zéro jusqu'au lissage.
                self.counts[self.word_index[w], k] = n            # on range n à la ligne du mot, colonne de la classe
        # L'axe 0 parcourt les lignes. On obtient un vecteur de K nombres de tokens, distinct du
        # vecteur des nombres d'articles.
        self.totals = self.counts.sum(axis=0)          # sum_w' count(w', c) : nombre de mots par classe
        self.n_words = int(self.totals.sum())          # nombre total de mots du corpus

        # --- (3) P(w|c) avec lissage de Laplace, pour tous les mots et toutes les classes d'un coup ---
        # (counts + 1) / (totals + |V|) : les colonnes de self.cond somment chacune à 1
        # NumPy ajoute α à chaque case et divise chaque colonne par son propre total augmenté de α ×
        # V.
        # Pour α = 1, 10 occurrences au total dans une classe et V = 5, un mot vu 3 fois obtient
        # 4/15. Un mot du vocabulaire absent de cette classe obtient 1/15.
        self.cond = (self.counts + self.alpha) / (self.totals + self.alpha * self.V)

        # logarithmes précalculés une fois pour toutes : utilisés dans predict()
        # Le logarithme naturel transforme les produits de petites probabilités en sommes et
        # conserve leur ordre.
        self.log_priors = np.log(self.priors)                     # log P(c)
        # La matrice des logarithmes conserve la même forme (V, K) et les mêmes indices.
        self.log_cond = np.log(self.cond)                         # log P(w|c)
        return self                                               # permet d'écrire NaiveBayes().fit(...)

    # -- tableaux affichés dans le bouton Training -------------------------- #
    @property
    def class_columns(self) -> list[str]:
        """Titres de colonnes : « 1st Class », « 2nd Class », ... selon les vrais numéros de classe."""
        return [ordinal_name(c) for c in self.class_ids]      # un titre par classe

    def class_prob_table(self) -> pd.DataFrame:
        """Tableau « Estimating the class probabilities P(c) » : une ligne, une colonne par classe."""
        return pd.DataFrame([self.priors], columns=self.class_columns)

    def conditional_table(self) -> pd.DataFrame:
        """
        Tableau « Estimating the conditional probabilities P(w|c) » :
        un mot par ligne, du plus fréquent au moins fréquent dans le corpus.
        """
        # indices des mots triés par fréquence totale décroissante (égalité -> ordre alphabétique)
        # L'axe 1 additionne les classes pour chaque mot. Le tri stable conserve l'ordre
        # alphabétique initial à fréquence égale.
        order = np.argsort(-self.counts.sum(axis=1), kind="stable")   # le « - » inverse l'ordre : du plus grand au plus petit
        # Réordonner uniquement le tableau d'affichage. Le modèle garde sa correspondance entre mot
        # et indice.
        df = pd.DataFrame(self.cond[order], columns=self.class_columns)   # lignes de P(w|c) dans cet ordre
        df.insert(0, "P(w|c)", [self.vocab[i] for i in order])     # 1re colonne : le mot
        return df

    # ----------------------------------------------------------------------- #
    # C. TESTING : classification d'un document
    # ----------------------------------------------------------------------- #
    def predict(self, tokens: list[str]) -> Prediction:
        """
        Calcule, pour chaque classe c :  score(c) = log P(c) + sum_i log P(w_i | c)
        puis renvoie la classe de score maximal.

        On utilise des LOGARITHMES : un article contient des centaines de mots, donc
        le produit de centaines de probabilités (~0.001) devient trop petit pour
        l'ordinateur (underflow). Le log transforme le produit en somme et ne change pas
        l'argmax (log est strictement croissant).
        """
        # Un mot absent de toutes les classes n'a aucune ligne. Un mot absent d'une seule classe
        # dispose de sa probabilité lissée.
        known = [t for t in tokens if t in self.word_index]   # mots hors vocabulaire : ignorés
        # Une seule occurrence reconnue suffit pour calculer une contribution lexicale.
        if known:
            # Une répétition réutilise la même ligne. Si « bank » a l'indice 7, « bank bank » donne
            # [7, 7].
            rows = [self.word_index[t] for t in known]        # numéro de ligne de chaque mot
            # somme, pour chaque classe (colonne), des log P(w|c) de tous les mots du document
            # Avec m occurrences connues, la sélection a la forme (m, K). La somme suivant l'axe 0
            # donne K valeurs. Dans l'exemple, chaque classe reçoit deux fois le log de la
            # probabilité de « bank ».
            log_lik = self.log_cond[rows].sum(axis=0)
        else:
            # Le vecteur nul est neutre pour l'addition. Le classement suit alors les fréquences des
            # classes d'apprentissage.
            log_lik = np.zeros(len(self.class_ids))           # aucun mot connu : seul P(c) compte
        # Ajouter une seule fois le poids de la classe au cumul des contributions de ses mots.
        scores = self.log_priors + log_lik                    # log P(c) + sum_i log P(w_i|c)

        # posterior P(c|d) : softmax des scores (on retire le max avant exp() pour éviter un débordement)
        # Après soustraction du maximum, le meilleur score devient 0 et son exponentielle vaut 1. Le
        # facteur commun s'annule lors de la division par la somme.
        e = np.exp(scores - scores.max())
        return Prediction(
            # argmax fournit une position dans le vecteur. Retrouver l'identifiant de classe associé
            # à cette position.
            class_id=self.class_ids[int(np.argmax(scores))],  # classe au meilleur score
            log_prior=self.log_priors.copy(),                 # log P(c), copie pour ne pas modifier le modèle
            log_likelihood=log_lik,                           # somme des log P(w|c)
            scores=scores,                                    # score final de chaque classe
            # Si deux exponentielles valent 1 et 0,25, leur somme vaut 1,25 et les probabilités
            # finales valent 0,8 et 0,2.
            posterior=e / e.sum(),                            # normalisation : les probabilités somment à 1
            n_tokens=len(tokens),                             # nombre de mots du document
            n_known=len(known),                               # dont mots connus du vocabulaire
        )

    def prediction_table(self, pred: Prediction) -> pd.DataFrame:
        """Détail du calcul pour chaque classe (affiché dans l'expander du bouton Testing)."""
        # Construire une ligne par classe pour suivre séparément les termes qui expliquent le
        # résultat.
        return pd.DataFrame(
            {
                "Class": [f"{c} — {n}" for c, n in zip(self.class_ids, self.class_names)],   # « 4 — Sport »
                # Contribution de la fréquence des articles de cette classe dans l'apprentissage.
                "log P(c)": pred.log_prior,
                # Contribution cumulée des mots connus du document dans cette classe.
                "Σ log P(w|c)": pred.log_likelihood,
                # Somme des deux colonnes précédentes, utilisée pour prendre la décision.
                "Score": pred.scores,
                # Probabilité de classe estimée pour le document après normalisation sur toutes les
                # classes.
                "P(c|d)": pred.posterior,
            }
        )
