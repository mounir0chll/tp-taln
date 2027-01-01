"""
TP3.py — logique du TP N°3 (N-Gram Language Model, Part 1)

Contenu :
  1. Chargement du dataset BBC News (dossier, .zip ou .csv)
  2. Prétraitement (tokenisation, stop-words, stemming Porter / Lancaster / Snowball)
  3. Génération des n-grammes (1 à 4) + fréquences + probabilités
  4. Modèle bigramme : P(w_i | w_{i-1}), probabilité d'une phrase, prédiction du mot suivant
  5. Génération de TOUTES les combinaisons (portée x normalisation x n)

Formules (hypothèse de Markov + règle de la chaîne) :
  Unigramme : P(w_i)           = C(w_i) / N
  N-gramme  : P(w_i | contexte) = C(contexte w_i) / sum_w C(contexte w)
  (pour un bigramme : P(w_i | w_{i-1}) = C(w_{i-1} w_i) / sum_w C(w_{i-1} w))
"""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import product

import pandas as pd

from corpus import cli, load as load_dataset
from preprocessing import STEMMERS, stem, tokenize_text, english_stopwords

STEMMER_NAMES = list(STEMMERS)
# Un mot contient des lettres anglaises et peut garder une apostrophe interne comme dans don't.
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")

def tokenize(text: str) -> list[str]:
    """Minuscules + extraction des mots (ponctuation et chiffres supprimés)."""
    # Uniformiser la casse et les deux apostrophes typographiques pour compter les mêmes formes
    # ensemble.
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    # Lire les correspondances de gauche à droite. Ce chemin ignore chiffres et ponctuation isolée.
    return _TOKEN_RE.findall(text)


def preprocess(
    text: str,
    normalize: bool = False,
    stemmer: str = "Porter",
    remove_stopwords: bool = False,
) -> list[str]:
    """
    Sans normalisation : minuscules + tokenisation uniquement.
    Avec normalisation : (+ suppression des stop-words si demandé) + stemming.
    """
    # Découper avant de filtrer afin de tester chaque mot entier.
    tokens = tokenize(text)
    # Ce chemin lie le retrait des mots vides à l'option de normalisation.
    if not normalize:
        # Conserver toutes les formes obtenues par tokenize, dans leur ordre initial.
        return tokens
    # Si demandé, retirer les mots fréquents peu informatifs avant de modifier leur orthographe.
    if remove_stopwords:
        # Une suppression rapproche les voisins du mot retiré et peut donc créer un nouveau
        # bigramme.
        tokens = [t for t in tokens if t not in english_stopwords()]
    # Remplacer chaque mot restant par sa racine selon l'algorithme choisi.
    return [stem(t, stemmer) for t in tokens]


def build_sequences(
    texts, normalize=False, stemmer="Porter", remove_stopwords=False
) -> list[list[str]]:
    """Une liste de tokens par article."""
    # La liste extérieure représente les articles. Chaque liste intérieure contient les mots d'un
    # article.
    return [preprocess(t, normalize, stemmer, remove_stopwords) for t in texts]


# --------------------------------------------------------------------------- #
# 3. N-grammes, fréquences, probabilités
# --------------------------------------------------------------------------- #

NGRAM_LABELS = {1: "Unigram", 2: "Bigram", 3: "Trigram", 4: "4-gram"}


def make_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    # La taille de la fenêtre doit permettre de lire au moins un mot.
    if n < 1:
        raise ValueError("n doit être >= 1")
    # Pour [a, b, c] et n = 2, zip aligne [a, b, c] avec [b, c] et produit (a, b), (b, c).
    # Il s'arrête dès que la dernière tranche est épuisée. Pour T mots, on obtient max(T − n + 1, 0)
    # fenêtres.
    return list(zip(*(tokens[i:] for i in range(n))))


def count_ngrams(
    sequences: list[list[str]], n: int, concat: bool = True
) -> Counter:
    """
    Compte les n-grammes.
    concat=True  : tous les articles sont mis bout à bout (un seul flux de tokens) ;
                   donne N - n + 1 n-grammes, comme dans les captures du TP
                   (186345 unigrammes -> 186343 trigrammes).
    concat=False : les n-grammes ne franchissent jamais la frontière d'un article.
    """
    # Chaque clé est un tuple de n mots. Sa valeur indique le nombre de fenêtres identiques.
    counts: Counter = Counter()
    # Choisir si une fenêtre peut franchir la limite entre deux articles.
    if concat:
        # Mettre bout à bout les articles en conservant l'ordre de lecture.
        flat = [tok for seq in sequences for tok in seq]
        # Ajouter 1 par fenêtre, y compris pour celles à cheval sur deux articles.
        counts.update(zip(*(flat[i:] for i in range(n))))
    # Traiter les articles séparément tout en gardant un compteur commun.
    else:
        # Recommencer la fenêtre au début de chaque article.
        for seq in sequences:
            # Un article de moins de n tokens n'ajoute aucune fenêtre complète.
            counts.update(zip(*(seq[i:] for i in range(n))))
    # Les répétitions figurent dans les valeurs du compteur, chaque forme possède une seule clé.
    return counts


def context_totals(counts: Counter, n: int) -> Counter:
    """sum_w C(contexte w) pour chaque contexte (= préfixe de n-1 mots)."""
    # Associer à chaque préfixe de longueur n − 1 le nombre de fois où il a une suite.
    ctx: Counter = Counter()
    # Lire une forme distincte et son effectif c.
    for gram, c in counts.items():
        # Enlever le dernier mot pour retrouver le contexte. Si (a,b) apparaît 3 fois et (a,c) 1
        # fois, le total après a vaut 4.
        ctx[gram[:-1]] += c
    # Ces sommes serviront de dénominateurs aux probabilités conditionnelles.
    return ctx


def ngram_table(counts: Counter, n: int) -> pd.DataFrame:
    """
    Tableau [n-gram, Frequency, Probability] trié par fréquence décroissante.
      n = 1 : P(w) = C(w) / N
      n > 1 : P(w_n | w_1..w_{n-1}) = C(w_1..w_n) / sum_w C(w_1..w_{n-1} w)
    """
    # Nommer la première colonne en fonction de la taille des fenêtres.
    label = NGRAM_LABELS[n]
    # Si aucune fenêtre n'est complète, garder les en-têtes sans faire de division.
    if not counts:
        return pd.DataFrame(columns=[label, "Frequency", "Probability P(Wn|W...)"])
    # Additionner tous les effectifs, répétitions comprises.
    total = sum(counts.values())
    # Un unigramme n'a aucun mot précédent à prendre en compte.
    if n == 1:
        # Pour chaque mot, utiliser le même dénominateur, le nombre total de tokens.
        denom = lambda gram: total  # noqa: E731
    else:
        # Pour n ≥ 2, regrouper les occurrences qui ont les mêmes n − 1 premiers mots.
        ctx = context_totals(counts, n)
        # Choisir le total du préfixe du n-gramme courant. Seules les occurrences suivies d'un mot
        # comptent.
        denom = lambda gram: ctx[gram[:-1]]  # noqa: E731
    # Le signe moins place les fréquences élevées en premier. Le tuple départage les ex æquo par
    # ordre alphabétique.
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    # Construire les trois colonnes à partir du même ordre pour aligner chaque forme et ses mesures.
    return pd.DataFrame(
        {
            # Réunir les mots du tuple pour l'affichage.
            label: [" ".join(g) for g, _ in items],
            # Conserver le nombre brut d'occurrences.
            "Frequency": [c for _, c in items],
            # Diviser la fréquence par le total adapté. Dans l'exemple précédent, P(b sachant a) =
            # 3/4 et P(c sachant a) = 1/4.
            "Probability P(Wn|W...)": [c / denom(g) for g, c in items],
        }
    )


def ngram_summary(counts: Counter) -> tuple[int, int]:
    """(nombre total de n-grammes, nombre de n-grammes uniques)."""
    # Avec les fenêtres (a,b), (b,a), (a,b), on compte 3 occurrences et 2 formes distinctes.
    return sum(counts.values()), len(counts)


# --------------------------------------------------------------------------- #
# 4. Modèle bigramme
# --------------------------------------------------------------------------- #

class BigramModel:
    """
    Modèle bigramme (Markov d'ordre 1) :
        P(w_1..w_m) = P(w_1) * prod_{i=2..m} P(w_i | w_{i-1})
        P(w_i | w_{i-1}) = C(w_{i-1} w_i) / sum_w C(w_{i-1} w)
    Lissage de Laplace (add-one) optionnel pour éviter les probabilités nulles :
        P(w_i | w_{i-1}) = (C(w_{i-1} w_i) + 1) / (sum_w C(w_{i-1} w) + V)
        P(w_1)           = (C(w_1) + 1) / (N + V)
    """

    def __init__(self, unigrams: Counter, bigrams: Counter):
        # Accéder aux fréquences des mots seuls pour estimer la probabilité initiale.
        self.unigrams = unigrams
        # Accéder aux fréquences des couples ordonnés pour estimer les transitions.
        self.bigrams = bigrams
        # N compte chaque occurrence, même si son mot a déjà été rencontré.
        self.N = sum(unigrams.values())
        # V compte les mots distincts, donc le nombre de choix dans le vocabulaire.
        self.V = len(unigrams)
        # sum_w C(w_prev w) pour chaque mot précédent
        # Préparer le total des transitions qui partent de chaque mot.
        self.prev_totals: Counter = Counter()
        # Pour chaque premier mot, indexer ses successeurs avec leurs effectifs.
        self.followers: dict[str, Counter] = {}
        # Décomposer le couple en prédécesseur w1 et successeur w2.
        for (w1, w2), c in bigrams.items():
            # Ajouter c transitions au total sortant de w1. Un w1 en toute fin de séquence n'a pas
            # de successeur.
            self.prev_totals[w1] += c
            # Créer le compteur de w1 au premier passage, puis enregistrer le compte déjà agrégé de
            # w2.
            self.followers.setdefault(w1, Counter())[w2] = c

    @classmethod
    def from_sequences(cls, sequences, concat: bool = True) -> "BigramModel":
        # Déballer chaque tuple à un élément pour utiliser directement le mot comme clé.
        uni = Counter({g[0]: c for g, c in count_ngrams(sequences, 1, concat).items()})
        # Construire les couples avec la même convention de frontière que les mots seuls.
        bi = count_ngrams(sequences, 2, concat)
        # Calculer les totaux et les index dans le constructeur ci-dessus.
        return cls(uni, bi)

    # -- probabilités élémentaires ------------------------------------------ #
    def p_unigram(self, w: str, laplace: bool = False) -> float:
        # Le lissage de Laplace attribue une occurrence fictive à chaque mot du vocabulaire.
        if laplace:
            # Ajouter 1 au compte de w et V au total. Pour N = 10, V = 4 et deux occurrences, on
            # obtient 3/14.
            return (self.unigrams.get(w, 0) + 1) / (self.N + self.V)
        # Sans lissage, diviser le compte réel par N. Par convention, renvoyer 0 si le corpus est
        # vide.
        return self.unigrams.get(w, 0) / self.N if self.N else 0.0

    def p_bigram(self, prev: str, w: str, laplace: bool = False) -> float:
        # Numérateur du calcul conditionnel, soit le nombre de transitions prev → w observées.
        num = self.bigrams.get((prev, w), 0)
        # Dénominateur, soit le nombre de transitions prev → n'importe quel successeur.
        den = self.prev_totals.get(prev, 0)
        # Avec le lissage, même un couple absent peut recevoir une probabilité positive.
        if laplace:
            # Pour 3 transitions sur 4 et V = 5, Laplace donne (3 + 1)/(4 + 5) = 4/9.
            return (num + 1) / (den + self.V)
        # Sans successeur observé, éviter une division par zéro. Sinon, utiliser la fréquence
        # relative.
        return num / den if den else 0.0

    # -- phrase ---------------------------------------------------------------- #
    def sentence_probability(self, tokens: list[str], laplace: bool = False) -> dict:
        """
        Probabilité d'une phrase (liste de tokens déjà prétraités).
        Retourne le détail de chaque facteur, le produit et le log10.
        """
        # La décomposition commence par un premier mot et exige donc une séquence non vide.
        if not tokens:
            # La convention choisie associe au cas vide une probabilité nulle et un logarithme de
            # −∞.
            return {"steps": [], "probability": 0.0, "log10": float("-inf")}
        # Mémoriser chaque facteur pour permettre une vérification manuelle dans le tableau.
        steps = []
        # Estimer P(w₁) par sa fréquence d'unigramme, puisqu'il n'y a pas de précédent.
        p = self.p_unigram(tokens[0], laplace)
        # Inscrire la formule numérique du premier facteur avec ou sans lissage.
        steps.append(
            {
                "Terme": f"P({tokens[0]})",
                "Calcul": (
                    f"{self.unigrams.get(tokens[0], 0)} / {self.N}"
                    if not laplace
                    else f"({self.unigrams.get(tokens[0], 0)}+1) / ({self.N}+{self.V})"
                ),
                "Probabilité": p,
            }
        )
        # Initialiser le produit avec P(w₁).
        prob = p
        # Les listes décalées d'un mot donnent les couples (w₁,w₂), (w₂,w₃), etc.
        for prev, w in zip(tokens, tokens[1:]):
            # Estimer la probabilité du nouveau mot à partir de son seul voisin de gauche.
            q = self.p_bigram(prev, w, laplace)
            # Retrouver le nombre d'occurrences du couple pour afficher le numérateur.
            num = self.bigrams.get((prev, w), 0)
            # Retrouver le nombre total de suites de prev pour afficher le dénominateur.
            den = self.prev_totals.get(prev, 0)
            # Garder la formule et sa valeur q avant de mettre à jour le produit.
            steps.append(
                {
                    "Terme": f"P({w} | {prev})",
                    "Calcul": (
                        f"{num} / {den}"
                        if not laplace
                        else f"({num}+1) / ({den}+{self.V})"
                    ),
                    "Probabilité": q,
                }
            )
            # Par exemple, si P(a) = 0,2 et P(b sachant a) = 0,5, le produit pour « a b » vaut 0,1.
            prob *= q
        # log10 calculé par somme des logs (stable pour les longues phrases)
        # Un seul facteur nul annule le produit de toute la phrase.
        if any(s["Probabilité"] == 0 for s in steps):
            # Représenter log₁₀(0) par sa limite pour éviter une erreur de domaine.
            log10 = float("-inf")
        else:
            # Additionner les logarithmes des facteurs conserve l'information même si un très petit
            # produit s'arrondit à zéro.
            log10 = sum(math.log10(s["Probabilité"]) for s in steps)
        # Renvoyer la décomposition, le produit et son logarithme décimal.
        return {"steps": steps, "probability": prob, "log10": log10}

    # -- prédiction du mot suivant ------------------------------------------ #
    def next_words(self, prev: str, k: int = 10) -> pd.DataFrame:
        """Top-k des mots suivant `prev` avec P(w | prev)."""
        # Limiter la recherche aux mots réellement observés après prev.
        foll = self.followers.get(prev)
        cols = ["Next word", "Frequency", "P(w | prev)"]
        # Si prev est inconnu ou toujours en fin de séquence, aucun candidat n'est disponible.
        if not foll:
            return pd.DataFrame(columns=cols)
        # Garder tous les successeurs dans le dénominateur, y compris ceux hors du classement.
        den = self.prev_totals[prev]
        # Comme le dénominateur est commun, les k fréquences maximales donnent les k meilleures
        # probabilités.
        top = sorted(foll.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return pd.DataFrame(
            {
                # Extraire les candidats dans l'ordre du classement.
                cols[0]: [w for w, _ in top],
                # Associer à chacun son nombre d'apparitions après prev.
                cols[1]: [c for _, c in top],
                # La somme des probabilités affichées peut être inférieure à 1 si k exclut certains
                # mots.
                cols[2]: [c / den for _, c in top],
            }
        )


# --------------------------------------------------------------------------- #
# 5. Toutes les combinaisons
# --------------------------------------------------------------------------- #

def normalization_variants(include_stopword_variants: bool = True):
    """
    Variantes de normalisation :
      Aucune ; puis Porter / Lancaster / Snowball (avec et sans stop-words).
    Retourne [(libellé, normalize, stemmer, remove_stopwords), ...]
    """
    # Commencer par le témoin sans racinisation. Le nom Porter est ignoré quand le booléen vaut
    # False.
    variants = [("Sans normalisation", False, "Porter", False)]
    # Répéter la comparaison pour chaque algorithme disponible.
    for name in STEMMER_NAMES:
        # Tester d'abord la racinisation seule.
        variants.append((f"{name}", True, name, False))
        # Ajouter éventuellement une seconde version par algorithme.
        if include_stopword_variants:
            # Le dernier booléen active le retrait des mots vides avant racinisation.
            variants.append((f"{name} + sans stop-words", True, name, True))
    # Avec trois algorithmes et les deux versions, on obtient 1 + 3 × 2 = 7 configurations.
    return variants


def all_combinations(
    scopes: dict[str, list[str]],
    ns=(1, 2, 3, 4),
    concat: bool = True,
    include_stopword_variants: bool = True,
    progress=None,
) -> pd.DataFrame:
    """
    scopes : {nom de portée -> liste de textes}
             ex. {"Entire dataset": [...], "business": [...], "business / 001": [...]}
    Calcule, pour chaque (portée x normalisation x n) : total, uniques et n-gramme le plus fréquent.
    """
    # Construire la liste des traitements à comparer.
    variants = normalization_variants(include_stopword_variants)
    # Former tous les couples (sélection de documents, traitement).
    jobs = list(product(scopes.items(), variants))
    # Accumuler une ligne par combinaison et par ordre n.
    rows = []
    # Décomposer chaque configuration et garder son indice pour la progression.
    for idx, ((scope_name, texts), (label, norm, stm, stop)) in enumerate(jobs):
        # Préparer une seule fois les mots réutilisés pour tous les ordres.
        seqs = build_sequences(texts, norm, stm, stop)
        # Faire varier la taille de la fenêtre sur les mêmes séquences.
        for n in ns:
            # Recompter les fenêtres pour cet ordre et cette convention de concaténation.
            counts = count_ngrams(seqs, n, concat)
            # Séparer la quantité de fenêtres du nombre de formes différentes.
            total, uniq = ngram_summary(counts)
            # Un maximum existe uniquement si au moins une fenêtre a été produite.
            if counts:
                # Minimiser −fréquence revient à maximiser la fréquence. En cas d'égalité, garder la
                # première forme alphabétique.
                top_gram, top_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                # Afficher le tuple gagnant sous forme de texte.
                top = " ".join(top_gram)
            else:
                # Signaler qu'aucune forme de longueur n n'a pu être obtenue.
                top, top_freq = "", 0
            # Associer les résultats à leurs paramètres pour comparer les lignes du tableau.
            rows.append(
                {
                    "Scope": scope_name,
                    "Normalization": label,
                    "N-gram": NGRAM_LABELS[n],
                    "Total": total,
                    "Unique": uniq,
                    "Most frequent": top,
                    "Freq": top_freq,
                }
            )
        if progress:
            # L'indice commence à zéro, donc idx + 1 est le nombre de configurations terminées.
            progress((idx + 1) / len(jobs))
    # Réunir toutes les lignes dans un tableau comparatif.
    return pd.DataFrame(rows)


def marked_sequences(texts, algo=None, remove_stop=False):
    """Même vocabulaire et mêmes frontières que le TP1."""
    # Dans ce chemin avec balises, le filtrage peut aussi être utilisé sans racinisation.
    excluded = english_stopwords() if remove_stop else set()
    # Découper en phrases balisées, filtrer les tokens, puis appliquer la racinisation si demandée.
    # La fonction stem préserve les balises.
    return [[stem(t, algo) if algo else t for t in tokenize_text(text) if t not in excluded]
            # Conserver une liste par article jusqu'au choix de concaténation.
            for text in texts]


def run(df, folder, algo=None, n=2, concat=True, remove_stop=False, marked=True):
    # L'interface prévoit uniquement les ordres 1 à 4.
    if n not in range(1, 5):
        raise ValueError("Ordre attendu entre 1 et 4.")
    # Le paramètre marked détermine si les limites de phrases deviennent des tokens.
    if marked:
        # Inclure <s> et </s> dans les fenêtres, donc aussi dans les fréquences.
        seq = marked_sequences(df.text, algo, remove_stop)
    else:
        # Utiliser le découpage simple. Ici, la présence d'un algorithme active la normalisation.
        seq = build_sequences(df.text, bool(algo), algo or "Porter", remove_stop)
    # Compter les n-grammes sur les séquences choisies.
    counts = count_ngrams(seq, n, concat)
    # Transformer les comptes en fréquences et probabilités lisibles.
    table = ngram_table(counts, n)
    table.to_csv(folder / f"{n}gram.csv", index=False)
    # Le tableau contient une ligne par forme. Le second résultat compte toutes les occurrences.
    return table, sum(counts.values())


if __name__ == "__main__":
    data, out, method = cli("TP3")
    for order in range(1, 5):
        table, total = run(data, out, method, order)
        print(order, total, "occurrences,", len(table), "formes")
