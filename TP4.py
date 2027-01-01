"""
TP4.py — TP N°4 : N-Gram Language Model (Part 2)

  I.  Estimation du mot suivant
        - 1 mot saisi        : modèle bigramme            P(w | w_{i-1})
        - >= 2 mots saisis   : interpolation bigramme + trigramme
              P(w | w_{i-2}, w_{i-1}) = λ1 · P_bi(w | w_{i-1}) + λ2 · P_tri(w | w_{i-2}, w_{i-1})
              avec λ1 + λ2 = 1
  II. Estimation de la séquence entière la plus probable
        - toutes les combinaisons (permutations) des mots saisis
        - P(w_1..w_n) = prod_k P(w_k | w_{k-1})  (modèle bigramme, sans <s> ni </s>)
        - la combinaison de plus forte probabilité est la séquence la plus probable

Le corpus est découpé en phrases ; chaque phrase est encadrée par <s> et </s>
(c'est pourquoi « </s> » peut apparaître comme mot suivant).
Ce fichier est autonome (il n'a pas besoin du code du TP3).
"""


import csv
import gzip
import heapq
import math
from collections import Counter

import pandas as pd
from corpus import cli
from preprocessing import stem, words, split_into_sentences, english_stopwords

# Ces deux symboles représentent les limites d'une phrase lors du comptage des transitions.
START, END = "<s>", "</s>"


def split_sentences(text):
    # Repérer les frontières avant de retirer la ponctuation pour séparer les phrases successives.
    return split_into_sentences(text, keep_punctuation=True)


def tokenize(text):
    # Récupérer les mots en minuscules sans les marques de fin de phrase.
    return words(text)


def preprocess_words(
    text: str, normalize: bool = False, stemmer: str = "Porter", remove_stopwords: bool = False
) -> list[str]:
    """Prétraitement d'un texte (corpus ou saisie utilisateur) : minuscules, mots, [stop-words, stemming]."""
    # Découper le texte avec les mêmes règles pour le corpus et la saisie.
    tokens = tokenize(text)
    # La désactivation de la normalisation court-circuite aussi le filtrage des mots vides.
    if not normalize:
        # Conserver les mots dans leur ordre d'apparition.
        return tokens
    # Choisir si les mots vides doivent encore participer aux transitions.
    if remove_stopwords:
        # Filtrer avant la racinisation pour comparer les formes aux entrées du dictionnaire.
        tokens = [t for t in tokens if t not in english_stopwords()]
    # Convertir chaque forme restante en sa racine.
    return [stem(t, stemmer) for t in tokens]


def build_sentences(
    texts, normalize: bool = False, stemmer: str = "Porter", remove_stopwords: bool = False
) -> list[list[str]]:
    """Liste de phrases, chacune = liste de mots (sans <s> ni </s>), phrases vides ignorées."""
    # Chaque élément contiendra les mots d'une seule phrase.
    sentences = []
    # Parcourir séparément les articles sélectionnés.
    for text in texts:
        # Recommencer le contexte à chaque phrase pour éviter une transition artificielle entre
        # phrases.
        for sent in split_sentences(text):
            # Appliquer les options de normalisation à cette phrase.
            toks = preprocess_words(sent, normalize, stemmer, remove_stopwords)
            # Une phrase peut devenir vide après filtrage.
            if toks:
                # Conserver sa liste de tokens comme unité de comptage.
                sentences.append(toks)
    # Renvoyer une liste de listes prête pour le constructeur du modèle.
    return sentences


# --------------------------------------------------------------------------- #
# 3. Modèle de langage (unigramme / bigramme / trigramme)
# --------------------------------------------------------------------------- #

def distinct_orders(words):
    """Une branche par mot disponible, même quand le mot se répète."""
    # Compter les exemplaires disponibles de chaque mot. Pour [a, a, b], on a deux a et un b.
    remaining = Counter(words)
    # Construire l'ordre proposé de gauche à droite dans cette liste temporaire.
    prefix = []

    def visit():
        # Lorsque la proposition atteint la longueur d'origine, tous les exemplaires ont été
        # utilisés.
        if len(prefix) == len(words):
            # Produire une copie immuable car le préfixe sera ensuite modifié.
            yield tuple(prefix)
            # Terminer cette branche pour essayer un autre choix au niveau précédent.
            return
        # Essayer chaque mot distinct une seule fois à cette position. Ainsi les deux a ne
        # produisent pas de doublons.
        for word in remaining:
            # Un candidat doit avoir au moins un exemplaire disponible.
            if remaining[word]:
                # Réserver un exemplaire pour la position actuelle.
                remaining[word] -= 1
                # Placer le mot à droite du préfixe.
                prefix.append(word)
                # Explorer tous les suffixes possibles avec le stock restant.
                yield from visit()
                # Retirer le dernier choix pour revenir au préfixe initial.
                prefix.pop()
                # Rendre l'exemplaire disponible pour la branche suivante.
                remaining[word] += 1

    # Démarrer avec le préfixe vide. [a, a, b] donne exactement aab, aba et baa.
    yield from visit()


class NGramLM:
    """
    Compte les unigrammes, bigrammes et trigrammes d'un corpus de phrases.
    Chaque phrase est encadrée : <s> w_1 ... w_n </s>.

      P_bi(w | v)     = C(v w)   / sum_x C(v x)
      P_tri(w | u, v) = C(u v w) / sum_x C(u v x)
    """

    def __init__(self, sentences: list[list[str]]):
        # Compter les mots du corpus sans les deux symboles de frontière.
        self.uni: Counter = Counter()   # mots réels uniquement (sans <s>, </s>)
        # Compter les couples ordonnés de tokens voisins.
        self.bi: Counter = Counter()
        # Compter les suites de trois tokens voisins.
        self.tri: Counter = Counter()
        # Traiter une phrase à la fois pour conserver les frontières.
        for sent in sentences:
            # Par exemple, [a, b] devient [<s>, a, b, </s>].
            padded = [START, *sent, END]
            # Ajouter uniquement a et b aux comptes des unigrammes dans cet exemple.
            self.uni.update(sent)
            # Décaler la liste d'un cran pour compter (<s>,a), (a,b) et (b,</s>).
            self.bi.update(zip(padded, padded[1:]))
            # Avec deux décalages, on obtient (<s>,a,b) et (a,b,</s>).
            self.tri.update(zip(padded, padded[1:], padded[2:]))

        # N est le nombre de mots lus, avec répétitions et hors balises.
        self.N = sum(self.uni.values())          # nombre de mots (hors marqueurs)
        # V est la taille du vocabulaire lexical utilisé pour le lissage.
        self.V = len(self.uni)                   # taille du vocabulaire
        # Garder le nombre de phrases traitées.
        self.n_sentences = len(sentences)

        # contextes et suiveurs, pour calculer / énumérer rapidement
        # Pour chaque mot v, totaliser les transitions ayant v comme premier élément.
        self.bi_ctx: Counter = Counter()
        # Pour chaque couple (u,v), totaliser les trigrammes commençant par ce couple.
        self.tri_ctx: Counter = Counter()
        # Indexer les successeurs w et leurs fréquences par mot précédent v.
        self.bi_next: dict[str, dict[str, int]] = {}
        # Faire de même en utilisant un couple de mots comme clé.
        self.tri_next: dict[tuple[str, str], dict[str, int]] = {}
        # Lire chaque bigramme distinct avec son effectif c.
        for (v, w), c in self.bi.items():
            # Additionner les comptes pour toutes les suites de v, fin de phrase comprise.
            self.bi_ctx[v] += c
            # Garder le détail par successeur pour la prédiction.
            self.bi_next.setdefault(v, {})[w] = c
        # Lire chaque trigramme distinct et son effectif.
        for (u, v, w), c in self.tri.items():
            # Additionner les comptes pour toutes les suites du contexte (u,v).
            self.tri_ctx[(u, v)] += c
            # Mémoriser la fréquence de w après ce contexte exact.
            self.tri_next.setdefault((u, v), {})[w] = c

    # -- probabilités élémentaires ------------------------------------------ #
    def p_bi(self, v: str, w: str) -> float:
        # Le dénominateur compte toutes les transitions qui partent du mot v.
        den = self.bi_ctx.get(v, 0)
        # Diviser le compte du couple (v,w) par ce total. Renvoyer zéro si le couple ou le contexte
        # est absent.
        return self.bi.get((v, w), 0) / den if den else 0.0

    def p_tri(self, u: str, v: str, w: str) -> float:
        # Cette fois le dénominateur porte sur les suites des deux mots u puis v.
        den = self.tri_ctx.get((u, v), 0)
        # Diviser le compte de (u,v,w) par le total des suites de (u,v), avec zéro pour un contexte
        # inconnu.
        return self.tri.get((u, v, w), 0) / den if den else 0.0

    # ----------------------------------------------------------------------- #
    # I. Estimation du mot suivant
    # ----------------------------------------------------------------------- #
    def next_word(self, context: list[str], lambda1: float = 0.5, k: int = 5) -> pd.DataFrame:
        """
        Top-k des mots suivants.
          - len(context) == 1 : bigramme seul                 (cas 1)
          - len(context) >= 2 : λ1·P_bi + λ2·P_tri, λ2 = 1-λ1 (cas 2, deux derniers mots)
        Colonnes : Next word, P_bigram, P_trigram, P (probabilité retenue).
        """
        # Il faut au minimum un mot v pour consulter les bigrammes.
        if not context:
            raise ValueError("Le contexte est vide.")
        # Les poids λ₁ et 1 − λ₁ doivent tous deux être compris entre 0 et 1.
        if not 0.0 <= lambda1 <= 1.0:
            raise ValueError("λ1 doit être dans [0, 1].")
        # Préparer les colonnes des deux estimations et du score final.
        cols = ["Next word", "P_bigram", "P_trigram", "P"]
        # Un modèle bigramme utilise seulement le dernier mot saisi.
        v = context[-1]
        # Chercher les successeurs observés de v, ou un dictionnaire vide si v est inconnu.
        bi_next = self.bi_next.get(v, {})

        # Avec un seul mot, le contexte requis pour le trigramme est incomplet.
        if len(context) == 1:
            # Compter toutes les suites du mot fourni.
            den = self.bi_ctx.get(v, 0)
            # La probabilité finale est celle du bigramme. None indique que le trigramme n'a pas été
            # évalué.
            rows = [(w, c / den, None, c / den) for w, c in bi_next.items()]
        else:
            # Si le contexte est plus long, garder aussi l'avant-dernier mot. Les mots plus anciens
            # ne sont pas utilisés.
            u = context[-2]
            # Retrouver les candidats après les deux derniers mots.
            tri_next = self.tri_next.get((u, v), {})
            # Le poids trigramme complète le poids bigramme pour obtenir une somme de 1.
            lambda2 = 1.0 - lambda1
            # Préparer une ligne par suite possible.
            rows = []
            # Réunir les deux ensembles de candidats sans compter deux fois les mots communs.
            for w in set(bi_next) | set(tri_next):       # candidats : suiveurs du bigramme ou du trigramme
                # Sur « a b c. d b f. », b est suivi une fois de c et une fois de f. Pour c, pb =
                # 1/2.
                pb = self.p_bi(v, w)
                # Dans le même exemple, a b est toujours suivi de c. Pour c, pt = 1.
                pt = self.p_tri(u, v, w)
                # Si λ₁ = 0,4, le score de c vaut 0,4 × 0,5 + 0,6 × 1 = 0,8. Si (u,v) est inconnu,
                # pt vaut 0 et le code garde λ₁ × pb sans renormalisation.
                rows.append((w, pb, pt, lambda1 * pb + lambda2 * pt))

        # Trier d'abord sur le score décroissant, puis sur le mot si les scores sont égaux.
        rows.sort(key=lambda r: (-r[3], r[0]))
        # Conserver au plus k lignes. Leurs scores gardent les valeurs calculées avant la sélection.
        return pd.DataFrame(rows[:k], columns=cols)

    # ----------------------------------------------------------------------- #
    # II. Estimation de la séquence entière
    # ----------------------------------------------------------------------- #
    def sequence_probability(
        self, words: list[str], include_first: bool = False, laplace: bool = False
    ) -> float:
        """
        P(w_1..w_n) = prod_{k=2..n} P(w_k | w_{k-1})     (modèle bigramme, sans <s> ni </s>)
        include_first=True : multiplie en plus par P(w_1) = C(w_1)/N (unigramme).
        laplace=True       : add-one, P(w_k | w_{k-1}) = (C+1) / (C(w_{k-1}) + V + 1)
                             (V+1 : le vocabulaire plus </s>), pour éviter les probabilités nulles.
        """
        # Définir explicitement le résultat d'une séquence vide.
        if not words:
            return 0.0
        # Commencer à 1, élément neutre de la multiplication. Sans facteur initial, un mot isolé
        # garde ce score.
        p = 1.0
        # Choisir si la fréquence propre du premier mot doit influencer la comparaison des ordres.
        if include_first:
            # Insérer le facteur P(w₁) une seule fois si l'option est active.
            p *= (
                # Laplace ajoute une occurrence par mot du vocabulaire lexical, donc V occurrences
                # au total.
                (self.uni.get(words[0], 0) + 1) / (self.N + self.V)
                if laplace
                # Sans lissage, employer la fréquence observée du premier mot sur les N tokens.
                else (self.uni.get(words[0], 0) / self.N if self.N else 0.0)
            )
        # Parcourir seulement les couples internes à l'ordre proposé, sans ajouter de frontières.
        for v, w in zip(words, words[1:]):
            # Choisir la formule de chaque transition.
            if laplace:
                # Après v, les V mots et </s> sont des suites possibles. Ajouter 1 au couple et V +
                # 1 au total sortant.
                p *= (self.bi.get((v, w), 0) + 1) / (self.bi_ctx.get(v, 0) + self.V + 1)
            else:
                # Multiplier par la probabilité empirique de w après v.
                p *= self.p_bi(v, w)
            # Un produit nul restera nul même si les transitions suivantes sont probables.
            if p == 0.0:
                # Arrêter le calcul dès ce point.
                return 0.0
        # Pour [a, b, c] sans facteur initial, le score est P(b sachant a) × P(c sachant b).
        return p

    def rank_permutations(
        self,
        words: list[str],
        top: int = 10,
        include_first: bool = False,
        laplace: bool = False,
        max_words: int = 8,
    ) -> pd.DataFrame:
        """
        Génère toutes les combinaisons (permutations distinctes) des mots saisis,
        calcule la probabilité de chacune et renvoie les `top` meilleures.
        """
        # Le nombre d'ordres peut atteindre n! lorsque tous les mots diffèrent. Limiter la version
        # qui garde tout en mémoire.
        if len(words) > max_words:
            raise ValueError(
                f"Trop de mots ({len(words)}) : {math.factorial(len(words))} combinaisons. "
                f"Maximum autorisé : {max_words} mots."
            )
        # Générer les ordres uniques en tenant compte des répétitions.
        seen = distinct_orders(words)
        # Pour chaque ordre, calculer le produit de ses probabilités de transition avec les options
        # choisies.
        rows = [(" ".join(p), self.sequence_probability(list(p), include_first, laplace)) for p in seen]
        # Classer les phrases par probabilité décroissante.
        rows.sort(key=lambda r: -r[1])                   # tri stable : à égalité, ordre d'origine
        # Ne garder que les premières lignes demandées.
        df = pd.DataFrame(rows[:top], columns=["Sequence", "Probability"])
        # Le logarithme décimal rend les petits scores lisibles. Un score déjà nul donne −∞.
        df["log10 P"] = df["Probability"].map(lambda x: math.log10(x) if x > 0 else float("-inf"))
        # Mémoriser le nombre d'ordres réellement évalués avant la sélection des meilleurs.
        df.attrs["n_combinations"] = len(rows)
        # Renvoyer le classement et son nombre total de combinaisons.
        return df


def export_permutations(model, tokens, folder, first, laplace):
    """Écrire chaque résultat en flux, garder les 500 meilleurs pour l’écran."""
    # Pour les longues séquences, écrire les permutations au fur et à mesure dans un fichier
    # compressé.
    with gzip.open(folder / "permutations.csv.gz", "wt", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sequence", "Probability", "log10 P"])
        # Compter toutes les lignes produites, y compris celles qui sortiront du classement affiché.
        total = 0

        def scored():
            # Mettre à jour le compteur de la fonction englobante.
            nonlocal total
            # Demander un seul ordre à la fois au générateur.
            for order in distinct_orders(tokens):
                # Évaluer cet ordre avec la même formule que dans le classement en mémoire.
                p = model.sequence_probability(order, first, laplace)
                # Associer à la phrase sa probabilité et son logarithme, avec −∞ pour zéro.
                row = (" ".join(order), p, math.log10(p) if p else -math.inf)
                # Enregistrer chaque résultat avant de passer au suivant.
                writer.writerow(row)
                # Incrémenter le nombre d'ordres exportés.
                total += 1
                # Fournir la ligne au classement sans accumuler la totalité des lignes.
                yield row

        # Conserver au plus 500 meilleurs scores en mémoire. Tous les ordres restent à évaluer, donc
        # le temps peut encore croître comme n!.
        best = heapq.nlargest(500, scored(), key=lambda item: item[1])
    # Construire le tableau d'aperçu à partir des seuls meilleurs résultats.
    table = pd.DataFrame(best, columns=["Sequence", "Probability", "log10 P"])
    # Joindre le nombre total de permutations écrites sur disque.
    table.attrs["n_combinations"] = total
    return table


def run(df, folder, algo=None, phrase="Manchester United", weight=0.5, k=10,
        reorder=False, first=False, laplace=False, remove_stop=False):
    # Utiliser exactement la même normalisation pour la saisie et le corpus.
    params = (bool(algo), algo or "Porter", remove_stop)
    # Transformer la saisie en mots à compléter ou à remettre dans l'ordre.
    tokens = preprocess_words(phrase, *params)
    # Vérifier qu'au moins un mot a survécu au filtrage.
    if not tokens:
        raise ValueError("Saisir au moins un mot.")
    # Estimer les comptes et les index à partir de toutes les phrases sélectionnées.
    model = NGramLM(build_sentences(df.text, *params))
    # Sélectionner le problème de remise en ordre.
    if reorder:
        # Au-delà de huit mots, passer à l'export progressif pour limiter la mémoire.
        if len(tokens) > 8:
            # Renvoyer l'aperçu des meilleurs ordres et laisser les résultats complets dans le
            # fichier compressé.
            return export_permutations(model, tokens, folder, first, laplace)
        # Demander jusqu'à n! lignes pour inclure tous les ordres distincts, même quand il y a des
        # répétitions.
        table = model.rank_permutations(tokens, top=math.factorial(len(tokens)), include_first=first, laplace=laplace)
        filename = "permutations.csv"
    else:
        # En mode prédiction, combiner les probabilités des deux modèles pour classer les suites.
        table = model.next_word(tokens, weight, k)
        # Écarter les candidats de score nul, par exemple si seul le trigramme pèse et que le
        # contexte est inconnu.
        table = table[table.P > 0]
        filename = "candidats.csv"
    table.to_csv(folder / filename, index=False)
    return table


if __name__ == "__main__":
    data, out, method = cli("TP4")
    print(run(data, out, method))
    print(run(data, out, method, "Manchester manager United", reorder=True))
