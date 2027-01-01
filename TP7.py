"""TP7 — Word Embedding, Part 1. Construction des exemples Skip-Gram."""
from collections import Counter
import gzip
import json

import numpy as np
import pandas as pd
from corpus import cli, sentences

# Paramètres des captures du TP7 et du TP8. Le petit exemple à k = 2 illustre
# le tirage, tandis que l'entraînement demandé emploie cinq négatifs.
WINDOW, NEGATIVES, ALPHA = 2, 5, 0.75


def positives(lines, ids, window):
    """Chaque position contribue dans les deux directions, sans franchir de phrase."""
    # Traiter chaque phrase séparément. Le dernier mot d'une phrase ne voit jamais le premier de la
    # suivante.
    for line in lines:
        # Remplacer les mots par leurs numéros dans le vocabulaire en gardant l'ordre et les
        # répétitions.
        seq = [ids[w] for w in line]
        # Faire jouer à chaque position i le rôle de centre. center contient l'identifiant du mot à
        # cet endroit.
        for i, center in enumerate(seq):
            # La fenêtre va de i − L à i + L inclus. max et min la limitent à la phrase. Le +1
            # compense la borne droite exclue de range.
            for j in range(max(0, i-window), min(len(seq), i+window+1)):
                # Exclure la position centrale elle-même. Deux positions différentes peuvent
                # contenir le même mot.
                if j != i:
                    # Produire un exemple positif dirigé (centre, voisin). Avec cinq mots et L = 2,
                    # les centres ont 2, 3, 4, 3 et 2 voisins, soit 14 couples.
                    yield center, seq[j]


def sample_noise(pairs, cdf, k, rng):
    # Inversion de la fonction de répartition puis rejet de w et de c_pos.
    # Pour N couples positifs, prévoir un tableau de N lignes et k colonnes, soit N × k contextes
    # négatifs.
    shape = (len(pairs), k)
    # Tirer des nombres uniformes dans [0, 1[ puis chercher le premier cumul strictement supérieur à
    # chaque tirage. Pour les cumuls [0,2 / 0,7 / 1], 0,6 donne l'indice 1.
    noise = np.searchsorted(cdf, rng.random(shape), side="right")
    # Un tirage peut retomber sur le centre ou son voisin positif. Répéter le contrôle après chaque
    # correction.
    while True:
        # Comparer les k tirages de chaque ligne à ses deux identifiants. Les tranches de forme (N,
        # 1) se répètent sur k colonnes. Le OU marque les cases à retirer.
        bad = (noise == pairs[:, :1]) | (noise == pairs[:, 1:2])
        # S'il ne reste aucune case interdite, toutes les lignes sont prêtes.
        if not bad.any():
            # Les tirages sont avec remise. Un négatif peut se répéter ou être un voisin positif
            # d'un autre couple.
            return noise
        # Compter les cases rejetées et refaire uniquement ces tirages. Les tirages acceptés restent
        # en place.
        noise[bad] = np.searchsorted(cdf, rng.random(bad.sum()), side="right")


def triples(groups):
    """Une ligne compacte [centre, positif, bruit1, ...] donne K+1 triplets."""
    # Lire N, le nombre de couples positifs, et la largeur k + 2 de chaque groupe compact.
    n, width = groups.shape
    # Réserver N × (k + 1) exemples de trois entiers. Les étiquettes valent initialement 0, la
    # classe négative.
    data = np.zeros((n, width-1, 3), dtype=np.int32)
    # Recopier l'identifiant du centre devant chacun de ses k + 1 contextes.
    data[:, :, 0] = groups[:, :1]
    # Placer le vrai voisin en premier, puis les k mots tirés comme bruit.
    data[:, :, 1] = groups[:, 1:]
    # Attribuer 1 au seul couple positif de chaque groupe. Les k autres conservent 0.
    data[:, 0, 2] = 1
    # Aplatir les deux premiers axes. Avec 14 couples et k = 2, on passe de 14 groupes de largeur 4
    # à 42 triplets, dont 28 négatifs.
    return data.reshape(-1, 3)


def run(df, folder, algo=None, window=WINDOW, k=NEGATIVES, alpha=ALPHA, seed=42):
    # Il faut une fenêtre non vide, au moins un négatif et un exposant entre les cas uniforme et
    # empirique.
    if window < 1 or k < 1 or not 0 <= alpha <= 1:
        raise ValueError("L et K positifs, alpha entre 0 et 1.")
    # Matérialiser les phrases pour les parcourir une fois pour les fréquences, puis une autre pour
    # les couples.
    lines = list(sentences(df, algo))
    # Compter toutes les occurrences, y compris les mots isolés qui ne fourniront aucun couple
    # positif.
    counts = Counter(w for line in lines for w in line)
    # Trois formes garantissent un choix possible après exclusion de deux mots. Une phrase de
    # longueur ≥ 2 garantit au moins un couple.
    if len(counts) < 3 or not any(len(line) > 1 for line in lines):
        raise ValueError("Il faut au moins trois mots distincts et une phrase de deux mots ou plus.")
    # Fixer un ordre alphabétique reproductible pour les lignes du vocabulaire.
    vocab = sorted(counts)
    # Attribuer les identifiants de 0 à V − 1. Le TP8 réutilisera ce même ordre pour W et C.
    ids = {word: i for i, word in enumerate(vocab)}
    # Ranger les fréquences brutes dans un vecteur de longueur V, une valeur par identifiant.
    freq = np.array([counts[w] for w in vocab])
    # Élever chaque fréquence à la puissance α. Pour α = 0,75, des comptes de 16 et 1 donnent des
    # poids de 8 et 1. Les mots rares gagnent du poids relatif.
    weights = freq ** alpha
    # Diviser chaque poids par la somme de tous les poids. On obtient la loi de tirage avant rejet,
    # de somme 1.
    prob = weights / weights.sum()
    # Cumuler les probabilités. La largeur de l'intervalle attribué au mot i est sa probabilité de
    # tirage.
    cdf = prob.cumsum()
    # Fixer exactement la dernière borne à 1 malgré les arrondis pour éviter de produire l'indice V.
    cdf[-1] = 1.0
    # Aligner les mots, leurs identifiants et leurs statistiques sur les mêmes lignes.
    table = pd.DataFrame(dict(id=range(len(vocab)), word=vocab, count=freq,
                              # Distinguer la fréquence relative dans le corpus, la probabilité de
                              # bruit et la probabilité cumulée utilisée pour le tirage.
                              unigram=freq/freq.sum(), noise=prob, cumulative=cdf))
    table.to_csv(folder / "vocab.csv", index=False)
    # Conserver les paramètres qui déterminent les couples et les tirages, y compris la graine
    # aléatoire.
    params = dict(window=window, k=k, alpha=alpha, seed=seed, algo=algo)
    (folder / "dataset.json").write_text(json.dumps(params, indent=2), encoding="utf8")
    # Générer les voisins uniquement dans les phrases qui contiennent au moins deux mots.
    pairs = np.fromiter(positives((s for s in lines if len(s) > 1), ids, window),
                        # Lire deux entiers par couple pour former un tableau (N, 2) sans construire
                        # une liste intermédiaire.
                        dtype=np.dtype((np.int32, 2)))
    # Tableau compact pour les mini-lots et export explicite par blocs pour le TP.
    # Allouer une ligne par couple. Deux colonnes sont réservées au centre et au vrai voisin, les k
    # autres au bruit.
    groups = np.empty((len(pairs), k+2), dtype=np.int32)
    # Copier les couples positifs dans les deux premières colonnes.
    groups[:, :2] = pairs
    # Initialiser le générateur pour pouvoir reproduire les tirages avec les mêmes entrées.
    rng = np.random.default_rng(seed)
    # Écrire progressivement les exemples compressés pour limiter la mémoire utilisée par les
    # triplets.
    with gzip.open(folder / "dataset.csv.gz", "wt", encoding="utf8", newline="", compresslevel=1) as f:
        # Chaque ligne du CSV décrit une décision binaire portant sur deux identifiants de mots.
        f.write("center,context,label\n")
        # Parcourir au plus 50 000 couples positifs par bloc.
        for start in range(0, len(groups), 50000):
            # Cette tranche est une vue de groups. Remplir block modifie donc aussi le tableau
            # complet.
            block = groups[start:start+50000]
            # Tirer k contextes négatifs par ligne et les écrire à partir de la troisième colonne.
            block[:, 2:] = sample_noise(block[:, :2], cdf, k, rng)
            # Développer ce bloc en triplets étiquetés et les ajouter au CSV dans le même ordre.
            pd.DataFrame(triples(block)).to_csv(f, header=False, index=False)
    # Enregistrer la version compacte des exemples pour le TP8. À ce stade, aucune matrice de
    # vecteurs n'a encore été apprise.
    np.save(folder / "groupes.npy", groups)
    # Décoder une page pour vérifier à l'œil le lien entre identifiants et mots.
    preview, _ = page(table, groups, "Entire dataset")
    preview.to_csv(folder / "exemples.csv", index=False)
    # Renvoyer le dictionnaire des mots et les groupes qui serviront d'exemples d'entraînement.
    return table, groups


def load(folder):
    # Lire les mots comme des chaînes, même pour un token numérique ou une forme comme « na ».
    vocab = pd.read_csv(folder / "vocab.csv", keep_default_na=False, dtype={"word": str})
    # Ouvrir les groupes en lecture seule avec accès direct aux tranches du fichier.
    groups = np.load(folder / "groupes.npy", mmap_mode="r")
    # La ligne i doit correspondre au mot i, même après relecture du CSV.
    if not np.array_equal(vocab.id, np.arange(len(vocab))) or not vocab.word.is_unique:
        raise ValueError("Le vocabulaire doit contenir un mot unique par identifiant, dans l'ordre.")
    # Exiger deux axes, au moins trois colonnes et des identifiants appartenant à l'intervalle [0,
    # V[.
    if groups.ndim != 2 or groups.shape[1] < 3 or groups.min() < 0 or groups.max() >= len(vocab):
        raise ValueError("Indices du dataset incompatibles avec le vocabulaire.")
    return vocab, groups


def page(vocab, groups, mode, center="", offset=0, size=500):
    # Préparer la conversion inverse, de l'identifiant à la forme lisible.
    names = vocab.word.to_numpy()
    # Filtrer les exemples si l'on veut examiner un seul centre.
    if mode == "One center":
        # Chercher la ligne du mot après suppression des espaces autour de la saisie et passage en
        # minuscules.
        matches = vocab.index[vocab.word == center.strip().lower()]
        # Sans ligne correspondante, le mot ne possède aucun identifiant dans ce jeu.
        if not len(matches):
            raise ValueError("Centre absent du vocabulaire.")
        # La première colonne de chaque groupe donne l'identifiant du centre à comparer à celui de
        # la requête.
        groups = groups[groups[:, 0] == matches[0]]
        # Un mot peut figurer au vocabulaire sans avoir jamais eu de voisin dans sa phrase.
        if not len(groups):
            raise ValueError("Ce mot isolé n’a pas de voisins dans sa phrase.")
    # Pour le jeu complet, la pagination compte des triplets individuels.
    if mode == "Entire dataset":
        # Chaque groupe produit k + 1 lignes, soit sa largeur moins la colonne du centre.
        width = groups.shape[1]-1
        # La division entière convertit un rang de triplet en rang de groupe. Développer seulement
        # les groupes nécessaires à cette page.
        rows = triples(groups[offset//width:(offset+size)//width+1])
        # Le reste de la division indique le décalage dans le premier groupe. Couper ensuite à la
        # taille demandée.
        rows = rows[offset % width:offset % width+size]
        # Décoder les deux premières colonnes du tableau de triplets pour montrer les mots.
        return pd.DataFrame(dict(center=names[rows[:, 0]], context=names[rows[:, 1]],
                                 # Conserver les étiquettes et calculer le nombre total de triplets,
                                 # N × (k + 1).
                                 label=rows[:, 2])), len(groups)*width
    # Les autres modes présentent un couple positif par ligne, donc le décalage porte directement
    # sur les groupes.
    block = groups[offset:offset+size]
    # Décoder les deux premières colonnes et renvoyer l'effectif de la sélection avant pagination.
    return pd.DataFrame(dict(center=names[block[:, 0]], context=names[block[:, 1]])), len(groups)


def reuse(source, folder):
    """Réutilise exactement les tirages du TP7 pour une nouvelle expérience."""
    from shutil import copyfile
    for name in ("dataset.json", "vocab.csv", "dataset.csv.gz", "groupes.npy"):
        copyfile(source / name, folder / name)
    vocab, groups = load(folder)
    # Les anciens jeux sauvegardés peuvent ne pas contenir d'aperçu.
    preview, _ = page(vocab, groups, "Entire dataset")
    preview.to_csv(folder / "exemples.csv", index=False)
    return vocab, groups



if __name__ == "__main__":
    vocab, groups = run(*cli("TP7"))
    print(len(vocab), "mots,", len(groups), "positifs,", groups[:, 2:].size, "négatifs")
