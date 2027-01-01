"""TP8 — Word Embedding, Part 2. SGNS du chapitre VI."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn

import TP7
from corpus import cli
from training import fit, setup

# Valeurs du panneau Parameters, TP8 page 3. L, k et α proviennent du TP7.
DIMENSION, BATCH_SIZE, EPOCHS, LEARNING_RATE = 50, 4096, 150, 0.1


class SGNS(nn.Module):
    def __init__(self, size, dim):
        # Initialiser le module PyTorch pour qu'il enregistre les deux tables de paramètres
        # entraînables.
        super().__init__()
        # W contient un vecteur cible de dimension d par mot du vocabulaire, soit une matrice (V,
        # d).
        self.W = nn.Embedding(size, dim)
        # C contient un autre vecteur de dimension d par mot lorsqu'il joue le rôle de contexte. Les
        # deux tables sont apprises séparément.
        self.C = nn.Embedding(size, dim)
        # Initialiser les coordonnées de W par des tirages gaussiens de moyenne 0 et d'écart type
        # 0,1.
        nn.init.normal_(self.W.weight, std=0.1)
        # Effectuer de nouveaux tirages pour C. Un même mot commence avec deux représentations
        # différentes.
        nn.init.normal_(self.C.weight, std=0.1)

    def forward(self, x):
        # Pour B couples d'identifiants, sélectionner les B lignes de W correspondant aux centres et
        # les B lignes de C correspondant aux contextes. u et v ont la forme (B, d).
        u, v = self.W(x[:, 0]), self.C(x[:, 1])
        # Multiplier les coordonnées deux à deux puis sommer sur d. Par exemple, (1, 2) et (3, 4)
        # donnent 1 × 3 + 2 × 4 = 11. Garder un score brut par couple sous la forme (B, 1).
        return (u*v).sum(dim=1, keepdim=True)


def train(folder, vocab, groups, dim=DIMENSION, batch=BATCH_SIZE, epochs=EPOCHS, lr=LEARNING_RATE,
          seed=42, progress=None):
    # Une dimension, un lot, un nombre d'époques et un taux d'apprentissage strictement positifs
    # sont nécessaires.
    if min(dim, batch, epochs, lr) <= 0:
        raise ValueError("Tous les paramètres d’entraînement doivent être positifs.")
    # Fixer la graine PyTorch et choisir le processeur disponible pour les calculs.
    device = setup(seed)
    # Créer les deux tables de taille V × d puis les placer sur le même appareil que les futurs
    # lots.
    model = SGNS(len(vocab), dim).to(device)
    # La descente de gradient stochastique met à jour W et C. Le taux lr règle la taille du pas et
    # le coefficient 0,9 conserve une partie de la direction accumulée aux pas précédents.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    # Garder un générateur NumPy pour mélanger les groupes du TP7 à chaque époque.
    rng = np.random.default_rng(seed)

    def batches():
        # Mélange en deux étapes pour ne pas dupliquer le corpus BBC en mémoire.
        # Tirer une permutation de tous les indices de groupes. Chaque groupe est donc visité une
        # fois par époque.
        order = rng.permutation(len(groups))
        # Rassembler au plus 32 × batch groupes à la fois pour limiter l'espace de travail.
        for start in range(0, len(order), batch*32):
            # Transformer chaque groupe en un positif et k négatifs. Un bloc de M groupes devient un
            # tableau de M × (k + 1) lignes et 3 colonnes.
            arr = TP7.triples(groups[order[start:start+batch*32]])
            # Convertir en tenseur et mélanger les lignes pour répartir les deux étiquettes dans les
            # lots.
            block = torch.from_numpy(arr)[torch.randperm(len(arr))]
            # Découper le bloc en lots d'au plus batch triplets. Le dernier peut être plus court.
            for part in block.split(batch):
                # Fournir les deux identifiants entiers de forme (B, 2) et la cible binaire
                # flottante de forme (B, 1), identique à celle des scores.
                yield part[:, :2].to(device, dtype=torch.long), part[:, 2:].to(device, dtype=torch.float)

    # Pour un score z = W[centre] · C[contexte], la sigmoïde donne p = 1/(1 + exp(−z)).
    # BCEWithLogitsLoss combine cette sigmoïde et la perte binaire de façon stable. Une paire
    # positive coûte −log(p), une négative coûte −log(1 − p).
    # training.fit calcule la moyenne du lot puis propage les gradients jusqu'à W et C.
    fit(model, optimizer, batches, nn.BCEWithLogitsLoss(), epochs, folder, progress)
    # Relire la fenêtre, le nombre de négatifs et les autres paramètres qui ont servi à générer les
    # exemples.
    config = json.loads((folder / "dataset.json").read_text())
    # Ajouter les paramètres de l'entraînement pour documenter cette expérience.
    config.update(dim=dim, batch=batch, epochs=epochs, lr=lr, train_seed=seed)
    # Exporter séparément la représentation des centres W et celle des contextes C.
    for name, layer in [("W", model.W), ("C", model.C)]:
        # Après le retour du modèle sur CPU dans fit, détacher les poids du calcul des gradients
        # pour les lire avec NumPy.
        matrix = layer.weight.detach().numpy()
        # Contrôler la forme (V, d) et rejeter les coordonnées infinies ou indéfinies.
        if matrix.shape != (len(vocab), dim) or not np.isfinite(matrix).all():
            raise ValueError("Matrice d'embeddings invalide.")
        # Le fichier binaire conserve les coordonnées de la table pour le calcul des similarités.
        np.save(folder / f"{name}.npy", matrix)
        # Le fichier texte affiche les d coordonnées de chaque mot dans l'ordre des identifiants du
        # TP7.
        np.savetxt(folder / f"{name}.txt", matrix, fmt="%.9g")
    # Sauvegarder ensemble les poids des deux tables, les mots et les paramètres pour retrouver la
    # correspondance entre mots et vecteurs.
    torch.save(dict(state=model.state_dict(), vocab=vocab.word.tolist(), params=config),
               folder / "sgns.pt")
    # Produire les mêmes résultats avec le bouton SGNS et en ligne de commande.
    export_results(folder, config)
    # Renvoyer le réseau entraîné après sauvegarde.
    return model


def run(df, folder, algo=None, window=TP7.WINDOW, k=TP7.NEGATIVES, alpha=TP7.ALPHA, **params):
    # Préparer les exemples avec le TP7. groups contient des identifiants de mots, chaque ligne
    # décrivant un positif et ses négatifs.
    vocab, groups = TP7.run(df, folder, algo, window, k, alpha)
    # Utiliser ces exemples pour ajuster les coordonnées réelles des deux tables d'embeddings.
    return train(folder, vocab, groups, **params)


def vectors(folder, source="W"):
    # Reprendre l'ordre des identifiants du vocabulaire utilisé pendant l'apprentissage.
    vocab = pd.read_csv(folder / "vocab.csv", keep_default_na=False, dtype={"word": str})
    # Charger C pour comparer les représentations de contexte. Les autres options partent de W.
    matrix = np.load(folder / ("C.npy" if source == "C" else "W.npy"))
    # L'option combinée utilise les deux rôles de chaque mot.
    if source == "W + C":
        # Additionner les coordonnées correspondantes W[i] + C[i]. La dimension reste d et les
        # fichiers d'origine restent inchangés.
        matrix += np.load(folder / "C.npy")
    # Avant la recherche, vérifier qu'une ligne de la matrice correspond à chaque mot du
    # vocabulaire.
    if matrix.ndim != 2 or len(matrix) != len(vocab):
        raise ValueError("Le vocabulaire et les vecteurs ne correspondent pas.")
    # Renvoyer les noms et les vecteurs dans le même ordre.
    return vocab.word.tolist(), matrix


def cosines(folder, word, other=None, source="W", top=50, include_self=False):
    # Choisir l'espace de comparaison commun à tous les mots de cette requête.
    names, matrix = vectors(folder, source)
    def index(token):
        # Uniformiser la casse et retirer les espaces au début et à la fin de la saisie.
        token = token.lower().strip()
        # Vérifier que la forme saisie possède un vecteur appris.
        if token not in names:
            raise ValueError(f"« {token} » absent du vocabulaire du modèle.")
        # La position du mot dans la liste indique la ligne à lire dans la matrice.
        return names.index(token)

    # Retrouver l'indice i du mot qui sert de référence.
    i = index(word)
    # Calculer la norme euclidienne de chaque ligne, soit la racine carrée de la somme des
    # coordonnées au carré. On obtient V normes.
    norms = np.linalg.norm(matrix, axis=1)
    # Un vecteur de référence nul n'a pas de direction et son cosinus est indéfini.
    if not norms[i]:
        raise ValueError("Vecteur nul.")
    # Le produit (V, d) @ (d,) calcule les V produits scalaires avec le vecteur i. Diviser chacun
    # par le produit des deux normes pour obtenir le cosinus.
    # La borne 10⁻¹² évite une division par zéro pour un autre vecteur nul, auquel le code attribue
    # ainsi un score de 0.
    scores = (matrix @ matrix[i]) / (norms[i] * np.maximum(norms, 1e-12))
    # Corriger les petits dépassements numériques de l'intervalle [−1, 1]. Les directions identiques
    # donnent 1, les directions orthogonales 0 et les directions opposées −1.
    scores = np.clip(scores, -1., 1.)
    # Fixer à 1 la similarité du mot avec lui-même malgré les arrondis.
    scores[i] = 1.
    # Si un deuxième mot est fourni, effectuer une comparaison ciblée.
    if other is not None:
        # Sélectionner uniquement son indice dans le vecteur des scores.
        indices = [index(other)]
    else:
        # Trier les cosinus du plus élevé au plus faible. Exclure le mot de départ par défaut et
        # garder au plus 50 voisins si top conserve sa valeur initiale.
        indices = [j for j in np.argsort(-scores, kind="stable") if include_self or j != i][:top]
    # Associer à chaque rang l'identifiant et le mot correspondant.
    return pd.DataFrame({"Index": indices, "Word": [names[j] for j in indices],
                         # Lire les cosinus dans le même ordre. Ces scores mesurent des directions
                         # et leur somme n'a aucune raison de valoir 1.
                         "Similarity": scores[indices]})


def export_results(folder, config):
    """Exporter W avec les mots et les deux exemples de similarité du support."""
    # W.txt reste une matrice strictement numérique, sans en-tête ni colonne de mots.
    names, matrix = vectors(folder, "W")
    # Associer explicitement l'identifiant i, le mot et les d coordonnées de W[i].
    frame = pd.DataFrame(matrix, columns=[f"d{i+1}" for i in range(matrix.shape[1])])
    frame.insert(0, "word", names)
    frame.insert(0, "id", np.arange(len(names)))
    frame.to_csv(folder / "target.csv", index=False, float_format="%.9g")

    # Pour un autre corpus, illustrer la recherche avec un mot connu du modèle.
    query = "minister" if "minister" in names else names[0]
    other = "uk" if "uk" in names and query != "uk" else next(w for w in names if w != query)
    # Fournir les 50 voisins distincts du centre, puis la présentation du TP8 incluant le centre.
    cosines(folder, query).to_csv(folder / "top50.csv", index=False)
    cosines(folder, query, include_self=True).to_csv(folder / "top50_support.csv", index=False)
    # Le cosinus entre deux mots est calculé sur les mêmes vecteurs cibles W.
    comparison = cosines(folder, query, other)
    comparison.insert(0, "Center", query)
    comparison.to_csv(folder / "similarity.csv", index=False)
    # Laisser les réglages et la requête consultables sans ouvrir le modèle PyTorch.
    details = dict(config, vocabulary=len(names), query=query, other=other, matrix="W")
    (folder / "training.json").write_text(json.dumps(details, indent=2), encoding="utf8")


if __name__ == "__main__":
    data, out, method = cli("TP8")
    run(data, out, method)
    print(pd.read_csv(out / "top50.csv", keep_default_na=False))
    print(pd.read_csv(out / "similarity.csv", keep_default_na=False))
