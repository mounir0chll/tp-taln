"""Modèle de langue neuronal à propagation avant, entraîné de zéro."""
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from corpus import cli, cli_parser, sentences
from preprocessing import words
from training import fit, setup


class NeuralLM(nn.Module):
    def __init__(self, size, context, dim, hidden):
        # Initialiser la classe de base pour que PyTorch repère les paramètres des couches à
        # entraîner.
        super().__init__()
        # Deux indices réservés en entrée pour <s> et <unk>.
        # Notons V le nombre de mots prédictibles, L la longueur du contexte, d la dimension des
        # vecteurs et B la taille du lot.
        # La table contient V + 2 lignes, dont deux pour <s> et <unk>. Les indices (B, L) deviennent
        # des vecteurs (B, L, d). Flatten les juxtapose dans l'ordre pour obtenir (B, L × d).
        self.network = nn.Sequential(nn.Embedding(size+2, dim), nn.Flatten(),
                                     # Projeter ces L × d coordonnées sur hidden neurones. La
                                     # fonction tanh transforme chaque activation entre −1 et 1 et
                                     # introduit une non-linéarité.
                                     nn.Linear(context*dim, hidden), nn.Tanh(),
                                     # Produire V scores bruts par exemple, un pour chaque mot
                                     # candidat. Les deux symboles réservés sont uniquement des
                                     # entrées.
                                     nn.Linear(hidden, size))

    def forward(self, x):
        # Faire passer le lot dans les couches successives. Avec L = 3 et d = 32, chaque contexte
        # fournit 96 coordonnées à la couche cachée.
        return self.network(x)


def sequences(df, folder, algo=None, context=3, max_vocab=5000):
    """Les cibles sont les mots du lexique. Aucun exemple entre deux phrases."""
    # Au moins une position doit être disponible pour représenter le passé de la séquence.
    if context < 1:
        raise ValueError("Contexte positif requis.")
    # Séparer les phrases pour ne jamais utiliser les derniers mots d'une phrase afin de prédire le
    # début d'une autre.
    lines = list(sentences(df, algo))
    # Compter les occurrences de chaque mot sur l'ensemble des phrases sélectionnées.
    counts = Counter(word for line in lines for word in line)
    # Retenir les mots les plus fréquents, au maximum 5 000 par défaut. La valeur 0 passe None à
    # most_common et conserve tous les mots.
    vocab = [w for w, _ in counts.most_common(max_vocab or None)]
    # Une prédiction utile demande au moins deux candidats possibles.
    if len(vocab) < 2:
        raise ValueError("Le modèle nécessite au moins deux mots distincts.")
    # Le mot d'indice i dans vocab correspondra à la sortie i du réseau.
    ids = {w: i for i, w in enumerate(vocab)}
    # Réserver les indices V et V + 1 pour le début de phrase et les mots hors vocabulaire.
    start, unknown = len(ids), len(ids)+1
    # La ligne i des entrées et la cible i constituent un exemple d'apprentissage.
    inputs, targets = [], []
    # Construire les exemples phrase par phrase.
    for line in lines:
        # Avant le premier mot, remplir les L positions manquantes par le symbole <s>.
        history = [start]*context
        # À chaque pas, le mot lu est celui que le réseau devra deviner.
        for word in line:
            # Encoder le mot par son indice ou par le code spécial <unk> si la limite de vocabulaire
            # l'a écarté.
            target = ids.get(word, unknown)
            # Ne demander au réseau de prédire que des mots qui ont une sortie parmi les V
            # candidats.
            if target != unknown:
                # Copier les L dernières positions avant d'ajouter la cible. Pour « the prime
                # minister » et L = 3, la cible « minister » reçoit [<s>, the, prime].
                inputs.append(history[-context:])
                # Enregistrer l'identifiant attendu à la même position que son contexte dans inputs.
                targets.append(target)
            # Ajouter seulement maintenant le mot à l'historique. Un mot inconnu peut donc faire
            # partie du contexte d'un futur exemple.
            history.append(target)
    # Compléter le dictionnaire de lecture avec les deux symboles dans l'ordre de leurs indices.
    names = vocab + ["<s>", "<unk>"]
    # Exporter la correspondance entre indices et mots pour décoder les séquences sauvegardées.
    pd.DataFrame({"id": range(len(names)), "word": names}).to_csv(folder / "vocab.csv", index=False)
    # Pour N exemples, x est un tenseur entier (N, L) et y un vecteur entier (N,). Chaque cible est
    # un seul indice de classe.
    x, y = torch.tensor(inputs), torch.tensor(targets)
    # Nommer les colonnes du mot le plus éloigné (w−L) au plus récent (w−1).
    table = pd.DataFrame(x.numpy(), columns=[f"w-{i}" for i in range(context, 0, -1)])
    # Placer le mot à prédire après son contexte dans le tableau d'export.
    table["next"] = y.numpy()
    # Sauvegarder les exemples numériques avant l'apprentissage des poids.
    table.to_csv(folder / "sequences.csv", index=False)
    # Renvoyer la liste des mots prédictibles, la matrice de contextes et le vecteur des cibles.
    return vocab, x, y


def preview(folder, limit=500):
    # Lire la colonne des mots dans l'ordre des identifiants, symboles spéciaux compris.
    vocab = pd.read_csv(folder / "vocab.csv", keep_default_na=False).word
    # Remplacer les indices de chaque colonne par leurs mots pour vérifier les exemples à l'écran.
    return pd.read_csv(folder / "sequences.csv", nrows=limit).apply(lambda col: col.map(vocab))


def run(df, folder, algo=None, context=3, dim=32, hidden=64, max_vocab=5000,
        batch=256, epochs=5, lr=0.005, seed=42, progress=None):
    # Vérifier que les dimensions, la taille de lot, les époques et le taux d'apprentissage sont
    # positifs.
    if min(dim, hidden, batch, epochs, lr) <= 0:
        raise ValueError("Paramètres d’entraînement positifs requis.")
    # Initialiser les tirages et déterminer sur quel appareil entraîner le réseau.
    device = setup(seed)
    # Créer les exemples et récupérer le vocabulaire partagé par les entrées et les sorties
    # lexicales.
    vocab, x, y = sequences(df, folder, algo, context, max_vocab)
    # Adapter la taille des tables et de la couche de sortie au nombre réel de mots retenus.
    model = NeuralLM(len(vocab), context, dim, hidden).to(device)
    # Adam utilise des moyennes mobiles des gradients et de leurs carrés pour adapter la mise à jour
    # de chaque paramètre. lr fixe le taux de base.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def batches():
        # Mélanger les N indices à chaque époque, sans répétition, puis les découper en lots.
        for indices in torch.randperm(len(y)).split(batch):
            # Sélectionner les mêmes lignes dans x et y pour conserver chaque association contexte →
            # mot suivant.
            yield x[indices].to(device), y[indices].to(device)

    # Pour chaque exemple, l'entropie croisée calcule −log de la probabilité du mot attendu à partir
    # des V scores bruts. Elle intègre la normalisation, donc aucune softmax préalable n'est
    # nécessaire.
    # La boucle training.fit enchaîne calcul de la perte moyenne, rétropropagation et mise à jour
    # par Adam.
    fit(model, optimizer, batches, nn.CrossEntropyLoss(), epochs, folder, progress)
    # Mémoriser les dimensions du réseau et la méthode de préparation pour les reproduire à la
    # prédiction.
    params = dict(context=context, dim=dim, hidden=hidden, algo=algo, seed=seed,
                  # Ajouter les réglages d'optimisation et le nombre effectif d'exemples après
                  # filtrage des cibles.
                  batch=batch, lr=lr, epochs=epochs, max_vocab=max_vocab, examples=len(y))
    # Sauvegarder les poids appris, leurs paramètres et le vocabulaire qui donne un sens à chaque
    # indice de sortie.
    torch.save(dict(vocab=vocab, params=params, state=model.state_dict()), folder / "neural_lm.pt")
    # Renvoyer le réseau en mode évaluation après l'entraînement.
    return model


def load(folder):
    # Lire les tenseurs sur CPU pour pouvoir réutiliser un réseau entraîné sur un autre appareil.
    saved = torch.load(folder / "neural_lm.pt", map_location="cpu", weights_only=True)
    # Retrouver les dimensions et l'ordre exact des candidats utilisés à l'apprentissage.
    p, vocab = saved["params"], saved["vocab"]
    # Reconstruire les couches avec ces dimensions pour accueillir les poids sauvegardés.
    model = NeuralLM(len(vocab), p["context"], p["dim"], p["hidden"])
    # Remplacer les paramètres nouvellement initialisés par les valeurs apprises.
    model.load_state_dict(saved["state"])
    # Passer en mode évaluation et fournir les informations nécessaires à l'encodage de la saisie.
    return model.eval(), vocab, p


# Désactiver le suivi des gradients pendant la prédiction pour économiser de la mémoire.
@torch.inference_mode()
def predict(folder, phrase, top=10):
    if top < 1:
        raise ValueError("Le nombre de candidats doit être positif.")
    # Charger les paramètres appris et la correspondance entre les mots et les sorties.
    model, vocab, params = load(folder)
    # Récupérer V, le nombre de candidats, et L, la longueur de l'historique attendu.
    size, context = len(vocab), params["context"]
    # Préparer la saisie avec le même choix de racinisation que le corpus d'apprentissage.
    tokens = words(phrase, params["algo"])
    # Vérifier qu'il reste au moins un token après le découpage.
    if not tokens:
        raise ValueError("Saisir au moins un mot.")
    # Associer à chaque mot son identifiant d'apprentissage.
    ids = {w: i for i, w in enumerate(vocab)}
    # Compléter à gauche avec <s> (indice V), coder les inconnus par V + 1 puis garder seulement les
    # L dernières positions. Pour L = 3, « the prime » donne [<s>, the, prime].
    seq = ([size]*context + [ids.get(t, size+1) for t in tokens])[-context:]
    # Les crochets ajoutent la dimension du lot. Le réseau transforme une entrée (1, L) en un
    # tableau de scores (1, V).
    logits = model(torch.tensor([seq]))
    # Prendre l'unique ligne et calculer pour chaque mot exp(score) divisé par la somme des
    # exponentielles des V scores. Toutes les probabilités réunies valent 1.
    probs = torch.softmax(logits[0], dim=0)
    # Garder les meilleures probabilités et leurs indices sans dépasser V. Les valeurs retenues ne
    # sont pas renormalisées, leur somme peut donc être inférieure à 1.
    values, indices = probs.topk(min(top, size))
    # Préparer le décodage du contexte, qui peut aussi contenir les deux symboles spéciaux.
    names = vocab + ["<s>", "<unk>"]
    # Traduire chaque indice de sortie en mot candidat dans l'ordre décroissant des probabilités.
    result = pd.DataFrame({"Mot": [vocab[i] for i in indices.tolist()],
                           # Associer chaque candidat à sa probabilité calculée sur le vocabulaire
                           # complet des sorties.
                           "Probabilité": values.tolist()})
    # Afficher le contexte réellement utilisé par le réseau avec le classement pour vérifier le
    # remplissage et la troncature.
    return [names[i] for i in seq], result


if __name__ == "__main__":
    parser = cli_parser("NeuralLM")
    parser.add_argument("--context", type=int, default=3, help="Longueur du contexte")
    parser.add_argument("--epochs", type=int, default=5, help="Nombre de passages sur le corpus")
    parser.add_argument("--phrase", default="the prime", help="Début de phrase à compléter")
    parser.add_argument("--top", type=int, default=10, help="Nombre de candidats à afficher")
    parser.add_argument("--predict-only", type=Path, metavar="DOSSIER",
                        help="Relire un modèle existant sans relancer son entraînement")
    args = parser.parse_args()
    if args.predict_only is None:
        # Pour un fichier de classification, seules les phrases de la colonne text
        # produisent des séquences. Les catégories ne servent jamais de cibles.
        data, out, method = cli("NeuralLM", args=args)
        run(data, out, method, context=args.context, epochs=args.epochs)
    else:
        out = args.predict_only
    # Recharger les poids enregistrés pour comparer plusieurs saisies à modèle fixe.
    seq, result = predict(out, args.phrase, args.top)
    if args.predict_only is None:
        result.to_csv(out / "prediction.csv", index=False)
        (out / "phrase.txt").write_text(args.phrase, encoding="utf8")
    print("Contexte utilisé", " ".join(seq))
    print(result.to_string(index=False))
