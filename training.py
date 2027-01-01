"""Boucle d'optimisation commune aux deux réseaux PyTorch."""
import numpy as np
import pandas as pd
import torch


def setup(seed):
    # Fixer le point de départ des tirages PyTorch pour l'initialisation et le mélange des lots.
    torch.manual_seed(seed)
    # Limiter les calculs sur CPU à deux fils d'exécution au maximum.
    torch.set_num_threads(min(2, torch.get_num_threads()))
    # Privilégier CUDA si disponible, puis l'accélération Metal d'Apple, sinon le processeur
    # central.
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def fit(model, optimizer, batches, objective, epochs, folder, progress=None):
    # Conserver la perte moyenne de chaque époque pour tracer sa courbe.
    history = []
    # Une époque correspond à un passage sur tous les exemples. Numéroter les passages à partir de
    # 1.
    for epoch in range(1, epochs+1):
        # Remettre à zéro la somme des pertes et le nombre d'exemples vus dans cette époque.
        total, count = 0., 0
        # Le générateur du modèle fournit les entrées x et les réponses attendues y, lot par lot.
        for x, y in batches():
            # Effacer les gradients précédents, car PyTorch additionne par défaut les gradients
            # successifs.
            optimizer.zero_grad()
            # model(x) calcule les scores bruts. objective les compare à y puis renvoie une perte
            # moyenne scalaire. Le TP8 utilise une cible binaire par couple, le modèle de langue un
            # indice de mot par contexte.
            loss = objective(model(x), y)
            # La rétropropagation calcule la dérivée de la perte par rapport à chaque paramètre
            # entraînable.
            loss.backward()
            # L'optimiseur utilise ces gradients pour ajuster les paramètres. Le TP8 utilise SGD
            # avec inertie, le modèle de langue utilise Adam.
            optimizer.step()
            # Extraire la moyenne du lot et la multiplier par son effectif pour récupérer sa
            # contribution totale. Cela donne le poids correct au dernier lot même s'il est plus
            # petit.
            total += loss.item() * len(y)
            # Ajouter le nombre réel de cibles traitées.
            count += len(y)
        # Exemple avec deux lots de tailles 4 et 2 dont les pertes moyennes sont 0,5 et 0,2. La
        # moyenne par exemple vaut (4 × 0,5 + 2 × 0,2)/6 = 0,4.
        value = total/count
        # Une valeur NaN ou infinie empêche d'interpréter l'évolution de l'apprentissage.
        if not np.isfinite(value):
            raise ValueError("Perte non finie. Réduire le taux d’apprentissage.")
        # Enregistrer la moyenne calculée sur tous les exemples de cette époque.
        history.append(value)
        # Sans interface de progression, écrire la mesure dans le terminal.
        if not progress:
            print(f"Époque {epoch}/{epochs} · perte {value:.6f}", flush=True)
        # Si une fonction de suivi est fournie, lui transmettre la même valeur pour l'affichage.
        if progress:
            progress(epoch, epochs, value)
    # Associer chaque numéro d'époque à sa perte moyenne dans le fichier de suivi.
    pd.DataFrame({"epoch": range(1, epochs+1), "loss": history}).to_csv(
        folder / "loss.csv", index=False)
    # Ramener les paramètres sur CPU pour leur export et passer en mode évaluation pour les
    # prédictions.
    return model.cpu().eval()
