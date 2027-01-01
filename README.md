# Atelier TALN · Master 2 SII

Les huit TP ont chacun leur script. L’interface commune se trouve dans `app.py`. Les calculs utilisent le corpus BBC local et les modèles sont entraînés de zéro.

## Démarrage sous Windows

Dans PowerShell, depuis le dossier du projet, avec Python 3.13 installé et les dépendances déjà présentes sur ce poste, lancer

```powershell
streamlit run app.py
```

Pour une installation isolée, créer un environnement neuf.

```powershell
python -m venv .venv-taln
.\.venv-taln\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
streamlit run app.py
```

Si PowerShell bloque l’activation, utiliser directement `.\.venv-taln\Scripts\python.exe` à la place de `python`, puis `.\.venv-taln\Scripts\python.exe -m streamlit run app.py`. Le téléchargement NLTK concerne la liste anglaise de mots vides. Aucun modèle de langue externe n’est requis.

## Prise en main

1. Choisir le TP dans la barre latérale. Le corpus intégré est `bbc/` avec 2 225 articles en anglais répartis en Business, Entertainment, Politics, Sport et Tech.
2. Choisir un article, une catégorie ou l’ensemble. Les TP5 et TP6 imposent le dossier `bbc/` au complet pour l’apprentissage. Pour les autres pages, un TXT, du texte libre, un CSV UTF-8 avec colonne `text` et éventuellement `category`, ou un ZIP organisé en `categorie/001.txt` peuvent remplacer la sélection BBC. Le lecteur accepte aussi le latin-1.
3. Lancer le calcul. Les sorties Streamlit sont rangées dans des sous-dossiers horodatés de `outputs/interface/`. Dans **Télécharger les fichiers**, sélectionner le fichier puis le télécharger. Les tableaux volumineux sont paginés. Le CSV contient toutes les lignes.
4. Pour interroger un modèle déjà entraîné, choisir le résultat enregistré dans **Résultat à explorer**. Le sélecteur de corpus sert au prochain entraînement. Il ne modifie pas le modèle enregistré.

## Scripts et correspondance avec les TP

| Script | Travail réalisé |
| --- | --- |
| TP1.py | Text Preprocessing. RegexpTokenizer, minuscules, balises de phrase, vocabulaire et comparaison avant/après Porter, Lancaster ou Snowball. Texte libre reprend l’exemple de l’énoncé. |
| TP2.py | Text Preprocessing, Part 2. WordCloud, fréquences et segmentation sur point, point d’interrogation, point d’exclamation et retour à la ligne. Les décimales et sigles sont protégés. |
| TP3.py | N-Gram Language Model, Part 1. Comptage des ordres 1 à 4 et probabilités conditionnelles par préfixe. Par défaut, les tokens et balises viennent du TP1. Décocher cette option pour retrouver la variante historique alphabétique. La concaténation est réglable. |
| TP4.py | N-Gram Language Model, Part 2. Bigramme seul pour un mot, interpolation bigramme/trigramme sinon. Évaluation exhaustive des permutations distinctes. Au-delà de 8 mots, un CSV compressé conserve toutes les propositions et les 500 meilleures sont affichées. Le coût croît comme n! pour des mots distincts. Le produit porte sur les transitions internes. P(w₁) et le lissage sont optionnels. |
| TP5.py | Text Classification, Part 1. Numéros et étiquettes, a priori et vraisemblances multinomiales lissées par addition de 1. Les marqueurs et mots vides anglais sont retirés. |
| TP6.py | Text Classification, Part 2. Apprentissage autonome, sommes des logarithmes, scores normalisés, prédiction, exactitude sur les étiquettes connues. Le jeu officiel est dans `BBC_classification_testing/Classification`. Après l’évaluation officielle, la prédiction libre permet de classer un texte, un CSV ou un ZIP sans modifier le modèle. |
| TP7.py | Word Embedding, Part 1. Paires positives, distribution cumulée et échantillonnage négatif. |
| TP8.py | Word Embedding, Part 2. SGNS PyTorch, sauvegarde des deux matrices et recherche par cosinus. |
| neural_lm.py | Travail supplémentaire de prédiction neuronale du mot suivant. |

### Exécution indépendante

Chaque commande peut être lancée directement. Sans sélection, les scripts utilisent le corpus complet. Le TP1 exécute les trois racinisations quand aucune n’est spécifiée. Les autres scripts utilisent le texte non racinisé par défaut. Les commandes réécrivent les fichiers correspondants de `outputs/TPn/` ou `outputs/NeuralLM/`.

```powershell
python TP1.py --category business --article 1 --display
python TP2.py --category tech --stem Snowball
python TP3.py --category business
python TP4.py --category sport
python TP5.py
python TP6.py
python TP7.py
python TP8.py --category politics
python neural_lm.py --category politics
python -m pytest -q
```

Hors TP5 et TP6, utiliser `--source` pour indiquer un autre dossier, un ZIP, un TXT ou un CSV. Les articles sont numérotés à partir de 1 dans la sélection. Pour un premier essai rapide, ajouter `--article 1` aux commandes des réseaux. Les réglages fins sont accessibles dans Streamlit.

## Travaux supplémentaires

### Skip-Gram et Negative Sampling

Dans **TP8**, choisir **TP8_Politics_150** dans **Résultat à explorer**. Les résultats se trouvent dans `outputs/interface/TP8_Politics_150/`. Pour les consulter, inutile de cliquer sur **SGNS**, qui démarre un nouvel entraînement.

1. Dans **Similarité**, conserver la matrice **W**, saisir `minister` puis cliquer sur **Best Similar Words**. Cocher **Inclure le mot demandé comme dans la capture** pour obtenir le mot lui-même en première ligne avec un cosinus de 1.
2. Saisir `uk` dans **with Word**, puis cliquer sur **Similarity**. Le cosinus est le produit scalaire des deux lignes de W divisé par le produit de leurs normes euclidiennes.
3. Dans **Matrices et apprentissage**, comparer W et C ainsi que la courbe de perte. Dans **Dataset du TP7**, examiner les exemples ayant servi à l’apprentissage. Le même jeu est accessible depuis le TP7.

Pour reproduire l’entraînement, sélectionner **BBC News → Une catégorie → Politics**, sans racinisation. Conserver les valeurs par défaut des captures des TP7 et TP8. La fenêtre comporte jusqu’à 2 voisins de chaque côté. Chaque couple positif reçoit 5 négatifs tirés avec α = 0,75. Les vecteurs ont 50 coordonnées. L’apprentissage utilise des lots de 4 096 triplets pendant 150 époques avec η = 0,1. Le cas K = 2 du début du TP7 est un exemple de calcul manuel. Les scores précis dépendent du corpus, du découpage, des tirages et de l’initialisation.

Ces commandes écrivent dans de nouveaux dossiers d’expérimentation. La seconde génère son propre dataset puis entraîne le modèle. Pour réutiliser exactement un jeu déjà enregistré, choisir ce jeu dans **Données d’entraînement** sur la page TP8.

```powershell
python TP7.py --category politics --out outputs/interface/TP7_essai
python TP8.py --category politics --out outputs/interface/TP8_essai
```

- `vocab.csv` donne l’identifiant de chaque mot, son effectif, sa probabilité unigramme, sa probabilité de bruit et la cumulée. Les identifiants commencent à 0.
- `dataset.csv.gz` contient les colonnes numériques `center,context,label`. La valeur 1 désigne une paire observée et 0 un exemple de bruit. Chaque positif est suivi de K négatifs. `groupes.npy` stocke les mêmes exemples sous forme compacte, une ligne par positif avec le centre, le contexte et les K mots de bruit. `dataset.json` conserve les paramètres du tirage.
- Le vocabulaire recense tous les tokens, y compris les nombres et les mots isolés. Le rayon L est appliqué à gauche et à droite dans chaque phrase comportant au moins deux mots. Les marqueurs sont exclus. Le tirage suit les fréquences élevées à α et normalisées, avec rejet du centre et du contexte positif. Les répétitions de bruit sont possibles. Un vocabulaire de trois mots est nécessaire.
- Le réseau calcule le produit scalaire des deux vecteurs. BCEWithLogitsLoss, SGD et momentum 0,9 suivent le bonus. Les mini-lots sont mélangés par blocs. `sgns.pt` regroupe poids, vocabulaire et paramètres. `loss.csv` contient la perte moyenne par époque.
- `W.npy` et `W.txt` contiennent les vecteurs cibles. `C.npy` et `C.txt` contiennent les vecteurs de contexte. Chacune de ces matrices a |V| lignes et d colonnes dans l’ordre de `vocab.csv`. Les fichiers TXT sont numériques sans en-tête.
- Pour lire les embeddings, repérer un identifiant `i` dans `vocab.csv`. La ligne numéro `i + 1` de `W.txt` est son vecteur cible et la même ligne de `C.txt` est son vecteur de contexte. `target.csv` réunit directement les colonnes `id, word, d1, …, d50`. Les 500 premiers exemples d’apprentissage décodés sont dans `exemples.csv`.
- `training.json` donne les paramètres et les mots choisis. `top50.csv` exclut le mot de départ. `top50_support.csv` l’inclut comme dans la capture de la page 3. `similarity.csv` donne la comparaison entre deux mots.
- **Best Similar Words** renvoie au plus 50 voisins, hors requête par défaut. Cocher l’option d’inclusion pour retrouver l’affichage de la capture. **Similarity** compare deux mots. Les requêtes doivent appartenir au vocabulaire affiché, y compris en cas de racinisation. Essayer `minister` et `uk` sur le modèle Politics.

### Neural Language Model

Dans **Travaux supplémentaires de l’enseignant → Neural Language Model**, choisir le résultat **NeuralLM_Classification**. Essayer `the premier`, `told the` ou `an ai`, puis cliquer sur **Prédire le prochain mot**. Le réseau affiche les candidats et leur probabilité. Les exemples sont en anglais comme les documents.

Le réseau enregistré dans `outputs/interface/NeuralLM_Classification/` a reçu les 20 textes de `outputs/TP6/test.csv`. L’interface lit les articles originaux du TP6 si cet export manque. Les catégories ne sont jamais utilisées pour prédire un mot. Le classifieur des TP5 et TP6 conserve son propre apprentissage séparé. Ce petit modèle sert à une démonstration sur ses textes d’apprentissage. Une estimation de la généralisation nécessiterait un autre corpus d’évaluation.

Pour prédire immédiatement, puis pour reproduire l’apprentissage dans un dossier séparé, utiliser respectivement les commandes suivantes.

```powershell
python neural_lm.py --predict-only outputs/interface/NeuralLM_Classification --phrase "the premier" --top 5
python neural_lm.py --source outputs/TP6/test.csv --context 2 --epochs 20 --phrase "the premier" --out outputs/interface/NeuralLM_essai
```

Pour obtenir le CSV du TP6 sur une installation neuve, lancer `python TP6.py`. Pour un autre corpus, fournir à `--source` un TXT ou un CSV contenant une colonne `text`.

La deuxième option de la page supplémentaire entraîne un réseau à propagation avant sur des fenêtres ordonnées. Cette architecture est un choix pour la consigne supplémentaire. Les embeddings de chaque position sont concaténés, suivis d’une couche tanh et d’une projection sur le vocabulaire. L’apprentissage utilise CrossEntropyLoss et Adam. La prédiction applique softmax à la sortie complète avant de trier les candidats.

Dans `outputs/NeuralLM/`, `sequences.csv` associe les contextes à leur prochain mot via `vocab.csv`. Le début d’une phrase est complété par `<s>`. Par défaut, les 5 000 mots les plus fréquents servent de cibles. Les autres sont codés par `<unk>` en entrée et exclus des cibles. Régler la limite sur 0 pour conserver tous les mots. Les colonnes sont décodées dans l’interface. Le fichier `neural_lm.pt` contient les paramètres, le lexique et les poids rechargés pour chaque prédiction. Essayer `the prime`. Les probabilités des seuls meilleurs candidats peuvent totaliser moins de 1.

## Séparation des données de classification

Les seules données d’apprentissage sont les 510 articles Business, 386 Entertainment, 417 Politics, 511 Sport et 401 Tech de la BBC. Les dossiers de classes sont lus dans cet ordre. Les mots vides anglais de NLTK sont retirés avant la racinisation facultative. Le vocabulaire, les effectifs par classe, les a priori et les probabilités lissées sont calculés uniquement sur ces 2 225 articles.

Le TP6 lit séparément les fichiers 001.txt à 020.txt et leurs étiquettes dans `BBC_classification_testing/Classification/`. Les mots inconnus sont ignorés. Les labels servent uniquement à mesurer l’exactitude. L’interface réutilise le classifieur tant que le corpus et la racinisation ne changent pas. Les tests de prédiction libre n’entrent pas dans le score des 20 articles.

## Résultats livrés et vérifications

| Calcul | Résultat |
| --- | --- |
| TP1, Tech 003, Porter | 236 tokens, 122 formes et 118 racines |
| TP2, BBC entière | 44 387 phrases |
| TP3, BBC entière | 952 773 unigrammes, 952 770 quadrigrammes |
| TP4, Manchester manager United | manchester united manager |
| TP5 | 33 828 mots × 5 classes |
| TP6 | 13 prédictions correctes sur 20, soit 65 % |
| TP7, BBC entière | 33 977 entrées, 3 189 922 positifs et 15 949 610 négatifs |
| TP8, Politics | 11 905 × 50 pour chacune des matrices W et C |
| Dataset associé au modèle TP8, Politics | 707 890 positifs et 3 539 450 négatifs, soit 4 247 340 triplets |
| Cosinus sur W, Politics | « minister » (ligne 6 798 de W.txt) et « uk » (ligne 10 902) donnent 0,597456. Le voisin le plus proche de « minister » est « deputy » à 0,829246. |
| Réseau de langue, Text Classification | 5 167 séquences et 1 783 mots distincts. « the premier » → « league » à 90,75 % |
| Réseau de langue, Politics | « the prime » → « minister » à 98,34 % |

Les totaux varient selon la segmentation. Les balises remplacent la ponctuation finale dans le TP1 par défaut. La vue des tokens bruts garde les points de l’exemple de la page 22. Les sigles, les décimales, les montants et les mots composés sont protégés. Les fragments sans mot ni nombre sont écartés. Pour Business, cette règle donne 8 572 phrases et 186 362 unigrammes, contre 8 576 et 186 345 dans les captures. Les nombres affichés proviennent des calculs sur les fichiers locaux.

Le modèle SGNS conforme aux réglages du support utilise les 417 articles Politics. Le réseau de langue Text Classification utilise un contexte de 2 mots, des embeddings de dimension 32, 64 neurones cachés, des lots de 256, 20 époques et un taux de 0,005. Les deux utilisent la graine 42 sans racinisation. Les anciens modèles Politics restent disponibles dans `outputs/TP8/` (10 époques) et `outputs/NeuralLM/` (contexte de 3 mots).

Les tests dans `tests/` couvrent les formules sur de petits corpus, la séparation des fichiers réels, le recalcul des probabilités de Naïve Bayes, les deux réseaux et les parcours Streamlit AppTest. Ils écrivent leurs résultats dans des dossiers temporaires. Les fonctions communes résident dans `corpus.py`, `preprocessing.py`, `nb_core.py` et `training.py`. Chaque TP s’exécute sans lancement préalable d’un autre TP.

Corpus BBC News 2004–2005. Voir `bbc/README.TXT` pour la provenance et les droits des articles. Référence de la collection, D. Greene et P. Cunningham, *Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering*, ICML 2006.
#   t p - t a l n  
 