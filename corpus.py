"""Entrées et sorties communes. Aucun état Streamlit."""
import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np
from preprocessing import split_into_sentences, words

ROOT = Path(__file__).resolve().parent
BBC = ROOT / "bbc"
TEST = ROOT / "BBC_classification_testing/Classification"
OUTPUTS = ROOT / "outputs"


def decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def load(source=BBC, raw=None):
    """Lit un dossier, un ZIP sans extraction, un CSV ou un document texte."""
    path = Path(source)
    if raw is None and not path.exists():
        raise FileNotFoundError(f"Source introuvable · {path}")
    kind = path.suffix.lower()
    # Chaque ligne doit représenter un document avec sa catégorie, son identifiant et son texte.
    rows = []

    def article(name, read):
        p = Path(name)
        # Exclure les fichiers auxiliaires, en particulier les étiquettes, pour éviter de les
        # compter comme articles.
        if (p.suffix.lower() != ".txt" or "__MACOSX" in p.parts
                or p.name.lower().startswith(("readme", ".")) or p.stem.endswith("_label")):
            return
        # Déduire la catégorie du dossier parent et l'identifiant du nom de fichier sans extension.
        rows.append((p.parent.name or "texte", p.stem, decode(read())))

    if raw is None and path.is_dir():
        # Trier les chemins pour retrouver les mêmes articles lors d'une nouvelle exécution.
        for p in sorted(path.rglob("*")):
            if p.is_file():
                article(p.relative_to(path), p.read_bytes)
    elif kind == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw) if raw is not None else path) as z:
            # Additionner les tailles décompressées annoncées avant de lire le contenu de l'archive.
            if sum(i.file_size for i in z.infolist()) > 250_000_000:
                raise ValueError("Archive trop volumineuse après décompression (250 Mo maximum).")
            for name in z.namelist():
                article(name, lambda: z.read(name))
    elif kind == ".csv":
        df = pd.read_csv(io.StringIO(decode(raw if raw is not None else path.read_bytes())),
                         dtype=str, keep_default_na=False)
        # Uniformiser les en-têtes du CSV pour reconnaître aussi « Text » ou « CATEGORY ».
        df.columns = df.columns.str.strip().str.lower()
        if "text" not in df:
            raise ValueError("Colonne text manquante.")
        # Un CSV sans classe reste utilisable pour les traitements qui ne nécessitent aucune
        # étiquette.
        if "category" not in df:
            df["category"] = "texte"
        # Repartir à 1 dans chaque catégorie et écrire les identifiants sur au moins trois chiffres,
        # par exemple 001.
        df["article_id"] = df.groupby("category").cumcount().add(1).astype(str).str.zfill(3)
        # Conserver les trois colonnes dans le même ordre que pour les textes lus depuis un dossier.
        rows = df[["category", "article_id", "text"]]
    elif kind == ".txt":
        # Un fichier TXT isolé correspond à un seul article de la catégorie générique « texte ».
        rows.append(("texte", path.stem, decode(raw if raw is not None else path.read_bytes())))
    else:
        raise ValueError("Choisir un dossier, ZIP, CSV ou TXT.")
    # Réunir les différents formats d'entrée dans une table commune.
    df = pd.DataFrame(rows, columns=["category", "article_id", "text"])
    # Regrouper les variantes de casse et les noms entourés d'espaces sous une même catégorie.
    df["category"] = df.category.str.strip().str.lower()
    # Ne compter que les lignes ayant à la fois un texte et une catégorie non vides.
    df = df[(df.text.str.strip() != "") & (df.category != "")]
    # Vérifier que le filtrage a laissé au moins un document.
    if df.empty:
        raise ValueError("Aucun article exploitable.")
    # Attribuer les numéros une fois les documents invalides éliminés.
    return add_numbering(df)


def add_numbering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trie les articles (catégorie, n° dans la catégorie) puis ajoute :
      n_article : numéro global 1..N
      label_id  : numéro de classe 1..K (ordre alphabétique : Business=1, Entertainment=2,
                  Politics=3, Sport=4, Tech=5)
      label     : nom de la classe
      article   : identifiant affiché « numéro global / numéro dans la classe » (ex. 0001/001)
    """
    df = df.sort_values(["category", "article_id"]).reset_index(drop=True).copy()   # tri puis numérotation de lignes propre
    categories = sorted(df["category"].unique())                       # liste alphabétique des catégories distinctes
    df["n_article"] = np.arange(1, len(df) + 1)                        # numéro global : 1, 2, 3, ..., N
    # dictionnaire {catégorie: numéro de classe}, numérotation à partir de 1
    # Réutiliser le même identifiant pour toutes les lignes d'une catégorie. Sur les cinq classes
    # BBC, Business reçoit 1.
    df["label_id"] = df["category"].map({c: i for i, c in enumerate(categories, start=1)})
    df["label"] = df["category"].str.capitalize()                       # « business » -> « Business »
    df["article"] = df["n_article"].map("{:04d}".format) + "/" + df["article_id"]   # « 0001/001 »
    return df                                                          # tableau enrichi des 4 nouvelles colonnes


def sentences(df, algo=None):
    # Recommencer le découpage à chaque article pour ne jamais relier deux documents.
    for text in df.text:
        # Isoler chaque phrase avant de former les fenêtres de contexte des modèles.
        for sentence in split_into_sentences(text):
            # Extraire les mots dans l'ordre et appliquer la racinisation seulement si un algorithme
            # est fourni.
            tokens = words(sentence, algo)
            # Éliminer les segments qui ne contiennent aucun token exploitable.
            if tokens:
                # Fournir une liste de mots à la fois. Le TP7 et le modèle neuronal peuvent ainsi
                # respecter les frontières des phrases.
                yield tokens


def display_text(df):
    """Restitue l’intégralité de la sélection dans son ordre de lecture."""
    return "\n\n".join(df.text)


def output(name):
    path = OUTPUTS / name
    path.mkdir(exist_ok=True, parents=True)
    return path


# Fixer la correspondance officielle utilisée pour comparer les classes du TP5 et du TP6.
LABELS = {"business": 1, "entertainment": 2, "politics": 3, "sport": 4, "tech": 5}
# Les cinq effectifs de référence s'additionnent pour donner 2 225 articles d'apprentissage.
SIZES = {"business": 510, "entertainment": 386, "politics": 417, "sport": 511, "tech": 401}


def training_data():
    """Seul point d'entrée pour l'apprentissage des TP5 et TP6."""
    # Lire le corpus d'apprentissage BBC séparément des articles de test.
    df = load(BBC)
    # Comparer les effectifs par classe et détecter les identifiants répétés dans une même
    # catégorie.
    if df.category.value_counts().to_dict() != SIZES or df.duplicated(["category", "article_id"]).any():
        raise ValueError("Le dossier bbc doit contenir les 2 225 articles des cinq classes officielles.")
    return df


def cli_parser(name, classification=False):
    """Construire les options communes pour qu'un TP puisse ajouter ses propres paramètres."""
    parser = argparse.ArgumentParser(description=name)
    if not classification:
        parser.add_argument("--source", default=BBC)
    if name == "TP1":
        parser.add_argument("--display", action="store_true", help="Afficher les articles sélectionnés")
    parser.add_argument("--stem", choices=["Porter", "Lancaster", "Snowball"])
    if not classification:
        parser.add_argument("--category")
        parser.add_argument("--article", type=int, help="Numéro à partir de 1")
    parser.add_argument("--out", type=Path, help="Dossier de sortie, par défaut outputs/<TP>")
    return parser


def cli(name, classification=False, *, args=None):
    parser = cli_parser(name, classification)
    if args is None:
        args = parser.parse_args()
    # La classification utilise le corpus officiel complet. Les autres travaux utilisent la source
    # choisie.
    df = training_data() if classification else load(args.source)
    if not classification:
        if args.category:
            # Filtrer la catégorie avant le numéro pour que le rang se rapporte à la sélection
            # affichée.
            df = df[df.category == args.category.lower()]
        if args.article is not None:
            # Le rang demandé commence à 1. Pour le rang 3, iloc[2:3] conserve uniquement la
            # troisième ligne.
            df = df.iloc[args.article-1:args.article]
    # Détecter une catégorie inexistante ou un rang hors de la sélection.
    if df.empty:
        parser.error("Sélection vide")
    if name == "TP1" and args.display:
        print(display_text(df))
    folder = args.out if args.out is not None else OUTPUTS / name
    folder.mkdir(exist_ok=True, parents=True)
    source_label = "BBC News" if classification or args.source == BBC else args.source
    selection = f"{source_label} · {len(df)} article(s) · {args.stem or 'Sans racinisation'}"
    if not classification:
        selection += f" · {args.category or 'Toutes catégories'} · {args.article or 'Tous les articles'}"
    (folder / "selection.txt").write_text(selection, encoding="utf8")
    print(len(df), "article(s) ->", folder)
    return df, folder, args.stem
