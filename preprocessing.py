"""Segmentation, RegexpTokenizer et racinisation utilisés par les TP."""
import re
from functools import lru_cache

from nltk.corpus import stopwords
from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer
from nltk.tokenize import RegexpTokenizer

# Les abréviations sont placées en premier pour éviter de découper U.S.T.H.B.
# Les autres motifs couvrent les exemples de l'énoncé.
# TP1 · Lire les motifs de haut en bas. Le mode i ignore la casse et x autorise les espaces et les
# commentaires dans l’expression régulière.
# Chaque barre verticale introduit une autre possibilité. Le premier motif compatible gagne.
# (?:…) regroupe les caractères sans créer de capture. {2,} exige au moins deux répétitions, + au
# moins une, * zéro ou plus et ? rend l’élément précédent facultatif.
TOKEN_PATTERN = r"""(?ix)
    (?:[a-z]\.){2,}                         # U.S.T.H.B. / u.s.t.h.b.
    | precision[@-]\d+(?:[.,-]\d+)?         # Precision@10 / Precision-453.45
    | [£$€]?\d+(?:[.,-]\d+)*(?:[a-z]+|[%€£$])?  # 2020A, £347, 600€, $1.13bn
    | [a-z]+\d+                             # A2020
    | [a-z]+(?:-[a-z]+)+                    # state-of-the-art
    | [^\W\d_]+                             # mots (lettres Unicode)
    | [.!?]                                 # ponctuation de fin de phrase
"""


def protect_abbreviations(text: str) -> tuple[str, dict[str, str]]:
    """Protège les points des abréviations et des nombres décimaux."""
    # Préparer une table des fragments à rétablir après le découpage de cet article.
    protected_values = {}

    # La fonction interne partage la même table pour tous les remplacements.
    def replace_with_key(value: str, prefix: str) -> str:
        # Créer un repère sans point. Le préfixe distingue un sigle d’une décimale et la taille du
        # dictionnaire fournit le numéro suivant.
        key = f"ZZZ{prefix}{len(protected_values)}ZZZ"
        # Associer le repère au fragment original pour pouvoir le retrouver.
        protected_values[key] = value
        # Fournir au moteur de remplacement le texte provisoire qui masquera les points.
        return key

    # Exemple : U.S.T.H.B. ne doit pas être découpé en plusieurs phrases.
    # Reconnaître au moins deux groupes lettre suivie d’un point, quelle que soit la casse.
    abbreviation_pattern = re.compile(r"(?i)(?:[a-z]\.){2,}")
    # Traiter séparément chaque sigle trouvé dans le texte.
    text = abbreviation_pattern.sub(
        # m.group(0) contient le sigle complet avec ses points. Lui attribuer un repère ABBR.
        lambda m: replace_with_key(m.group(0), "ABBR"), text
    )

    # Exemple : 2020.45, Precision@140.45 et Precision-453.45.
    # On protège uniquement le point situé entre deux chiffres.
    # Appliquer le second remplacement au texte déjà débarrassé des points des sigles.
    text = re.sub(
        # Les assertions à gauche et à droite testent les chiffres voisins sans les consommer. Seul
        # le point est sélectionné.
        r"(?<=\d)\.(?=\d)",
        # Remplacer ce point par un repère DECIMAL. Les chiffres gardent leur position relative.
        lambda m: replace_with_key(".", "DECIMAL"),
        text,
    )

    # Transmettre le texte protégé pour le découpage et la table pour la restauration.
    return text, protected_values


def restore_abbreviations(text: str, mapping: dict[str, str]) -> str:
    # Parcourir les couples formés par le repère et le fragment initial.
    for key, value in mapping.items():
        # Remettre le sigle ou le point décimal à sa place dans la phrase courante.
        text = text.replace(key, value)
    # La phrase restaurée peut maintenant être tokenisée.
    return text


# Créer une seule fois le tokenizer NLTK qui extrait les fragments reconnus par le motif.
TOKENIZER = RegexpTokenizer(TOKEN_PATTERN)
# Relier les choix proposés à l’utilisateur aux trois algorithmes de racinisation de NLTK.
STEMMERS = {
    # Porter applique des règles successives de réduction des suffixes anglais.
    "Porter": PorterStemmer(),
    # Lancaster peut enlever plusieurs suffixes successivement, parfois plus fortement que Porter.
    "Lancaster": LancasterStemmer(),
    # Snowball sélectionne ici ses règles propres à l’anglais.
    "Snowball": SnowballStemmer("english"),
}


# Conserver jusqu’à 150 000 résultats. La clé comprend le mot et la méthode, de sorte que les
# méthodes restent indépendantes.
@lru_cache(maxsize=150_000)
def stem(word, algo):
    # Les balises et les signes de fin ont un rôle structurel dans le texte.
    if word in {"<s>", "</s>", ".", "!", "?"}:
        # Les renvoyer tels quels pour préserver leur fonction.
        return word
    # Appliquer les règles de l’algorithme choisi. Une racine peut être une forme absente du
    # dictionnaire.
    return STEMMERS[algo].stem(word)


# Mémoriser l’unique liste de mots vides pour éviter de la relire à chaque article.
@lru_cache(maxsize=1)
def english_stopwords():
    try:
        # Construire un ensemble immuable à partir de la liste anglaise fournie par NLTK. Le test
        # d’appartenance sert au filtrage.
        return frozenset(stopwords.words("english"))
    # Intercepter le cas où la ressource anglaise manque sur la machine.
    except LookupError as exc:
        # Indiquer la commande nécessaire pour installer exactement cette liste.
        raise ValueError("Installer les mots vides avec python -m nltk.downloader stopwords") from exc


def raw_tokens(text):
    """Exemple du TP1 page 22, avant remplacement des séparateurs."""
    # Passer en minuscules avant l’extraction. « U.S.T.H.B. » devient un seul token « u.s.t.h.b. ».
    return TOKENIZER.tokenize(text.lower())


# TP1 et TP2 · Trouver les frontières avant de placer les balises de phrase.
def split_into_sentences(text, keep_punctuation=False):
    # Masquer les points internes pour que « 3.14 » ne crée aucune coupure.
    protected, mapping = protect_abbreviations(text)
    # Choisir le mode de segmentation selon la présence souhaitée de la ponctuation finale.
    if keep_punctuation:
        # Extraire la suite de caractères précédant la coupure et lui rattacher ses signes terminaux
        # éventuels.
        pieces = re.findall(r"[^?.!\r\n]+[?.!]*", protected)
    else:
        # Découper sur un ou plusieurs séparateurs, y compris les retours à la ligne Windows.
        pieces = re.split(r"[?.!\r\n]+", protected)
    # Écarter les fragments sans lettre ni chiffre, retirer les espaces en bordure et rétablir les
    # points protégés.
    return [restore_abbreviations(s.strip(), mapping) for s in pieces if re.search(r"[^\W_]", s)]


def words(text, algo=None):
    """Ne jamais transformer une balise explicite en mot 's'."""
    # Remplacer les balises déjà présentes par un espace pour séparer les mots voisins.
    cleaned = re.sub(r"</?s>", " ", text, flags=re.I)
    # Éliminer les signes isolés. Le point interne d’un nombre ou d’un sigle reste dans son token.
    tokens = [t for t in raw_tokens(cleaned) if t not in {".", "!", "?"}]
    # Appliquer la même racinisation à chaque token si une méthode est fournie. Sinon garder les
    # formes en minuscules.
    return [stem(t, algo) for t in tokens] if algo else tokens


# TP1 · Construire une suite ordonnée de tokens pour l’article entier.
def tokenize_text(text, keep_punctuation=False):
    # Déterminer si les signes terminaux doivent compter comme des occurrences supplémentaires.
    if keep_punctuation:
        # Variante historique pour comparer les deux modes dans le TP1.
        # Garder les signes de fin au découpage et extraire les tokens bruts de chaque phrase.
        sentences = [raw_tokens(s) for s in split_into_sentences(text, True)]
    else:
        # Par défaut, les signes servent à découper. Seuls les mots et les nombres reconnus passent
        # dans la liste.
        sentences = [words(s) for s in split_into_sentences(text)]
    # Préparer la liste qui réunira toutes les phrases de cet article.
    result = []
    # Récupérer les tokens d’une phrase à la fois, dans l’ordre de lecture.
    for tokens in sentences:
        # Éviter de produire une paire de balises vide.
        if tokens:
            # Ajouter le début, les tokens dépliés par * et la fin. Une phrase de m tokens ajoute
            # donc m + 2 éléments.
            result.extend(["<s>", *tokens, "</s>"])
    # Renvoyer la liste complète avec répétitions pour les comptages des TP1 et TP3.
    return result
