"""Interface unique des huit TP et des deux travaux supplémentaires."""
from datetime import datetime
import json
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

import corpus
import TP1
import TP2
import TP3
import TP4
import TP5
import TP6
import TP7

CLASSIFICATION = "Text Classification · TP6"
SUPPORT = {"TP8": "TP8_Politics_150", "NeuralLM": "NeuralLM_Classification"}

st.set_page_config(page_title="Atelier TALN", page_icon="📚", layout="wide")
PAGES = [
    "TP1 — Text Preprocessing",
    "TP2 — Text Preprocessing, Part 2",
    "TP3 — N-Gram Language Model, Part 1",
    "TP4 — N-Gram Language Model, Part 2",
    "TP5 — Text Classification, Part 1",
    "TP6 — Text Classification, Part 2",
    "TP7 — Word Embedding, Part 1",
    "TP8 — Word Embedding, Part 2",
    "Travaux supplémentaires de l’enseignant",
]


@st.cache_data(show_spinner="Lecture du corpus…", max_entries=4)
def read(source, raw=None):
    return corpus.load(source, raw)


@st.cache_data(show_spinner="Vérification des 2 225 articles BBC…")
def official_bbc():
    return corpus.training_data()


@st.cache_resource(show_spinner="Apprentissage de Naïve Bayes…", max_entries=4)
def classifier(data, algo):
    # La clé de cache ne contient aucune information du jeu de test.
    return TP5.learn(data, algo)


def upload(label, key):
    file = st.file_uploader(label, type=["txt", "csv", "zip"], key=key,
                            help="CSV avec text et éventuellement category, ou ZIP de dossiers de TXT.")
    if file is None:
        st.info("Sélectionnez un fichier pour continuer.")
        st.stop()
    return read(file.name, file.getvalue()), file.name


def controls(page, language=False):
    with st.sidebar:
        st.divider()
        st.subheader("Corpus")
        if page in (5, 6):
            st.markdown("**Entraînement · BBC News**")
            st.caption("2 225 articles répartis en cinq classes.")
            if page == 6:
                st.markdown("**Test · 20 articles séparés**")
                st.caption("BBC_classification_testing / Classification")
            return "BBC News", official_bbc(), "Corpus complet"
        sources = ["BBC News", "Importer", "Chemin local", "Texte libre"]
        if language:
            sources.insert(0, CLASSIFICATION)
        choice = st.selectbox("Source", sources)
        if choice == CLASSIFICATION:
            path = corpus.OUTPUTS / "TP6" / "test.csv"
            # Le CSV du TP6 rassemble les articles sans ajouter les fichiers _label au texte.
            data = read(str(path), path.read_bytes()) if path.is_file() else TP6.official_test()
            st.caption("Seul le texte des articles sert à prédire le mot suivant. Les catégories sont ignorées.")
            return choice, data, "Corpus complet"
        if choice == "BBC News":
            df, source = read(str(corpus.BBC)), choice
        elif choice == "Importer":
            df, source = upload("Corpus d’étude", "source")
        elif choice == "Chemin local":
            source = st.text_input("Dossier ou fichier", str(corpus.BBC))
            if not source.strip():
                st.stop()
            df = read(source)
        else:
            text = st.text_area("Texte à analyser", TP1.EXAMPLE_TEXT, height=155)
            df, source = read("texte.txt", text.encode()), "Saisie"
        scope = st.radio("Sélection", ["Un article", "Une catégorie", "Corpus complet"], key="scope")
        if scope != "Corpus complet":
            category = st.selectbox("Catégorie", df.category.unique(), format_func=str.capitalize)
            df = df[df.category == category]
            scope = category.capitalize()
        return source, df, scope


def select_data(page, language=False):
    source, df, scope = controls(page, language)
    if page not in (5, 6) and source != CLASSIFICATION and st.session_state["scope"] == "Un article":
        n = st.sidebar.number_input("N° d’article", 1, len(df), 1)
        df = df.iloc[n-1:n]
        scope += f" / {n:03d}"
    norm = page == 1 or st.sidebar.checkbox("Normaliser le texte")
    algo = st.sidebar.selectbox("Racinisation", list(TP1.STEMMERS)) if norm else None
    identity = (source, scope, algo, hash(tuple(df.text)), hash(tuple(df.category)))
    st.caption(f"{source}   /   {scope}   ·   {len(df):,} article(s)   ·   {algo or 'Sans racinisation'}")
    with st.expander("Consulter et télécharger la sélection", expanded=page == 1):
        st.text_area("Contenu", corpus.display_text(df), height=240, disabled=True, key=str(identity))
        st.download_button("Corpus CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "corpus.csv", "text/csv", on_click="ignore")
    return df, algo, identity


def new_folder(name):
    return corpus.output(f"interface/{name}_{datetime.now():%Y%m%d_%H%M%S_%f}")


def downloads(folder):
    with st.expander("Télécharger les fichiers"):
        st.caption(str(folder))
        files = sorted((f for f in folder.iterdir() if f.is_file()), key=lambda f: f.stat().st_size)
        file = st.selectbox("Fichier", files, format_func=lambda f: f.name, key=f"file_{folder.name}")
        if file:
            st.download_button(f"Télécharger • {file.stat().st_size / 1e6:.2f} Mo",
                               file.read_bytes(), file.name, key=str(file), on_click="ignore")


def table(df, size=500, key="table"):
    start = 0
    if len(df) > size:
        n = st.number_input(f"Page · {len(df):,} lignes", 1, (len(df)+size-1)//size, 1, key=key)
        start = (n-1)*size
    st.dataframe(df.iloc[start:start+size], hide_index=True, width="stretch",
                 alt="Résultats par ligne pour " + ", ".join(map(str, df.columns[:4])))


def measures(**items):
    for col, (label, value) in zip(st.columns(len(items)), items.items()):
        col.metric(label, value, border=True)


def execute(name, label, key, function):
    if st.button(label, type="primary"):
        folder = new_folder(name)
        with st.spinner("Calcul en cours…"):
            result = function(folder)
        st.session_state.result = key, result, folder
    previous, value, folder = st.session_state.get("result", (None, None, None))
    if key != previous:
        st.stop()
    downloads(folder)
    return value, folder


def exercises(page, df, algo, identity):
    key = (page, identity)
    if page == 1:
        st.subheader("Tokenisation et racinisation")
        st.caption("L’exemple de l’énoncé est disponible dans Source → Texte libre.")
        if identity[0] == "Saisie":
            with st.expander("Tokens bruts avant les balises · page 22"):
                st.code(str(TP1.raw_tokens(df.text.iloc[0])), language=None, wrap_lines=True)
        punctuation = st.checkbox("Conserver aussi les séparateurs . ! ?")
        (tokens, counts), _ = execute("TP1", "Analyser le texte", (key, punctuation),
                                      lambda out: TP1.run(df, out, algo, punctuation))
        measures(Tokens=len(tokens), **{"Après racinisation": len(tokens[algo]),
                 "Formes distinctes": len(counts["Token"]), "Racines": len(counts[algo])})
        for tab, data in zip(st.tabs(["Avant / après", "Vocabulaire", "Racines"]),
                             [tokens, counts["Token"], counts[algo]]):
            with tab:
                table(data, key=str(data.columns))
    elif page == 2:
        st.subheader("Nuage de mots et segmentation")
        a, b = st.columns(2)
        limit = a.slider("Mots dans le nuage", 10, 300, 120)
        remove = b.checkbox("Retirer les mots vides du nuage", True)
        (phrases, freq), folder = execute("TP2", "Générer le nuage et les phrases", (key, remove, limit),
                                         lambda out: TP2.run(df, out, algo, remove, limit))
        measures(Phrases=len(phrases), **{"Termes du nuage avant limite": len(freq)})
        st.image(str(folder / "nuage.png"), alt="La taille des mots reflète leur fréquence après filtrage.")
        table(phrases)
        st.bar_chart(freq.head(15), x="Mot", y="Fréquence", sort=False,
                     alt="Fréquences des quinze termes les plus courants du nuage.")
    elif page == 3:
        a, b = st.columns(2)
        n = a.selectbox("Ordre", [1, 2, 3, 4], format_func=lambda i: ["Unigram", "Bigram", "Trigram", "4-gram"][i-1])
        marked = a.checkbox("Tokens du TP1 avec balises", True, help="Décocher pour la variante historique sur mots alphabétiques.")
        concat = b.checkbox("Concaténer les articles", True)
        stop = bool(algo) and b.checkbox("Retirer les mots vides")
        (result, total), _ = execute("TP3", "Générer les N-grammes", (key, n, concat, stop, marked),
                                     lambda out: TP3.run(df, out, algo, n, concat, stop, marked))
        measures(Occurrences=total, **{"N-grammes distincts": len(result)})
        if len(result):
            st.bar_chart(result.head(12), x=result.columns[0], y="Frequency", sort=False,
                         alt="Les douze n-grammes les plus fréquents de la sélection.")
            query = st.text_input("Filtrer les N-grammes")
            table(result[result.iloc[:, 0].str.contains(query.lower(), regex=False)] if query else result)
        else:
            st.info("Sélection trop courte pour cet ordre.")
    elif page == 4:
        reorder = st.radio("Estimation", ["Mot suivant", "Séquence entière"], horizontal=True) == "Séquence entière"
        phrase = st.text_input("Mots à ordonner" if reorder else "Contexte",
                               "Manchester manager United" if reorder else "the")
        if reorder:
            st.caption("Toutes les permutations distinctes, sans balises. Le temps de calcul croît très vite (10 mots distincts donnent 3 628 800 ordres).")
            first = st.checkbox("Inclure P(w₁)")
            laplace = st.checkbox("Lissage de Laplace")
            weight, k = 0.5, 10
        else:
            weight = st.slider("Poids du bigramme λ₁", 0., 1., .5, .05)
            st.caption(f"Un mot → bigramme seul. Deux mots ou plus → λ₂ = {1-weight:.2f}.")
            k = st.number_input("Candidats", 1, 100, 10)
            first = laplace = False
        stop = bool(algo) and st.checkbox("Retirer les mots vides")
        params = (phrase, weight, k, reorder, first, laplace, stop)
        result, _ = execute("TP4", "Estimer", (key, params), lambda out: TP4.run(df, out, algo, *params))
        if reorder and result.attrs.get("n_combinations", 0) > len(result):
            st.caption(f"{result.attrs['n_combinations']:,} ordres évalués et exportés. Les 500 meilleurs sont affichés.")
        if result.empty or (reorder and result.iloc[0, 1] == 0):
            st.warning("Aucune suite de probabilité positive dans ce corpus.")
        else:
            st.success(f"Meilleure proposition · {result.iloc[0, 0]}  ·  P = {result.iloc[0]['Probability' if reorder else 'P']:.6g}")
        table(result)
    elif page == 5:
        st.subheader("Naïve Bayes multinomial")
        st.caption("Suppression des mots vides anglais et des balises de phrase. Lissage de Laplace α = 1.")
        (nb, labels), _ = execute("TP5", "Apprendre les probabilités", key, lambda out: TP5.save(df, out, classifier(df, algo), algo))
        measures(Documents=nb.n_docs, Vocabulaire=nb.V, Classes=len(nb.class_names))
        st.bar_chart(pd.DataFrame({"Classe": nb.class_names, "P(c)": nb.priors}), x="Classe", y="P(c)",
                     alt="Proportion des articles d’apprentissage dans chaque catégorie BBC.")
        a, b, c = st.tabs(["Articles et étiquettes", "P(c)", "P(w | c)"])
        with a:
            table(labels, key="labelpage")
        b.dataframe(nb.class_prob_table(), hide_index=True, alt="Probabilités a priori des cinq classes BBC.")
        with c:
            cond = nb.conditional_table()
            word = st.text_input("Chercher un mot")
            table(cond[cond.iloc[:, 0] == word.lower()] if word else cond, key="condpage")
    elif page == 6:
        choice = st.radio("Évaluation officielle ou prédiction libre", ["BBC · 20 articles", "Importer pour prédire", "Saisir un article"], horizontal=True)
        if choice != "BBC · 20 articles":
            st.caption("Prédiction supplémentaire, indépendante du score officiel.")
        test = None
        if choice == "Importer pour prédire":
            test, _ = upload("Documents à classer", "test")
        elif choice == "Saisir un article":
            text = st.text_area("Texte de test", "Manchester United won the football match.")
            test = corpus.load("test.txt", text.encode())
        check = None if test is None else (tuple(test.text), tuple(test.category))
        label = "Évaluer les 20 articles" if test is None else "Classer le texte"
        (result, scores, rate, docs), _ = execute("TP6", label, (key, check),
                                                lambda out: TP6.evaluate(classifier(df, algo), out, algo, test))
        if rate[2]:
            measures(Exactitude=f"{rate[0]:.1%}", **{"Bien classés": f"{rate[1]} / {rate[2]}"})
        i = st.number_input("N° du document de test", 1, len(result), 1)
        row = result.iloc[i-1]
        st.success(f"Classe {row['Prédit']} · {row['Prédiction']}   /   Référence · {row['Catégorie'] if row['Réel'] else 'inconnue'}")
        if not row["Connus"]:
            st.warning("Aucun mot connu. Seuls les a priori déterminent la prédiction.")
        st.text_area("Document", docs.text.iloc[i-1], height=155, disabled=True, key=f"doc_{i}_{hash(docs.text.iloc[i-1])}")
        table(scores[scores.Article == i])
        st.subheader("Ensemble des prédictions")
        table(result)



def training_options(neural=False, classification=False):
    if neural:
        dim, batch, epochs, lr = 32, 256, 20 if classification else 5, 0.005
    else:
        import TP8
        dim, batch = TP8.DIMENSION, TP8.BATCH_SIZE
        epochs, lr = TP8.EPOCHS, TP8.LEARNING_RATE
    a, b, c, d = st.columns(4)
    return dict(dim=a.number_input("Dimension d", 2, 512, dim),
                batch=b.number_input("Taille du lot", 1, 16384, batch),
                epochs=c.number_input("Époques", 1, 500, epochs),
                lr=d.number_input("Taux η", 0.0001, 1., lr, format="%.4f", step=0.001))


def tracker():
    bar = st.progress(0, text="Préparation des exemples…")

    def update(epoch, epochs, loss):
        bar.progress(epoch/epochs, text=f"Époque {epoch}/{epochs} · Perte {loss:.5f}")
    return update


def saved(prefix, filename):
    dirs = sorted((corpus.OUTPUTS / "interface").glob(f"{prefix}_*"), reverse=True)
    # Permettre d'inspecter au TP7 les tirages exacts du modèle livré au TP8.
    if prefix == "TP7":
        dirs.append(corpus.OUTPUTS / "interface" / SUPPORT["TP8"])
    return [d for d in dirs + [corpus.OUTPUTS / prefix] if (d / filename).is_file()]


def model_choice(prefix, filename):
    choices = saved(prefix, filename)
    if not choices:
        st.info("Lancer un entraînement pour interroger le modèle.")
        st.stop()
    if corpus.OUTPUTS / prefix in choices:
        choices.insert(0, choices.pop())
    preferred = corpus.OUTPUTS / "interface" / SUPPORT.get(prefix, "")
    if preferred in choices:
        choices.insert(0, choices.pop(choices.index(preferred)))
    folder = st.selectbox("Résultat à explorer", choices, format_func=lambda d: d.name,
                          key=f"model_{prefix}")
    info = folder / "selection.txt"
    if info.exists():
        st.caption(info.read_text(encoding="utf8"))
    downloads(folder)
    return folder


def curve(folder):
    values = pd.read_csv(folder / "loss.csv")
    st.line_chart(values, x="epoch", y="loss", color="#00766C", height=210,
                  alt="Évolution de la perte moyenne à chaque époque d’entraînement.")


def show_dataset(folder):
    vocab, groups = TP7.load(folder)
    measures(Vocabulaire=len(vocab), Positifs=len(groups), Négatifs=groups[:, 2:].size)
    with st.expander("Vocabulaire et probabilités de tirage"):
        table(vocab, key="vocabpage")
        st.json((folder / "dataset.json").read_text())
    mode = st.radio("Affichage des paires", ["One center", "Entire centers", "Entire dataset"],
                    horizontal=True, index=2, help="Un centre, tous les couples positifs ou les triplets complets.")
    center = ""
    if mode == "One center":
        center = st.text_input("Centre", "bank" if "bank" in vocab.word.values else vocab.word.iloc[0])
    _, total = TP7.page(vocab, groups, mode, center, size=1)
    n = st.number_input(f"Page · {total:,} lignes", 1, (total+499)//500, 1, key=f"{mode}_{center}_{folder.name}")
    block, _ = TP7.page(vocab, groups, mode, center, offset=(n-1)*500)
    table(block)


def embedding(page, df, algo, identity):
    training = page != 7
    prefix = "TP8" if training else "TP7"
    st.subheader("Skip-Gram avec échantillonnage négatif" if training else "Exemples positifs et négatifs")
    st.caption("Chapitre VI · TP7 — Vocabulaire et triplets (centre, contexte, label) · TP8 — Apprentissage de W et C")
    source = None
    if training:
        import TP8
        source = st.selectbox("Données d’entraînement", [None] + saved("TP7", "groupes.npy"),
                              format_func=lambda p: p.name if p else "Générer depuis la sélection")
    if source is None:
        a, b, c = st.columns(3)
        window = a.number_input("Rayon L", 1, 10, TP7.WINDOW)
        k = b.number_input("Négatifs K", 1, 20, TP7.NEGATIVES)
        alpha = c.slider("Exposant α", 0., 1., TP7.ALPHA, 0.05)
        if len(df) > 100:
            st.warning("Le traitement de millions de paires peut être long sur CPU. Un article suffit pour tester les réglages.")
    else:
        st.caption("Le vocabulaire, la normalisation et les exemples proviennent du dataset enregistré.")
        if (source / "selection.txt").exists():
            st.info((source / "selection.txt").read_text(encoding="utf8"))
        st.json((source / "dataset.json").read_text())
    if training:
        st.caption("Réglages du support · L = 2 · K = 5 · α = 0,75 · d = 50 · lots de 4 096 · 150 époques · η = 0,1")
        params = training_options()
    if st.button("SGNS" if training else "Générer le dataset", type="primary"):
        folder = new_folder(prefix)
        with st.spinner("Préparation du dataset…"):
            if source is None:
                vocab, groups = TP7.run(df, folder, algo, window, k, alpha)
            else:
                vocab, groups = TP7.reuse(source, folder)
            description = f"{identity[0]} · {identity[1]} · {algo or 'Sans racinisation'}" if not source else source.name
            (folder / "selection.txt").write_text(description, encoding="utf8")
        if training:
            TP8.train(folder, vocab, groups, progress=tracker(), **params)
        st.session_state[f"model_{prefix}"] = folder
    st.divider()
    st.subheader("Explorer un modèle enregistré" if training else "Explorer les exemples enregistrés")
    folder = model_choice(prefix, "sgns.pt" if training else "groupes.npy")
    if not training:
        show_dataset(folder)
        return
    if (folder / "training.json").exists():
        settings = json.loads((folder / "training.json").read_text(encoding="utf8"))
        st.caption(f"Modèle chargé · {settings['epochs']} époques · lots de {settings['batch']} · "
                   f"L = {settings['window']} · K = {settings['k']} · α = {settings['alpha']} · "
                   f"d = {settings['dim']} · η = {settings['lr']}")
    a, b, c = st.tabs(["Similarité", "Matrices et apprentissage", "Dataset du TP7"])
    with b:
        curve(folder)
        name = st.radio("Matrice", ["W", "C"], horizontal=True)
        names, matrix = TP8.vectors(folder, name)
        st.caption(f"{name} · {len(names):,} lignes × {matrix.shape[1]} dimensions · ordre de vocab.csv")
        st.caption("L’identifiant i correspond à la ligne i + 1 du fichier numérique sans en-tête. "
                   "Le fichier target.csv associe les mots aux coordonnées de W.")
        frame = pd.DataFrame(matrix, columns=[f"d{i+1}" for i in range(matrix.shape[1])])
        frame.insert(0, "Mot", names)
        table(frame, key="matpage")
    with c:
        try:
            show_dataset(folder)
        except ValueError as exc:
            st.warning(str(exc))
    with a:
        space = st.selectbox("Vecteurs utilisés", ["W", "C", "W + C"])
        left, right = st.columns(2)
        word = left.text_input("Word", "minister" if "minister" in names else names[0], key=f"first_{folder.name}")
        other = right.text_input("with Word", "uk" if "uk" in names else names[1], key=f"second_{folder.name}")
        include = st.checkbox("Inclure le mot demandé comme dans la capture")
        left, right = st.columns(2)
        nearest = left.button("Best Similar Words")
        compare = right.button("Similarity")
        if nearest:
            result = TP8.cosines(folder, word, source=space, include_self=include)
        elif compare:
            result = TP8.cosines(folder, word, other, space)
        else:
            return
        st.caption(f"{word} · {space} · {len(result)} résultat(s)")
        table(result)
        st.download_button("Télécharger les similarités", result.to_csv(index=False), "similarites.csv", on_click="ignore")


def neural(df, algo, identity):
    import neural_lm as lm
    st.subheader("Neural Language Model")
    st.caption("Contexte ordonné → embeddings → couche cachée tanh → distribution du prochain mot.")
    a, b, c = st.columns(3)
    classification = identity[0] == CLASSIFICATION
    context = a.number_input("Mots de contexte", 1, 20, 2 if classification else 3)
    hidden = b.number_input("Neurones cachés", 4, 512, 64)
    limit = c.number_input("Vocabulaire max. (0 = tous)", 0, 100000, 5000)
    params = training_options(True, classification)
    if st.button("Entraîner le réseau", type="primary"):
        folder = new_folder("NeuralLM")
        lm.run(df, folder, algo, context=context, hidden=hidden, max_vocab=limit, progress=tracker(), **params)
        (folder / "selection.txt").write_text(f"{identity[0]} · {identity[1]} · {algo or 'Sans racinisation'}", encoding="utf8")
        st.session_state.model_NeuralLM = folder
    st.divider()
    st.subheader("Prédiction avec un modèle enregistré")
    folder = model_choice("NeuralLM", "neural_lm.pt")
    _, vocab, config = lm.load(folder)
    measures(Séquences=config["examples"], Vocabulaire=len(vocab), Contexte=config["context"])
    example = "the premier" if "premier" in vocab and "league" in vocab else "the prime"
    phrase = st.text_input("Début de phrase", example, key=f"phrase_{folder.name}")
    top = st.slider("Nombre de candidats", 1, 50, 10)
    if st.button("Prédire le prochain mot"):
        tokens, result = lm.predict(folder, phrase, top)
        st.text("Contexte utilisé  ·  " + " ".join(tokens))
        if "<unk>" in tokens:
            st.warning("Au moins un mot inconnu a été codé par <unk>.")
        st.success(f"{result.iloc[0, 0]}  ·  {result.iloc[0, 1]:.2%}")
        table(result)
        st.bar_chart(result, x="Mot", y="Probabilité", sort=False,
                     alt="Probabilité des prochains mots classés du plus probable au moins probable.")
        st.download_button("Télécharger les candidats", result.to_csv(index=False), "prediction.csv", on_click="ignore")
    with st.expander("Séquences, paramètres et perte"):
        st.caption("Les 500 premières séquences sont décodées ici. Le CSV complet contient leurs identifiants.")
        table(lm.preview(folder))
        st.json(config)
        curve(folder)


def main():
    st.sidebar.title("Atelier TALN")
    st.sidebar.caption("USTHB   /   MASTER 2 SII")
    name = st.sidebar.radio("Travaux pratiques", PAGES)
    page = PAGES.index(name)+1
    st.title(name)
    extra = None
    if page == 9:
        extra = st.radio("Travail", ["Word Embeddings / Skip-Gram", "Neural Language Model"], horizontal=True)
    df, algo, identity = select_data(page, language=extra == "Neural Language Model")
    if page <= 6:
        exercises(page, df, algo, identity)
    elif extra == "Neural Language Model":
        neural(df, algo, identity)
    else:
        embedding(page, df, algo, identity)


try:
    main()
except (ValueError, OSError, BadZipFile, RuntimeError, MemoryError) as exc:
    st.error(str(exc) or "Mémoire insuffisante. Choisir une sélection plus petite.")
