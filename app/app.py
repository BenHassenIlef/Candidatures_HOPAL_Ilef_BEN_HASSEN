"""Application HOPAL — comparaison de LLM pour la découverte de modèles de processus.

Lancement (depuis la racine du dépôt) :  streamlit run app/app.py
"""
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hopal_llm as H  # noqa: E402

st.set_page_config(page_title="HOPAL — LLM et process mining", layout="wide")


# ============================================================== données (mises en cache)
@st.cache_resource(show_spinner="Chargement du journal nettoyé…")
def donnees():
    journal = H.charger_journal()
    net, im, fm, ref, arbre = H.charger_reference()
    return journal, ref, arbre, H.construire_prompt(journal)


journal, REF, ARBRE_REF, PROMPT = donnees()


def famille(modele: str) -> str:
    if modele.startswith("gemma"):
        return "Gemma (ouvert, Google)"
    if modele.startswith("gemini"):
        return "Gemini (propriétaire, Google)"
    return "autre"


def image_resultat(r: dict) -> Path | None:
    if not r.get("valide"):
        return None
    chemin = H.RES / "llm" / "images" / f"{r['date'].replace(':', '-')}_{r['modele']}_r{r['repetition']}.png"
    if not chemin.exists():
        H.image_arbre(r["arbre"], chemin)
    return chemin


def afficher_resultat(r: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modèle valide", "oui" if r["valide"] else "non")
    c2.metric("Essais", r["nb_essais"])
    c3.metric("Erreurs", r["nb_erreurs"])
    c4.metric("Durée", f"{r['duree_totale_s']} s")
    if r.get("erreur_api"):
        st.error(f"Erreur d'API : {r['erreur_api']}")
    for e in r["essais"]:
        titre = f"Essai {e['numero']} — " + (f"❌ {e['erreur_type']}" if e["erreur_type"] else "✅ valide")
        with st.expander(titre, expanded=False):
            if e["erreur_message"]:
                st.warning(e["erreur_message"])
            st.markdown("**Réponse brute du LLM**")
            st.code(e["reponse"] or "(vide)", language=None)
    if r["valide"]:
        st.markdown("**Arbre de processus obtenu**")
        st.code(r["arbre"], language=None)
        st.image(str(image_resultat(r)), caption="Modèle du LLM (BPMN)")
        comp = pd.DataFrame({"LLM": r["metriques"], "Référence": {k: REF[k] for k in r["metriques"]}})
        comp["écart"] = comp["LLM"] - comp["Référence"]
        st.dataframe(comp.style.format("{:.3f}"), width="stretch")


# ============================================================== barre latérale : connexion et paramètres
st.sidebar.title("HOPAL")
st.sidebar.caption("Découverte de modèles de processus par LLM — service d'urgences (données synthétiques)")
cle = st.sidebar.text_input("Clé d'API Google AI Studio", type="password",
                            value=os.environ.get("GEMINI_API_KEY", ""),
                            help="Lue dans la variable d'environnement GEMINI_API_KEY si elle existe.")
client, disponibles, defaut = None, [], {}
if cle:
    try:
        @st.cache_resource(show_spinner="Connexion à l'API…")
        def connexion(c):
            cl = H.client_gemini(c)
            return cl, H.modeles_disponibles(cl)
        client, disponibles = connexion(cle)
        defaut = H.modeles_par_defaut(disponibles)
        st.sidebar.success(f"Connecté — {len(disponibles)} modèles disponibles")
    except Exception as e:
        st.sidebar.error(f"Connexion impossible : {e}")
else:
    st.sidebar.info("Saisissez une clé pour interroger les LLM. Les résultats déjà enregistrés restent consultables.")

modeles = st.sidebar.multiselect("LLM à comparer", disponibles, default=list(defaut.values()),
                                 help="Par défaut : un Gemini Flash, un Gemini Flash-Lite et un Gemma (le plus récent de chaque).")
temperature = st.sidebar.slider("Température", 0.0, 1.0, H.TEMPERATURE, 0.1,
                                help="Identique pour tous les modèles, pour une comparaison équitable.")
max_essais = st.sidebar.number_input("Essais maximum (correction d'erreurs)", 1, 5, H.MAX_ESSAIS)

onglet1, onglet2, onglet3 = st.tabs(["1. Journal et modèle de référence", "2. Interroger un LLM", "3. Comparaison"])

# ============================================================== 1. journal et référence
with onglet1:
    st.header("Journal nettoyé et modèle de référence")
    c = st.columns(4)
    c[0].metric("Événements", f"{len(journal):,}".replace(",", " "))
    c[1].metric("Séjours", journal["case:concept:name"].nunique())
    c[2].metric("Activités", journal["concept:name"].nunique())
    c[3].metric("Variantes", len(H.pm4py.get_variants(journal)))
    st.subheader("Modèle de référence : Inductive Miner infrequent (seuil de bruit 0,2)")
    c = st.columns(4)
    c[0].metric("Fitness", f"{REF['fitness']:.3f}")
    c[1].metric("Précision", f"{REF['précision']:.3f}")
    c[2].metric("F-mesure", f"{REF['F-mesure']:.3f}")
    c[3].metric("Traces conformes", f"{REF['traces conformes (%)']:.0f} %")
    st.image(str(H.RES / "modele_reference_bpmn.png"), caption="Modèle de référence (BPMN)")
    with st.expander("Toutes les métriques et l'arbre de processus"):
        st.dataframe(pd.Series({k: v for k, v in REF.items() if k != "modèle"}, name="valeur"), width="stretch")
        st.code(ARBRE_REF, language=None)

# ============================================================== 2. interroger un LLM
with onglet2:
    st.header("Interroger un LLM en direct")
    with st.expander("Voir le prompt envoyé (rôle, notation, règles, exemple, variantes du journal)"):
        st.code(PROMPT, language=None)
    choix = st.selectbox("LLM", modeles or disponibles or ["(connectez-vous d'abord)"])
    if st.button("Interroger", type="primary", disabled=client is None or not modeles):
        with st.status(f"Interrogation de {choix}…", expanded=True) as statut:
            def suivi(n, err):
                st.write(f"Essai {n} : " + (f"❌ {err.type} — {err.message}" if err else "✅ modèle valide, évaluation…"))
            precedents = [r for r in H.charger_resultats() if r["modele"] == choix]
            res = H.interroger(client, choix, famille(choix), journal, PROMPT, repetition=len(precedents) + 1,
                               max_essais=max_essais, temperature=temperature, journal_suivi=suivi)
            H.sauvegarder(res, PROMPT)
            statut.update(label=f"{choix} : " + ("modèle valide" if res.valide else "échec"),
                          state="complete" if res.valide else "error")
        st.session_state["dernier"] = H.asdict(res)
    if "dernier" in st.session_state:
        afficher_resultat(st.session_state["dernier"])

    st.divider()
    st.subheader("Réponses déjà enregistrées")
    tous = H.charger_resultats()
    if tous:
        etiquettes = {f"{r['modele']} — répétition {r['repetition']} — {r['date']}": r for r in tous}
        sel = st.selectbox("Choisir une réponse", list(etiquettes), index=len(etiquettes) - 1)
        afficher_resultat(etiquettes[sel])
    else:
        st.info("Aucune réponse enregistrée pour l'instant.")

# ============================================================== 3. comparaison
with onglet3:
    st.header("Quel LLM construit le modèle le plus fidèle au journal ?")
    n_rep = st.number_input("Répétitions par LLM", 1, 5, 3, help="Les LLM ne répondent pas toujours pareil.")
    if st.button(f"Lancer la campagne : {n_rep} interrogation(s) × {len(modeles)} LLM",
                 disabled=client is None or not modeles):
        barre = st.progress(0.0)
        total, k = n_rep * len(modeles), 0
        for m in modeles:
            for rep in range(1, n_rep + 1):
                barre.progress(k / total, text=f"{m} — répétition {rep}/{n_rep}")
                res = H.interroger(client, m, famille(m), journal, PROMPT, repetition=rep,
                                   max_essais=max_essais, temperature=temperature)
                H.sauvegarder(res, PROMPT)
                k += 1
        barre.progress(1.0, text="Campagne terminée")

    resultats = H.charger_resultats()
    if not resultats:
        st.info("Aucun résultat : interrogez un LLM (onglet 2) ou lancez la campagne.")
    else:
        derniers = st.toggle("Ne garder que la dernière campagne de chaque LLM", value=True,
                             help="Garde, pour chaque LLM, les dernières interrogations (une par numéro de répétition).")
        if derniers:
            garde = {}
            for r in resultats:
                garde[(r["modele"], r["repetition"])] = r
            resultats = list(garde.values())
        comp = H.tableau_comparatif(resultats, REF)
        st.subheader("Tableau comparatif (moyenne ± écart-type sur les modèles valides)")
        st.dataframe(comp, width="stretch", hide_index=True)
        H.RES.joinpath("llm").mkdir(parents=True, exist_ok=True)
        comp.to_csv(H.RES / "llm" / "comparaison_llm.csv", sep=";", index=False)
        st.download_button("Télécharger le tableau (CSV)", comp.to_csv(sep=";", index=False).encode("utf-8-sig"),
                           "comparaison_llm.csv", "text/csv")

        detail = H.tableau_detail(resultats)
        ok = detail[detail["valide"]]
        if not ok.empty:
            long = ok.melt(id_vars=["modèle"], value_vars=["fitness", "précision", "F-mesure"],
                           var_name="mesure", value_name="valeur")
            barres = alt.Chart(long).mark_bar().encode(
                x=alt.X("mesure:N", title=None), y=alt.Y("mean(valeur):Q", title="moyenne", scale=alt.Scale(domain=[0, 1])),
                color="mesure:N", column=alt.Column("modèle:N", title=None), tooltip=["modèle", "mesure", "mean(valeur):Q"])
            st.subheader("Fitness, précision et F-mesure moyennes")
            st.altair_chart(barres)
            st.caption(f"Référence : fitness {REF['fitness']:.3f} · précision {REF['précision']:.3f} · "
                       f"F-mesure {REF['F-mesure']:.3f}")
        st.subheader("Détail de chaque interrogation")
        st.dataframe(detail, width="stretch", hide_index=True)
