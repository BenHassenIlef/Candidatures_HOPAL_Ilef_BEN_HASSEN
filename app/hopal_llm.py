"""Cœur de la tâche 3 : prompt, appel des LLM (API Gemini), validation des arbres de processus,
boucle de correction et évaluation (mêmes mesures que le modèle de référence de la tâche 2).

Utilisé par l'application Streamlit (app/app.py) et par le script de campagne (scripts/campagne_llm.py).
"""
from __future__ import annotations

import json
import os
import re
import time
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

# Graphviz (affichage des modèles) : ajouté au PATH s'il est installé à l'emplacement par défaut (Windows)
_GRAPHVIZ = r"C:\Program Files\Graphviz\bin"
if os.path.isdir(_GRAPHVIZ) and _GRAPHVIZ not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + _GRAPHVIZ
os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")

import pandas as pd
import pm4py
from pm4py.objects.process_tree.obj import ProcessTree, Operator

RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
RES = RACINE / "resultats"
RUNS = RES / "llm" / "runs"

MAX_ESSAIS = 3          # décision : renvoyer l'erreur au LLM, 3 tentatives au maximum
TEMPERATURE = 0.5       # identique pour tous les modèles (comparaison équitable)


# ============================================================== données et référence
def charger_journal():
    return pm4py.read_xes(str(DATA / "urgences_journal_propre.xes"))


def charger_reference():
    net, im, fm = pm4py.read_pnml(str(RES / "modele_reference.pnml"))
    metriques = json.loads((RES / "metriques_reference.json").read_text(encoding="utf-8"))
    arbre = (RES / "arbre_reference.txt").read_text(encoding="utf-8")
    return net, im, fm, metriques, arbre


def evaluer(net, im, fm, journal):
    """Exactement les mêmes mesures que la tâche 2 (alignements)."""
    fit = pm4py.fitness_alignments(journal, net, im, fm)
    prec = pm4py.precision_alignments(journal, net, im, fm)
    f, p = fit["log_fitness"], prec
    return {
        "fitness": round(f, 4),
        "traces conformes (%)": round(fit["percentage_of_fitting_traces"], 1),
        "précision": round(p, 4),
        "F-mesure": round(2 * f * p / (f + p), 4) if f + p else 0.0,
        "généralisation": round(pm4py.generalization_tbr(journal, net, im, fm), 4),
        "simplicité": round(pm4py.simplicity_petri_net(net, im, fm), 4),
        "transitions": len(net.transitions),
        "transitions invisibles": sum(t.label is None for t in net.transitions),
        "places": len(net.places),
    }


# ============================================================== abstraction du journal et prompt
def abstraction_variantes(journal) -> str:
    """Décision : on donne au LLM les variantes du journal avec leur fréquence."""
    variantes = pm4py.get_variants(journal)
    lignes = sorted(variantes.items(), key=lambda kv: -kv[1])
    total = sum(variantes.values())
    out = [f"{len(lignes)} variantes, {total} séjours au total."]
    for v, n in lignes:
        out.append(f"{n} séjours : " + " -> ".join(v))
    return "\n".join(out)


EXEMPLE = """Exemple (autre domaine, à ne pas recopier) :
Activités : 'Commande', 'Paiement', 'Emballage', 'Expédition', 'Annulation'
Variantes :
50 cas : Commande -> Paiement -> Emballage -> Expédition
30 cas : Commande -> Emballage -> Paiement -> Expédition
10 cas : Commande -> Annulation
Modèle :
```
->( 'Commande', X( 'Annulation', ->( +( 'Paiement', 'Emballage' ), 'Expédition' ) ) )
```"""


def construire_prompt(journal) -> str:
    """Décision : rôle d'expert + règles de notation + contraintes + un exemple (few-shot)."""
    activites = sorted(journal["concept:name"].unique())
    return f"""Tu es un expert en process mining. À partir du journal d'événements d'un service d'urgences hospitalières
résumé ci-dessous, construis le modèle de processus le plus fidèle au journal sous forme d'arbre de processus.

NOTATION (obligatoire) :
- une activité s'écrit entre apostrophes : 'Tri IAO'
- ->( A, B, ... ) : séquence, les enfants s'exécutent dans l'ordre
- X( A, B, ... ) : choix exclusif, exactement un enfant s'exécute
- +( A, B, ... ) : parallélisme, tous les enfants s'exécutent dans n'importe quel ordre
- *( A, B ) : boucle, A s'exécute, puis on peut faire B et recommencer A (exactement 2 enfants)
- tau : étape invisible ; X( 'A', tau ) rend 'A' optionnelle

RÈGLES :
1. Utilise exactement ces {len(activites)} activités, chacune une seule fois, avec l'orthographe exacte :
   {", ".join(repr(a) for a in activites)}
2. Chaque opérateur a au moins 2 enfants.
3. Le modèle doit accepter les parcours fréquents du journal sans autoriser de parcours qui n'y apparaissent pas.
4. Réponds uniquement par l'arbre, dans un bloc de code ``` ```, sans explication.

{EXEMPLE}

JOURNAL (variantes et nombre de séjours) :
{abstraction_variantes(journal)}

Modèle :"""


# ============================================================== analyse et validation d'un arbre
class ErreurModele(Exception):
    def __init__(self, type_erreur: str, message: str):
        super().__init__(message)
        self.type = type_erreur
        self.message = message


_OPS = {"->": Operator.SEQUENCE, "X": Operator.XOR, "+": Operator.PARALLEL, "*": Operator.LOOP}
_TOKEN = re.compile(r"\s*(->|X|\+|\*|\(|\)|,|tau\b|'[^']*'|\"[^\"]*\")")


def extraire_arbre(reponse: str) -> str:
    """Récupère l'arbre dans la réponse du LLM (bloc de code si présent)."""
    if not reponse or not reponse.strip():
        raise ErreurModele("réponse vide", "La réponse est vide.")
    blocs = re.findall(r"```[a-zA-Z]*\s*(.*?)```", reponse, flags=re.S)
    texte = (blocs[-1] if blocs else reponse).strip()
    return " ".join(texte.split())


def analyser(texte: str) -> ProcessTree:
    """Analyseur strict (celui de pm4py complète silencieusement les parenthèses manquantes)."""
    texte = texte.strip()
    jetons, pos = [], 0
    while pos < len(texte):
        m = _TOKEN.match(texte, pos)
        if not m:
            extrait = texte[pos:pos + 25]
            raise ErreurModele("syntaxe", f"Caractères non reconnus à la position {pos} : « {extrait} ». "
                                          "Les activités doivent être entre apostrophes.")
        jetons.append((m.group(1), m.start(1)))
        pos = m.end()
    if not jetons:
        raise ErreurModele("syntaxe", "Aucun arbre trouvé dans la réponse.")
    i = 0

    def attendu(quoi):
        tok, p = jetons[i] if i < len(jetons) else ("fin du texte", len(texte))
        return ErreurModele("syntaxe", f"{quoi} attendu à la position {p}, trouvé « {tok} ».")

    def noeud(parent=None):
        nonlocal i
        if i >= len(jetons):
            raise ErreurModele("syntaxe", "Arbre incomplet : il manque une fin d'expression ou une parenthèse fermante.")
        tok, _ = jetons[i]
        if tok[0] in "'\"":
            i += 1
            return ProcessTree(label=tok[1:-1].strip(), parent=parent)
        if tok == "tau":
            i += 1
            return ProcessTree(label=None, parent=parent)
        if tok in _OPS:
            op = _OPS[tok]; i += 1
            if i >= len(jetons) or jetons[i][0] != "(":
                raise attendu("« ( »")
            i += 1
            arbre = ProcessTree(operator=op, parent=parent)
            while True:
                enfant = noeud(arbre)
                arbre.children.append(enfant)
                if i >= len(jetons):
                    raise ErreurModele("syntaxe", f"Parenthèse fermante manquante pour l'opérateur « {tok} ».")
                if jetons[i][0] == ",":
                    i += 1; continue
                if jetons[i][0] == ")":
                    i += 1; break
                raise attendu("« , » ou « ) »")
            if len(arbre.children) < 2:
                raise ErreurModele("structure", f"L'opérateur « {tok} » n'a qu'un seul enfant (au moins 2 requis).")
            if op == Operator.LOOP and len(arbre.children) != 2:
                raise ErreurModele("structure", f"La boucle « * » a {len(arbre.children)} enfants (exactement 2 requis).")
            return arbre
        raise attendu("Une activité, « tau » ou un opérateur (->, X, +, *)")

    arbre = noeud()
    if i != len(jetons):
        raise ErreurModele("syntaxe", f"Texte en trop après la fin de l'arbre, à partir de « {jetons[i][0]} » "
                                      f"(position {jetons[i][1]}) : parenthèse fermante en trop ?")
    return arbre


def _feuilles(arbre: ProcessTree):
    if not arbre.children:
        return [] if arbre.label is None else [arbre.label]
    return [f for c in arbre.children for f in _feuilles(c)]


def valider(texte: str, activites: set[str]) -> ProcessTree:
    """Vérifie syntaxe, structure et activités. Lève ErreurModele avec un message destiné au LLM."""
    arbre = analyser(texte)
    feuilles = _feuilles(arbre)
    inconnues = sorted(set(feuilles) - activites)
    if inconnues:
        raise ErreurModele("activité inconnue", "Activités qui n'existent pas dans le journal : "
                           + ", ".join(repr(a) for a in inconnues) + ". Utilise l'orthographe exacte de la liste.")
    manquantes = sorted(activites - set(feuilles))
    if manquantes:
        raise ErreurModele("activité manquante", "Activités du journal absentes du modèle : "
                           + ", ".join(repr(a) for a in manquantes) + ".")
    doublons = sorted({a for a in feuilles if feuilles.count(a) > 1})
    if doublons:
        raise ErreurModele("activité dupliquée", "Activités présentes plusieurs fois : "
                           + ", ".join(repr(a) for a in doublons) + ". Chaque activité doit apparaître une seule fois.")
    return arbre


# ============================================================== appel du LLM (API Gemini / Gemma)
def client_gemini(cle: str | None = None):
    from google import genai
    cle = cle or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not cle:
        raise RuntimeError("Clé d'API absente : définir la variable d'environnement GEMINI_API_KEY.")
    return genai.Client(api_key=cle)


def modeles_disponibles(client) -> list[str]:
    noms = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            noms.append(m.name.removeprefix("models/"))
    return sorted(noms)


def modeles_par_defaut(disponibles: list[str]) -> dict[str, str]:
    """Décision : deux modèles propriétaires de tailles différentes (Flash, Flash-Lite) et un ouvert (Gemma, plus
    grande taille). Modèle Pro refusé avec la clé gratuite utilisée (erreur 429) : écarté."""
    # La version la plus récente l'emporte ; à version égale, la stable passe avant la « preview ».
    def choisir(motif, exclure=("exp", "tts", "image", "live", "audio", "embedding", "thinking", "customtools")):
        cands = [n for n in disponibles if re.search(motif, n) and not any(x in n for x in exclure)]
        def cle(n):
            version = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", n.split("-preview")[0])]
            return (version, "preview" not in n)
        return max(cands, key=cle) if cands else None
    choix = {"Gemini Flash": choisir(r"^gemini-[\d.]+-flash(?!-lite)"),
             "Gemini Flash-Lite": choisir(r"^gemini-[\d.]+-flash-lite"),
             "Gemma": choisir(r"^gemma-\d+-\d+b-it$")}
    return {k: v for k, v in choix.items() if v}


def appeler(client, modele: str, messages: list[dict], temperature: float = TEMPERATURE, tentatives_api: int = 4):
    """messages = [{"role": "user"|"model", "text": ...}]. Pas d'instruction système : Gemma ne la supporte pas,
    on met donc tout dans le premier message pour traiter tous les modèles de la même façon."""
    from google.genai import types
    contenu = [types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in messages]
    attente = 5
    for k in range(tentatives_api):
        try:
            t0 = time.time()
            r = client.models.generate_content(model=modele, contents=contenu,
                                               config=types.GenerateContentConfig(temperature=temperature))
            u = r.usage_metadata
            return {"texte": r.text or "", "duree_s": round(time.time() - t0, 1),
                    "tokens_entree": getattr(u, "prompt_token_count", None) or 0,
                    "tokens_sortie": (getattr(u, "candidates_token_count", None) or 0)
                                     + (getattr(u, "thoughts_token_count", None) or 0)}
        except Exception as e:  # quotas (429), surcharge (503) ou coupure réseau : on attend puis on réessaie
            msg = f"{type(e).__name__} {e}"
            transitoire = ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "ReadError", "ConnectError",
                           "RemoteProtocolError", "Timeout", "10053", "10054")
            if k < tentatives_api - 1 and any(c in msg for c in transitoire):
                time.sleep(attente); attente *= 2; continue
            raise


# ============================================================== une interrogation complète
@dataclass
class Essai:
    numero: int
    reponse: str
    arbre_extrait: str | None
    erreur_type: str | None
    erreur_message: str | None
    duree_s: float
    tokens_entree: int
    tokens_sortie: int


@dataclass
class Resultat:
    modele: str
    famille: str
    repetition: int
    date: str
    temperature: float
    valide: bool = False
    arbre: str | None = None
    nb_essais: int = 0
    nb_erreurs: int = 0
    erreurs_par_type: dict = field(default_factory=dict)
    duree_totale_s: float = 0.0
    tokens_entree: int = 0
    tokens_sortie: int = 0
    metriques: dict = field(default_factory=dict)
    essais: list = field(default_factory=list)
    erreur_api: str | None = None

    def ligne(self) -> dict:
        return {"modèle": self.modele, "famille": self.famille, "répétition": self.repetition, "valide": self.valide,
                "essais": self.nb_essais, "erreurs": self.nb_erreurs, "durée (s)": self.duree_totale_s,
                "tokens": self.tokens_entree + self.tokens_sortie, **self.metriques}


def interroger(client, modele: str, famille: str, journal, prompt: str, repetition: int = 1,
               max_essais: int = MAX_ESSAIS, temperature: float = TEMPERATURE, journal_suivi=None) -> Resultat:
    """Envoie le prompt, valide la réponse, renvoie l'erreur au LLM si besoin (max_essais), puis évalue."""
    activites = set(journal["concept:name"].unique())
    res = Resultat(modele=modele, famille=famille, repetition=repetition,
                   date=datetime.now().isoformat(timespec="seconds"), temperature=temperature)
    messages = [{"role": "user", "text": prompt}]
    for n in range(1, max_essais + 1):
        try:
            r = appeler(client, modele, messages, temperature)
        except Exception as e:
            res.erreur_api = f"{type(e).__name__}: {str(e)[:1000]}"
            res.erreurs_par_type["erreur API"] = res.erreurs_par_type.get("erreur API", 0) + 1
            res.nb_erreurs += 1
            break
        res.nb_essais = n
        res.duree_totale_s = round(res.duree_totale_s + r["duree_s"], 1)
        res.tokens_entree += r["tokens_entree"]; res.tokens_sortie += r["tokens_sortie"]
        texte_arbre, err = None, None
        try:
            texte_arbre = extraire_arbre(r["texte"])
            arbre = valider(texte_arbre, activites)
        except ErreurModele as e:
            err = e
        res.essais.append(asdict(Essai(n, r["texte"], texte_arbre, err.type if err else None,
                                       err.message if err else None, r["duree_s"], r["tokens_entree"], r["tokens_sortie"])))
        if journal_suivi:
            journal_suivi(n, err)
        if err is None:
            res.valide, res.arbre = True, str(arbre)
            net, im, fm = pm4py.convert_to_petri_net(arbre)
            res.metriques = evaluer(net, im, fm, journal)
            break
        res.nb_erreurs += 1
        res.erreurs_par_type[err.type] = res.erreurs_par_type.get(err.type, 0) + 1
        messages += [{"role": "model", "text": r["texte"]},
                     {"role": "user", "text": f"Le modèle est invalide ({err.type}) : {err.message}\n"
                                              "Corrige-le et réponds uniquement par l'arbre corrigé dans un bloc ``` ```."}]
    return res


def sauvegarder(res: Resultat, prompt: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    nom = f"{res.date.replace(':', '-')}_{res.modele}_r{res.repetition}.json"
    chemin = RUNS / nom
    chemin.write_text(json.dumps({**asdict(res), "prompt": prompt}, ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin


def charger_resultats() -> list[dict]:
    if not RUNS.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))]


# ============================================================== tableaux de comparaison
COLS_MOY = ["fitness", "précision", "F-mesure", "généralisation", "simplicité", "transitions"]


def tableau_detail(resultats: list[dict]) -> pd.DataFrame:
    lignes = []
    for r in resultats:
        lignes.append({"modèle": r["modele"], "famille": r["famille"], "répétition": r["repetition"],
                       "valide": r["valide"], "panne API": bool(r.get("erreur_api")),
                       "essais": r["nb_essais"], "erreurs": r["nb_erreurs"],
                       "types d'erreurs": ", ".join(f"{k} ×{v}" for k, v in r["erreurs_par_type"].items()) or "—",
                       "durée (s)": r["duree_totale_s"], "tokens": r["tokens_entree"] + r["tokens_sortie"],
                       **r["metriques"]})
    return pd.DataFrame(lignes)


def tableau_comparatif(resultats: list[dict], ref: dict) -> pd.DataFrame:
    """Une ligne par LLM (moyenne ± écart-type sur les répétitions) + la référence."""
    df = tableau_detail(resultats)
    lignes = [{"modèle": "Référence (Inductive Miner 0,2)", "famille": "algorithme", "interrogations": "—",
               "pannes API": "—", "modèles valides": "—", "erreurs (total)": "—", "essais moyens": "—",
               **{c: f"{ref[c]:.3f}" if isinstance(ref[c], float) else str(ref[c]) for c in COLS_MOY},
               "durée moy. (s)": "—", "tokens moy.": "—"}]
    if df.empty:
        return pd.DataFrame(lignes)
    for (modele, famille), g_tout in df.groupby(["modèle", "famille"], sort=False):
        # Une panne de l'API (quota, serveur surchargé…) n'est pas une erreur du modèle : comptée à part,
        # et exclue du calcul des modèles valides, des erreurs et des essais.
        pannes = int(g_tout["panne API"].sum())
        g = g_tout[~g_tout["panne API"]]
        ok = g[g["valide"]]
        def ms(c):
            if ok.empty or c not in ok:
                return "—"
            m, s = ok[c].mean(), ok[c].std()
            fmt = "{:.0f}" if c == "transitions" else "{:.3f}"
            return fmt.format(m) + ("" if pd.isna(s) or len(ok) < 2 else " ± " + fmt.format(s))
        lignes.append({"modèle": modele, "famille": famille, "interrogations": len(g_tout), "pannes API": pannes,
                       "modèles valides": f"{len(ok)}/{len(g)}", "erreurs (total)": int(g["erreurs"].sum()),
                       "essais moyens": round(g["essais"].mean(), 1) if len(g) else "—",
                       **{c: ms(c) for c in COLS_MOY},
                       "durée moy. (s)": round(g["durée (s)"].mean(), 1) if len(g) else "—",
                       "tokens moy.": int(g["tokens"].mean()) if len(g) else "—"})
    return pd.DataFrame(lignes).astype(str)   # colonnes mixtes (« — » et nombres) : tout en texte pour l'affichage


def image_arbre(arbre_txt: str, chemin: Path, format_bpmn: bool = True) -> Path:
    arbre = analyser(arbre_txt)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if format_bpmn:
        pm4py.save_vis_bpmn(pm4py.convert_to_bpmn(arbre), str(chemin))
    else:
        net, im, fm = pm4py.convert_to_petri_net(arbre)
        pm4py.save_vis_petri_net(net, im, fm, str(chemin))
    return chemin
