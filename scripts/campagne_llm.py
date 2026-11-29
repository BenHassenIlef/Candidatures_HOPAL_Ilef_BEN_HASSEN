"""Campagne reproductible : interroge chaque LLM N fois et enregistre toutes les réponses.

Usage (depuis la racine du dépôt, avec la variable d'environnement GEMINI_API_KEY définie) :
    python scripts/campagne_llm.py                      # modèles par défaut (Flash, Flash-Lite, Gemma), 3 répétitions
    python scripts/campagne_llm.py --repetitions 3 --modeles gemini-2.5-flash gemma-3-27b-it
    python scripts/campagne_llm.py --lister             # affiche les modèles disponibles sur la clé
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import hopal_llm as H  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modeles", nargs="*", help="noms des modèles (par défaut : Flash, Flash-Lite et Gemma les plus récents)")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--essais", type=int, default=H.MAX_ESSAIS)
    p.add_argument("--temperature", type=float, default=H.TEMPERATURE)
    p.add_argument("--pause", type=float, default=5.0, help="secondes entre deux interrogations (quotas gratuits)")
    p.add_argument("--lister", action="store_true")
    a = p.parse_args()

    client = H.client_gemini()
    dispo = H.modeles_disponibles(client)
    if a.lister:
        print("\n".join(dispo)); return
    defaut = H.modeles_par_defaut(dispo)
    modeles = a.modeles or list(defaut.values())
    print("Modèles :", ", ".join(modeles), f"| {a.repetitions} répétitions | {a.essais} essais max | T={a.temperature}")

    journal = H.charger_journal()
    prompt = H.construire_prompt(journal)
    resultats = []
    for m in modeles:
        fam = "Gemma (ouvert, Google)" if m.startswith("gemma") else "Gemini (propriétaire, Google)"
        for rep in range(1, a.repetitions + 1):
            print(f"\n{m} — répétition {rep}/{a.repetitions}")
            res = H.interroger(client, m, fam, journal, prompt, repetition=rep, max_essais=a.essais,
                               temperature=a.temperature,
                               journal_suivi=lambda n, e: print(f"  essai {n} : " + (f"{e.type} — {e.message[:120]}" if e else "valide")))
            chemin = H.sauvegarder(res, prompt)
            if res.erreur_api:
                print("  erreur API :", res.erreur_api)
            if res.valide:
                print(f"  fitness {res.metriques['fitness']:.3f} | précision {res.metriques['précision']:.3f} "
                      f"| F {res.metriques['F-mesure']:.3f}")
            print("  ->", chemin.relative_to(H.RACINE))
            resultats.append(H.asdict(res))
            time.sleep(a.pause)

    _, _, _, ref, _ = H.charger_reference()
    comp = H.tableau_comparatif(resultats, ref)
    sortie = H.RES / "llm" / "comparaison_llm.csv"
    comp.to_csv(sortie, sep=";", index=False)
    H.tableau_detail(resultats).to_csv(H.RES / "llm" / "detail_llm.csv", sep=";", index=False)
    print("\n" + comp.to_string(index=False))
    print("\nTableau enregistré :", sortie.relative_to(H.RACINE))


if __name__ == "__main__":
    main()
