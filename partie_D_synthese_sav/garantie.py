"""Outil local `consulter_garantie` : interroge le registre des garanties en LECTURE SEULE.

Le registre CSV est chargé dans une base SQLite (data/registre_garantie.db) ; l'outil ouvre ensuite
cette base avec l'URI `mode=ro`, donc toute tentative d'écriture serait refusée par SQLite.
"""
import csv, sqlite3
from datetime import date
from pathlib import Path
from langchain.tools import tool

DATA = Path(__file__).parent / "data"
DB = DATA / "registre_garantie.db"

def init_registre():
    """Crée la base SQLite à partir du CSV (étape d'administration, faite une seule fois)."""
    if DB.exists():
        return
    with sqlite3.connect(DB) as con, open(DATA / "registre_garantie.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        con.execute("CREATE TABLE garanties (numero_serie TEXT PRIMARY KEY, modele TEXT, client TEXT, "
                    "date_achat TEXT, duree_garantie_mois INTEGER, extension TEXT)")
        con.executemany("INSERT INTO garanties VALUES (:numero_serie,:modele,:client,:date_achat,:duree_garantie_mois,:extension)", rows)

def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return d.replace(year=d.year + y, month=m + 1)

@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte le registre des garanties (lecture seule) pour un numéro de série (ex. PX200-0042)
    et indique si l'appareil est encore sous garantie et jusqu'à quelle date."""
    init_registre()
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)   # connexion en lecture seule
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM garanties WHERE numero_serie = ?", (numero_serie.strip().upper(),)).fetchone()
    con.close()
    if row is None:
        return {"numero_serie": numero_serie, "trouve": False, "message": "Numéro de série inconnu dans le registre."}
    achat = date.fromisoformat(row["date_achat"])
    mois = row["duree_garantie_mois"] + (12 if row["extension"] == "oui" else 0)
    fin = _add_months(achat, mois)
    return {"numero_serie": row["numero_serie"], "trouve": True, "modele": row["modele"],
            "date_achat": row["date_achat"], "duree_mois": mois, "fin_garantie": fin.isoformat(),
            "sous_garantie": date.today() <= fin, "date_du_jour": date.today().isoformat()}
