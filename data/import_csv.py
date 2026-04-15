import csv

from models import (
    Base,
    CaracteristiquesHabitat,
    ContexteSocioEconomique,
    EnvironnementUrbain,
    StructureTerritoriale,
    Zone,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# ==========
# Connexion DB
# ==========

engine = create_engine("sqlite:///database.db")
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
session = Session()

# ==========
# Lecture CSV
# ==========

CSV_PATH = "sources/bostonhousing-693729dedb019653836667.csv"

with open(CSV_PATH, newline="", encoding="utf-8") as csvfile:
    reader = csv.DictReader(csvfile)

    for idx, row in enumerate(reader, start=1):
        # --------------------------
        # Création de la zone
        # --------------------------
        zone = Zone(nom_zone=f"Zone_{idx}", ville="Boston", annee_observation=1970)
        session.add(zone)
        session.flush()  # pour récupérer id_zone

        # --------------------------
        # Caractéristiques Habitat
        # --------------------------
        habitat = CaracteristiquesHabitat(
            rm=float(row["rm"]),
            age=float(row["age"]),
            medv=float(row["medv"]),
            zone=zone,
        )

        # --------------------------
        # Environnement Urbain
        # --------------------------
        environnement = EnvironnementUrbain(
            crim=float(row["crim"]),
            nox=float(row["nox"]),
            chas=bool(int(row["chas"])),
            dis=float(row["dis"]),
            rad=int(row["rad"]),
            zone=zone,
        )

        # --------------------------
        # Structure Territoriale
        # --------------------------
        structure = StructureTerritoriale(
            zn=float(row["zn"]), indus=float(row["indus"]), zone=zone
        )

        # --------------------------
        # Contexte Socio-Économique
        # ⚠️ variable "b" ignorée (RGPD / éthique)
        # --------------------------
        socio = ContexteSocioEconomique(
            ptratio=float(row["ptratio"]),
            lstat=float(row["lstat"]),
            tax=float(row["tax"]),
            zone=zone,
        )

        session.add_all([habitat, environnement, structure, socio])

# ==========================
# Commit final
# ==========================

session.commit()
session.close()

print("✅ Import CSV Boston Housing terminé avec succès.")
