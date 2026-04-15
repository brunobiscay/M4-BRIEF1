import traceback
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import joinedload, sessionmaker

from data.models import (
    Zone,
)

# ======================================================
# LOGGING
# ======================================================

logger.add(
    "api.log",
    rotation="5 MB",
    retention="5 days",
    level="DEBUG",
    backtrace=True,
    diagnose=True,
)


# ======================================================
# DATABASE
# ======================================================

DATABASE_URL = "sqlite:///data/database.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=engine)


# ======================================================
# LIFESPAN
# ======================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API FastAPI")
    yield
    logger.info("🛑 Arrêt de l'API FastAPI")


# ======================================================
# FASTAPI APP
# ======================================================

app = FastAPI(
    title="API IMMO BOSTON",
    version="1.0",
    lifespan=lifespan,
)

# plus besoin ?
# ======================================================
# ✅ FLATTEN UTILITY
# ======================================================


def flatten_dict(d, parent_key="", sep="."):
    """
    Transforme récursivement un dictionnaire imbriqué
    en dictionnaire à clés plates :
    {a: {b: 1}} → {"a.b": 1}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


# ======================================================
# MIDDLEWARE GESTION DES ERREURS
# ======================================================


@app.middleware("http")
async def log_exceptions_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        logger.error(
            "❌ Exception non gérée dans l'API\n"
            f"➡️ Méthode: {request.method}\n"
            f"➡️ URL: {request.url}\n"
            f"➡️ Détails: {repr(exc)}\n"
            f"{traceback.format_exc()}"
        )
        return JSONResponse(
            status_code=500, content={"detail": "Internal Server Error"}
        )


# ======================================================
# SCHEMAS PYDANTIC (INCHANGÉS)
# ======================================================


class CaracteristiquesHabitatOut(BaseModel):
    rm: Optional[float]
    age: Optional[float]
    medv: Optional[float]

    class Config:
        from_attributes = True


class EnvironnementUrbainOut(BaseModel):
    crim: Optional[float]
    nox: Optional[float]
    chas: Optional[bool]
    dis: Optional[float]
    rad: Optional[int]

    class Config:
        from_attributes = True


class StructureTerritorialeOut(BaseModel):
    zn: Optional[float]
    indus: Optional[float]

    class Config:
        from_attributes = True


class ContexteSocioEconomiqueOut(BaseModel):
    ptratio: Optional[float]
    lstat: Optional[float]
    tax: Optional[float]

    class Config:
        from_attributes = True


class ZoneOut(BaseModel):
    id_zone: int
    nom_zone: Optional[str]
    ville: str
    annee_observation: int

    caracteristiques_habitat: Optional[CaracteristiquesHabitatOut]
    environnement_urbain: Optional[EnvironnementUrbainOut]
    structure_territoriale: Optional[StructureTerritorialeOut]
    contexte_socio_economique: Optional[ContexteSocioEconomiqueOut]

    contexte_socio_economique: Optional[ContexteSocioEconomiqueOut]

    class Config:
        from_attributes = True


""" En suspens, à faire plus tard si besoin 
class zoneCreate(BaseModel):
    nom_zone: str
    ville: str
    annee_obervation: Optional[int]

    class Config:
        from_attributes = True
"""

# ======================================================
# ROUTES
# ======================================================


@app.get("/zones")
def get_zones():
    logger.info("GET /zones")
    db = SessionLocal()
    try:
        zones = (
            db.query(Zone)
            .options(
                joinedload(Zone.caracteristiques_habitat),
                joinedload(Zone.environnement_urbain),
                joinedload(Zone.structure_territoriale),
                joinedload(Zone.contexte_socio_economique),
            )
            .all()
        )

        #  FLATTEN DE LA RÉPONSE, à voir plus tard si besoin
        result = []

        for zone in zones:
            # ✅ Sérialisation Pydantic
            data = ZoneOut.model_validate(zone).model_dump()

            # ✅ Flatten
            flat_data = flatten_dict(data)

            result.append(flat_data)

        return result

    except HTTPException:
        raise  # on laisse FastAPI gérer

    except Exception:
        logger.exception("Erreur lors de la récupération de toutes les zones")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne",
        )
    finally:
        db.close()


@app.get("/zones/{zone_id}")
def get_zone(zone_id: int):
    logger.info(f"GET /zones/{zone_id}")
    db = SessionLocal()
    try:
        zone = (
            db.query(Zone)
            .options(
                joinedload(Zone.caracteristiques_habitat),
                joinedload(Zone.environnement_urbain),
                joinedload(Zone.structure_territoriale),
                joinedload(Zone.contexte_socio_economique),
            )
            .filter(Zone.id_zone == zone_id)
            .first()
        )

        if not zone:
            logger.warning(f"zone {zone_id} introuvable")
            raise HTTPException(status_code=404, detail="zone introuvable")

        # ✅ Sérialisation Pydantic
        data = ZoneOut.model_validate(zone).model_dump()

        # ✅ Flatten
        flat_data = flatten_dict(data)

        return flat_data

    except HTTPException:
        raise  # on laisse FastAPI gérer

    except Exception:
        logger.exception(f"Erreur lors de la récupération de la zone {zone_id}")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne",
        )

    finally:
        db.close()


""" En suspens, à faire plus tard si besoin 
@app.post("/zones", response_model=zoneFullOut, status_code=201)
def create_zone(data: zoneCreate):
    logger.info("POST /zones")
    db = SessionLocal()
    try:
        zone = zone(**data.dict())
        db.add(zone)
        db.commit()
        db.refresh(zone)
        return zone
    finally:
        db.close()
"""


@app.delete("/zones/{zone_id}", status_code=204)
def delete_zone(zone_id: int):
    logger.info(f"DELETE /zones/{zone_id}")
    db = SessionLocal()
    try:
        zone = db.query(Zone).filter(Zone.id_zone == zone_id).first()
        if not zone:
            raise HTTPException(status_code=404, detail="Zone not found")

        db.delete(zone)
        db.commit()
    finally:
        db.close()


@app.get("/health")
def health_check():
    try:
        inspector = inspect(engine)
        tables = inspector.get_table_names()

        db_info = {}

        with engine.connect() as conn:
            for table in tables:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()
                db_info[table] = count

        return {
            "status": "ok",
            "database": {
                "url": DATABASE_URL,
                "dialect": engine.dialect.name,
                "tables": db_info,
            },
        }

    except Exception as exc:
        logger.error(f"❌ Health check failed: {repr(exc)}")
        return {
            "status": "error",
            "error": str(exc),
        }
