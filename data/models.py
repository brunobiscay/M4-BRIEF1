from sqlalchemy import Boolean, Column, Float, ForeignKey, Integer, String
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Zone(Base):
    __tablename__ = "zone"

    id_zone = Column(Integer, primary_key=True)
    nom_zone = Column(String, nullable=True)
    ville = Column(String, nullable=False)
    annee_observation = Column(Integer, nullable=False)

    caracteristiques_habitat = relationship(
        "CaracteristiquesHabitat",
        uselist=False,
        back_populates="zone",
        cascade="all, delete-orphan",
    )

    environnement_urbain = relationship(
        "EnvironnementUrbain",
        uselist=False,
        back_populates="zone",
        cascade="all, delete-orphan",
    )

    structure_territoriale = relationship(
        "StructureTerritoriale",
        uselist=False,
        back_populates="zone",
        cascade="all, delete-orphan",
    )

    contexte_socio_economique = relationship(
        "ContexteSocioEconomique",
        uselist=False,
        back_populates="zone",
        cascade="all, delete-orphan",
    )


class CaracteristiquesHabitat(Base):
    __tablename__ = "caracteristiques_habitat"

    id_caracteristiques = Column(Integer, primary_key=True)
    rm = Column(Float, nullable=False)  # nombre moyen de pièces
    age = Column(Float)  # % logements construits avant 1940
    medv = Column(Float, nullable=False)  # valeur médiane (cible ML)

    id_zone = Column(Integer, ForeignKey("zone.id_zone"), unique=True)
    zone = relationship("Zone", back_populates="caracteristiques_habitat")


class EnvironnementUrbain(Base):
    __tablename__ = "environnement_urbain"

    id_environnement = Column(Integer, primary_key=True)
    crim = Column(Float)  # taux de criminalité
    nox = Column(Float)  # pollution NOx
    chas = Column(Boolean)  # proximité Charles River
    dis = Column(Float)  # distance aux centres d’emploi
    rad = Column(Integer)  # accessibilité routière

    id_zone = Column(Integer, ForeignKey("zone.id_zone"), unique=True)
    zone = relationship("Zone", back_populates="environnement_urbain")


class StructureTerritoriale(Base):
    __tablename__ = "structure_territoriale"

    id_structure = Column(Integer, primary_key=True)
    zn = Column(Float)  # % grands lots résidentiels
    indus = Column(Float)  # % zones industrielles

    id_zone = Column(Integer, ForeignKey("zone.id_zone"), unique=True)
    zone = relationship("Zone", back_populates="structure_territoriale")


class ContexteSocioEconomique(Base):
    __tablename__ = "contexte_socio_economique"

    id_socio = Column(Integer, primary_key=True)
    ptratio = Column(Float)  # élèves / enseignant
    lstat = Column(Float)  # % population socio-éco faible
    tax = Column(Float)  # taux d’imposition foncière

    id_zone = Column(Integer, ForeignKey("zone.id_zone"), unique=True)
    zone = relationship("Zone", back_populates="contexte_socio_economique")
