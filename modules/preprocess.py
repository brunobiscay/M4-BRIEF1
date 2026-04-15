"""
PREPROCESSING
- Création des colonnes absentes (Option C)
- Déduplication intelligente (nom, prenom, age)
- Conservation de la ligne la plus complète
- Checks
- Pipeline sklearn (numérique + catégoriel)
- Sélection de features (all / business / kbest / rf)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ======================================================
# CONFIG COLONNES
# ======================================================

# Les ID_COLS servent pour supprimer les duplicats (prevision de rajout de data), à ajuster plus tard
ID_COLS = [
    "caracteristiques_habitat.rm",
    "caracteristiques_habitat.age",
    "environnement_urbain.crim",
    "environnement_urbain.nox",
    "environnement_urbain.chas",
    "environnement_urbain.dis",
    "environnement_urbain.rad",
    "structure_territoriale.zn",
    "structure_territoriale.indus",
    "contexte_socio_economique.ptratio",
    "contexte_socio_economique.lstat",
    "contexte_socio_economique.tax",
    "nom_zone",
    "ville",
    "annee_observation",
]

NUM_COLS = [
    "caracteristiques_habitat.rm",
    "caracteristiques_habitat.age",
    "environnement_urbain.crim",
    "environnement_urbain.nox",
    "environnement_urbain.chas",
    "environnement_urbain.dis",
    "environnement_urbain.rad",
    "structure_territoriale.zn",
    "structure_territoriale.indus",
    "contexte_socio_economique.ptratio",
    "contexte_socio_economique.lstat",
    "contexte_socio_economique.tax",
]

CAT_COLS = [
    "nom_zone",
    "ville",
    "annee_observation",
]

# ======================================================
# UTILS
# ======================================================


def split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def _deduplicate_keep_most_complete(df: pd.DataFrame) -> pd.DataFrame:
    """
    Déduplication sur l'ensemble des données pour l'isntantn
    → conservation de la ligne la plus complète
    """
    df = df.copy()
    df["_completeness_score"] = df.notna().sum(axis=1)

    df = (
        df.sort_values("_completeness_score", ascending=False)
        .drop_duplicates(subset=ID_COLS, keep="first")
        .drop(columns="_completeness_score")
    )
    return df


def _build_preprocessor(num_cols, cat_cols):
    num_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [("num", num_pipeline, num_cols), ("cat", cat_pipeline, cat_cols)]
    )


# ======================================================
# PREPROCESSING PRINCIPAL
# ======================================================


def preprocessing(
    df: pd.DataFrame,
    target_col: str,
    training: bool = True,
    feature_strategy: str = "all",
    k_features: int = 7,
):
    """
    Prépare les données pour le pipeline ML.
    - Nettoyage léger
    - Séparation X / y
    - Construction du ColumnTransformer
    """

    df = df.copy()

    # ==========================
    # Séparation cible
    # ==========================
    if target_col not in df.columns:
        raise ValueError(f"Target '{target_col}' absente du DataFrame")

    y = df[target_col]
    X_df = df.drop(columns=[target_col])

    # ==========================
    # Pipelines
    # ==========================
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUM_COLS),
            ("cat", cat_pipeline, CAT_COLS),
        ]
    )

    return X_df, y, preprocessor, None


def preprocessing_previous(
    df: pd.DataFrame,
    target_col: str,
    training: bool = True,
    feature_strategy: str = "all",
    k_features: int = 7,
):
    """
    feature_strategy:
        - all
        - kbest
        - rf
    """

    # --------------------------------------------------
    # COPIE DÉFENSIVE
    # --------------------------------------------------
    df = df.copy()

    # --------------------------------------------------
    # CRÉATION DES COLONNES ABSENTES (NaN)
    # --------------------------------------------------
    expected_cols = set(ID_COLS + NUM_COLS + CAT_COLS + [target_col])

    missing_cols = []
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan
            missing_cols.append(col)

    if missing_cols:
        print(f"⚠️ Colonnes absentes créées avec NaN : {missing_cols}")

    # --------------------------------------------------
    # DÉDUPLICATION
    # --------------------------------------------------
    df = _deduplicate_keep_most_complete(df)

    # --------------------------------------------------
    # SÉPARATION X / y
    # --------------------------------------------------
    y = None
    if training:
        y = df.pop(target_col)
        # Suppression des lignes sans target
        mask = y.notna()
        df = df.loc[mask]
        y = y.loc[mask].values

    # --------------------------------------------------
    # PREPROCESSING COMPLET
    # --------------------------------------------------
    full_preprocessor = _build_preprocessor(NUM_COLS, CAT_COLS)

    # debug 11h 12 avr
    print("Colonnes DF juste avant ColumnTransformer :")
    print(df.columns.tolist())

    missing = [c for c in NUM_COLS + CAT_COLS if c not in df.columns]
    print("Colonnes manquantes attendues :", missing)

    X_full = (
        full_preprocessor.fit_transform(df)
        if training
        else full_preprocessor.transform(df)
    )

    feature_names_full = full_preprocessor.get_feature_names_out()

    # --------------------------------------------------
    # STRATÉGIES DE FEATURES
    # --------------------------------------------------
    if feature_strategy == "all":
        return X_full, y, full_preprocessor, feature_names_full

    if feature_strategy == "kbest":
        selector = SelectKBest(score_func=f_regression, k=k_features)
        X_selected = selector.fit_transform(X_full, y)
        feature_names = feature_names_full[selector.get_support()]

        return X_selected, y, full_preprocessor, feature_names

    if feature_strategy == "randomforest":
        rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf.fit(X_full, y)

        importances = rf.feature_importances_
        top_k_idx = np.argsort(importances)[-k_features:]

        X_selected = X_full[:, top_k_idx]
        feature_names = feature_names_full[top_k_idx]

        return X_selected, y, full_preprocessor, feature_names

    raise ValueError(f"feature_strategy inconnue : {feature_strategy}")
