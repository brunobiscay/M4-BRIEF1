import mlflow
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMRegressor
from scikeras.wrappers import KerasRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

from modules.preprocess import preprocessing, split

# ======================================================
# CONFIG
# ======================================================

URL_API = "http://127.0.0.1:8000/zones"
TARGET_COL = "caracteristiques_habitat.medv"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "nn-feature-selection"

# ======================================================
# MLflow setup
# ======================================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# ======================================================
# Modèle NN
# ======================================================


def create_nn_model(n_features: int):
    model = Sequential(
        [
            Input(shape=(n_features,)),
            Dense(64, activation="relu"),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )
    return model


early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
)


nn_model = KerasRegressor(
    model=create_nn_model,
    # ✅ scikeras injecte automatiquement n_features
    model__n_features=None,
    epochs=200,
    batch_size=32,
    verbose=0,
    fit__validation_split=0.2,
    fit__callbacks=[early_stopping],
)

# ======================================================
# Chargement des données via API
# ==========================================


def load_data_from_api() -> pd.DataFrame:
    response = requests.get(URL_API)
    response.raise_for_status()
    return pd.DataFrame(response.json())


# ======================================================
# Evaluation des Modèles
# ========================


def evaluate_model(model, X, y, cv=5):
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    }

    scores = cross_validate(
        model,
        X,
        y,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )

    metrics = {
        "rmse": -scores["test_rmse"].mean(),
        "mae": -scores["test_mae"].mean(),
        "mse": -scores["test_mse"].mean(),
        "r2": scores["test_r2"].mean(),
        "rmse_cv_std": scores["test_rmse"].std(),
        "fit_time_mean": scores["fit_time"].mean(),
    }

    return metrics


# ======================================================
# Scénarios de sélection de features
# ======================================================

FEATURE_STRATEGIES = {
    "ALL_FEATURES": None,
    "KBEST_7": SelectKBest(
        score_func=f_regression,
        k=7,
    ),
    "RF_IMPORTANCE_7": SelectFromModel(
        RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        max_features=7,
    ),
}


# ======================================================
# MAIN
# ======================================================
def main():

    # ==========================
    # Chargement des données
    # ==========================
    df = load_data_from_api()

    # ==========================
    # Préprocessing
    # ==========================
    df_model, y, preprocessor, _ = preprocessing(
        df=df,
        target_col=TARGET_COL,
        training=True,
        feature_strategy="all",
    )

    # ==========================
    # Modèles à comparer
    # ==========================
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
        ),
        "NeuralNetwork": nn_model,
    }

    # ==========================
    # Entraînement + MLflow
    # ==========================
    for fs_name, feature_selector in FEATURE_STRATEGIES.items():
        for model_name, model in models.items():
            # ❌ Pas de feature selection avec le réseau de neurones
            if model_name == "NeuralNetwork" and fs_name != "ALL_FEATURES":
                continue

            run_name = f"{model_name}__{fs_name}"

            with mlflow.start_run(run_name=run_name):
                # ==========================
                # Pipeline
                # ==========================
                steps = [
                    ("preprocessor", preprocessor),
                ]

                if feature_selector is not None:
                    steps.append(("feature_selection", feature_selector))

                steps.append(("model", model))

                pipeline = Pipeline(steps=steps)

                # ==========================
                # Évaluation
                # ==========================
                metrics = evaluate_model(
                    pipeline,
                    df_model,
                    y,
                )

                # ==========================
                # Logging MLflow – paramètres
                # ==========================
                mlflow.log_param("model", model_name)
                mlflow.log_param("feature_strategy", fs_name)

                if fs_name == "KBEST_7":
                    mlflow.log_param("k", 7)

                if model_name == "NeuralNetwork":
                    mlflow.log_param("epochs_max", 200)
                    mlflow.log_param("batch_size", 32)
                    mlflow.log_param("early_stopping_patience", 10)

                # ==========================
                # Logging MLflow – métriques
                # ==========================
                mlflow.log_metrics(metrics)

                print(f"\n✅ {run_name}")
                print(metrics)


# ======================================================
# OLD MAIN
# ======================
def main_20260415_11h45():

    # ==========================
    # Chargement des données
    # ==========================
    df = load_data_from_api()

    # ==========================
    # Préprocessing
    # ==========================
    df_model, y, preprocessor, _ = preprocessing(
        df=df,
        target_col=TARGET_COL,
        training=True,
        feature_strategy="all",
    )

    # ==========================
    # Modèles à comparer
    # ==========================
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
        ),
        "NeuralNetwork": nn_model,
    }

    # ==========================
    # Entraînement + MLflow
    # ==========================

    for fs_name, feature_selector in FEATURE_STRATEGIES.items():
        for model_name, model in models.items():
            # ❌ Pas de feature selection + NN
            if model_name == "NeuralNetwork" and fs_name != "ALL_FEATURES":
                continue

            run_name = f"{model_name}__{fs_name}"

            with mlflow.start_run(run_name=run_name):
                steps = [("preprocessor", preprocessor)]

                if feature_selector is not None:
                    steps.append(("feature_selection", feature_selector))

                steps.append(("model", model))

                pipeline = Pipeline(steps=steps)

                # ✅ ÉVALUATION
                metrics = evaluate_model(pipeline, df_model, y)

                # ✅ PARAMÈTRES
                mlflow.log_param("model", model_name)
                mlflow.log_param("feature_strategy", fs_name)

                if fs_name == "KBEST_7":
                    mlflow.log_param("k", 7)

                if model_name == "NeuralNetwork":
                    mlflow.log_param("epochs_max", 200)
                    mlflow.log_param("batch_size", 32)
                    mlflow.log_param("early_stopping_patience", 10)

                # ✅ MÉTRIQUES
                mlflow.log_metrics(metrics)

                print(f"\n✅ {run_name}")
                print(metrics)


def main_previous():

    # ---------- Chargement des données ----------
    response = requests.get(URL_API)
    response.raise_for_status()

    df = pd.DataFrame(response.json())

    print("✅ Colonnes reçues depuis l'API :")
    print(df.columns.tolist())

    # ---------- Boucle des runs ----------
    for cfg in FEATURE_RUNS:
        with mlflow.start_run(run_name=cfg["run_name"]):
            mlflow.log_param("feature_strategy", cfg["strategy"])
            if "k" in cfg:
                mlflow.log_param("k_features", cfg["k"])

            # ---------- Preprocessing ----------
            # X, y = preprocessing(
            #   df,
            #    target_col=TARGET_COL,
            #    strategy=cfg["strategy"],
            #    k=cfg.get("k"),
            # )

            X, y, preprocessor, feature_names = preprocessing(
                df=df,
                target_col=TARGET_COL,
                training=True,
                feature_strategy=cfg["strategy"],
                k_features=cfg.get("k", None),
            )
            X_train, X_test, y_train, y_test = split(X, y)

            # =============================================
            # DATASET STATS (MLflow)
            # =============================================

            mlflow.log_metric("n_train_samples", X_train.shape[0])
            mlflow.log_metric("n_test_samples", X_test.shape[0])
            mlflow.log_metric("n_features", X_train.shape[1])

            mlflow.log_metric("target_mean", float(np.mean(y_train)))
            mlflow.log_metric("target_std", float(np.std(y_train)))
            mlflow.log_metric("target_min", float(np.min(y_train)))
            mlflow.log_metric("target_max", float(np.max(y_train)))

            # =============================================
            # MODEL
            # =============================================

            model = create_nn_model(X_train.shape[1])

            early_stopping = EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )

            # Log params modèle
            mlflow.log_param("model_type", "NeuralNetwork")
            mlflow.log_param("layers", "64-32-1")
            mlflow.log_param("activation", "relu")
            mlflow.log_param("optimizer", "adam")
            mlflow.log_param("early_stopping_patience", 10)

            history = model.fit(
                X_train,
                y_train,
                validation_split=0.2,
                epochs=200,
                batch_size=32,
                callbacks=[early_stopping],
                verbose=0,
            )

            # =============================================
            # PREDICTIONS
            # =============================================

            y_pred = model.predict(X_test).ravel()

            # =============================================
            # METRICS MODEL
            # =============================================

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            mlflow.log_metric("mae", mae)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)

            mlflow.log_metric("mae_over_mean_target", mae / np.mean(y_test))

            # =============================================
            # BASELINE (moyenne)
            # =============================================

            baseline_pred = np.full_like(y_test, fill_value=np.mean(y_train))

            baseline_mae = mean_absolute_error(y_test, baseline_pred)
            baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

            mlflow.log_metric("baseline_mae", baseline_mae)
            mlflow.log_metric("baseline_rmse", baseline_rmse)

            # =============================================
            # TRAINING INFO
            # =============================================

            mlflow.log_metric("n_epochs_trained", len(history.history["loss"]))

            mlflow.log_metric("final_train_loss", history.history["loss"][-1])

            mlflow.log_metric("final_val_loss", history.history["val_loss"][-1])

            # Sauvegarde modèle
            mlflow.keras.log_model(model, artifact_path="model")


if __name__ == "__main__":
    main()
