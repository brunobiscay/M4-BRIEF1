import mlflow
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

from modules.preprocess import preprocessing

# ======================================================
# CONFIG
# ======================================================

URL_API = "http://127.0.0.1:8000/zones"
TARGET_COL = "caracteristiques_habitat.medv"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "immo-boston-regression"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# ======================================================
# FEATURE SELECTION STRATEGIES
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
# UTILS
# ======================================================


def load_data_from_api():
    response = requests.get(URL_API)
    response.raise_for_status()
    return pd.DataFrame(response.json())


def log_regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    mlflow.log_metric("mae", mae)
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


# ======================================================
# NEURAL NETWORK
# ======================================================


def create_nn_model(input_dim: int):
    model = Sequential(
        [
            Input(shape=(input_dim,)),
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


# ======================================================
# MAIN
# ======================================================


def main():

    # ==========================
    # Chargement des données
    # ==========================
    df = load_data_from_api()

    df_model, y, preprocessor, _ = preprocessing(
        df=df,
        target_col=TARGET_COL,
        training=True,
        feature_strategy="all",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df_model,
        y,
        test_size=0.2,
        random_state=42,
    )

    # ==========================
    # Modèles classiques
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
    }

    # ==========================
    # Boucle modèles + features
    # ==========================
    for fs_name, feature_selector in FEATURE_STRATEGIES.items():
        for model_name, model in models.items():
            run_name = f"{model_name}__{fs_name}"

            with mlflow.start_run(run_name=run_name):
                steps = [("preprocessor", preprocessor)]

                if feature_selector is not None:
                    steps.append(("feature_selection", feature_selector))

                steps.append(("model", model))

                pipeline = Pipeline(steps=steps)

                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)

                metrics = log_regression_metrics(y_test, y_pred)

                # Params MLflow
                mlflow.log_param("model", model_name)
                mlflow.log_param("feature_strategy", fs_name)

                if fs_name == "KBEST_7":
                    mlflow.log_param("k", 7)

                if fs_name == "RF_IMPORTANCE_7":
                    mlflow.log_param("importance_model", "RandomForest")

                mlflow.log_metric("n_samples_train", len(X_train))
                mlflow.log_metric("n_samples_test", len(X_test))

                print(f"\n✅ {run_name}")
                print(metrics)

    # ==========================
    # Réseau de neurones (sans feature selection)
    # ==========================
    with mlflow.start_run(run_name="NeuralNetwork__ALL_FEATURES"):
        X_train_p = preprocessor.fit_transform(X_train)
        X_test_p = preprocessor.transform(X_test)

        nn = create_nn_model(X_train_p.shape[1])

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        )

        nn.fit(
            X_train_p,
            y_train,
            validation_split=0.2,
            epochs=200,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=0,
        )

        y_pred_nn = nn.predict(X_test_p).ravel()

        metrics = log_regression_metrics(y_test, y_pred_nn)

        mlflow.log_param("model", "NeuralNetwork")
        mlflow.log_param("feature_strategy", "ALL_FEATURES")
        mlflow.log_param("epochs_max", 200)
        mlflow.log_param("batch_size", 32)
        mlflow.log_param("early_stopping_patience", 10)

        mlflow.log_metric("n_samples_train", len(X_train))
        mlflow.log_metric("n_samples_test", len(X_test))

        print("\n✅ NeuralNetwork__ALL_FEATURES")
        print(metrics)


# ======================================================
# ENTRY POINT
# ======================================================

if __name__ == "__main__":
    main()
