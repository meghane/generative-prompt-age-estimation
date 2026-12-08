
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
import lightgbm as lgb

from PIL import Image
from tqdm import tqdm

from timm.data import resolve_model_data_config, create_transform

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge

from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
OUTPUT_DIR = ROOT / "outputs"
SUBMISSION_DIR = ROOT / "submissions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
BATCH_SIZE = 8

USE_DINO_LARGE = True
USE_AGE_MODEL = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# DATA LOADING
# ==========================================

def load_data():

    train_path = DATA_DIR / "training.csv"

    if not train_path.exists():
        train_path = DATA_DIR / "train.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(DATA_DIR / "test.csv")

    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()

    train["Image"] = train["Image"].astype(str).str.strip()
    test["Image"] = test["Image"].astype(str).str.strip()

    train["Age"] = pd.to_numeric(train["Age"])

    return train, test


def build_image_index():

    image_paths = {}

    for path in IMAGE_DIR.rglob("*"):

        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            key = path.name.lower()

            if key in image_paths:
                raise ValueError(f"Duplicate image: {key}")

            image_paths[key] = path

    return image_paths


def rmse(actual, predicted):

    return np.sqrt(
        np.mean((actual - predicted) ** 2)
    )


def clear_memory():

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ==========================================
# HANDCRAFTED FEATURES
# ==========================================

def extract_statistics(path):

    with Image.open(path) as image:

        image = image.convert("RGB")
        image = image.resize((256, 256))

        img = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    gray = img.mean(axis=2)

    features = []

    # Color and intensity features
    for channel in [
        img[:, :, 0],
        img[:, :, 1],
        img[:, :, 2],
        gray
    ]:

        features.extend([
            channel.mean(),
            channel.std(),
            channel.min(),
            channel.max()
        ])

        features.extend(
            np.percentile(
                channel,
                [5, 10, 25, 50, 75, 90, 95]
            )
        )

        hist, _ = np.histogram(
            channel,
            bins=16,
            range=(0, 1)
        )

        features.extend(hist / channel.size)

    # Gradient and texture features
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)

    features.extend([
        gradient.mean(),
        gradient.std(),
        gradient.max()
    ])

    features.extend(
        np.percentile(
            gradient,
            [50, 75, 90, 95, 99]
        )
    )

    # Regional image statistics
    for grid_size in [2, 4, 8]:

        rows = np.array_split(
            gray,
            grid_size,
            axis=0
        )

        for row in rows:

            for tile in np.array_split(
                row,
                grid_size,
                axis=1
            ):

                ty, tx = np.gradient(tile)
                texture = np.hypot(tx, ty)

                features.extend([
                    tile.mean(),
                    tile.std(),
                    texture.mean(),
                    texture.std()
                ])

    return np.asarray(
        features,
        dtype=np.float32
    )


# ==========================================
# PRETRAINED IMAGE EMBEDDINGS
# ==========================================

def extract_embeddings(
    model_key,
    model_name,
    names,
    image_paths,
    batch_size=BATCH_SIZE
):

    cache_path = (
        OUTPUT_DIR / f"features_{model_key}.npz"
    )

    # Reuse existing cached features
    if cache_path.exists():

        with np.load(
            cache_path,
            allow_pickle=False
        ) as cache:

            if np.array_equal(
                cache["names"],
                np.asarray(names)
            ):

                print(f"Loaded cached {model_key} features")

                return cache["features"]

    print(f"\nLoading {model_key}: {model_name}")

    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0
    ).to(DEVICE)

    model.eval()

    config = resolve_model_data_config(model)

    transform = create_transform(
        **config,
        is_training=False
    )

    features = []

    with torch.inference_mode():

        for start in tqdm(
            range(0, len(names), batch_size),
            desc=f"Extracting {model_key}"
        ):

            batch_names = names[
                start:start + batch_size
            ]

            batch = []

            for name in batch_names:

                with Image.open(
                    image_paths[name.lower()]
                ) as img:

                    batch.append(
                        transform(img.convert("RGB"))
                    )

            images = torch.stack(batch).to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):

                original = model(images)

                flipped = model(
                    torch.flip(images, dims=[3])
                )

                embeddings = (
                    original.float()
                    + flipped.float()
                ) / 2

            embeddings = embeddings.flatten(1)

            features.append(
                embeddings.cpu().numpy()
            )

    features = np.concatenate(
        features,
        axis=0
    )

    np.savez_compressed(
        cache_path,
        names=np.asarray(names),
        features=features
    )

    print(f"{model_key} shape: {features.shape}")

    del model
    clear_memory()

    return features


# ==========================================
# AGE-SPECIFIC FEATURES
# ==========================================

def extract_age_features(names, image_paths):

    cache_path = OUTPUT_DIR / "features_age_vit.npz"

    if cache_path.exists():

        with np.load(
            cache_path,
            allow_pickle=False
        ) as cache:

            if np.array_equal(
                cache["names"],
                np.asarray(names)
            ):

                print("Loaded cached age features")

                return cache["features"]

    model_name = "nateraw/vit-age-classifier"

    print(f"\nLoading age model: {model_name}")

    processor = AutoImageProcessor.from_pretrained(
        model_name
    )

    model = AutoModelForImageClassification.from_pretrained(
        model_name
    ).to(DEVICE)

    model.eval()

    features = []

    batch_size = 4

    with torch.inference_mode():

        for start in tqdm(
            range(0, len(names), batch_size),
            desc="Extracting age-specific features"
        ):

            images = []

            for name in names[start:start + batch_size]:

                with Image.open(
                    image_paths[name.lower()]
                ) as img:

                    images.append(
                        img.convert("RGB")
                    )

            inputs = processor(
                images=images,
                return_tensors="pt"
            )

            pixels = inputs["pixel_values"].to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):

                original = model(
                    pixel_values=pixels,
                    output_hidden_states=True
                )

                flipped = model(
                    pixel_values=torch.flip(
                        pixels,
                        dims=[3]
                    ),
                    output_hidden_states=True
                )

                # Extract age-related visual representations
                embedding = (
                    original.hidden_states[-1][:, 0].float()
                    + flipped.hidden_states[-1][:, 0].float()
                ) / 2

                # Extract age-category probabilities
                probabilities = (
                    original.logits.float().softmax(dim=1)
                    + flipped.logits.float().softmax(dim=1)
                ) / 2

                combined = torch.cat(
                    [embedding, probabilities],
                    dim=1
                )

            features.append(
                combined.cpu().numpy()
            )

    features = np.concatenate(
        features,
        axis=0
    )

    np.savez_compressed(
        cache_path,
        names=np.asarray(names),
        features=features
    )

    print(f"Age feature shape: {features.shape}")

    del model
    clear_memory()

    return features


# ==========================================
# ORIGINAL BASELINE MODELS
# ==========================================

def create_baseline_models():

    pca_svr = make_pipeline(
        StandardScaler(),
        PCA(
            n_components=64,
            random_state=SEED
        ),
        SVR(
            kernel="rbf",
            C=50,
            epsilon=1,
            gamma="scale"
        )
    )

    svr = make_pipeline(
        StandardScaler(),
        SVR(
            kernel="rbf",
            C=50,
            epsilon=1,
            gamma="scale"
        )
    )

    lightgbm = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=7,
        max_depth=4,
        min_child_samples=15,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        verbosity=-1,
        n_jobs=-1
    )

    return pca_svr, svr, lightgbm


# ==========================================
# V2 REGRESSION MODELS
# ==========================================

def build_candidates():

    candidates = {}

    # PCA and support vector regression
    for components in [32, 64, 128]:

        for c in [25, 100, 300]:

            name = f"pca{components}_svr{c}"

            candidates[name] = make_pipeline(
                StandardScaler(),
                PCA(
                    n_components=components,
                    random_state=SEED
                ),
                SVR(
                    kernel="rbf",
                    C=c,
                    epsilon=0.5,
                    gamma="scale"
                )
            )

    # SVR without PCA
    for c in [50, 150]:

        candidates[f"svr{c}"] = make_pipeline(
            StandardScaler(),
            SVR(
                kernel="rbf",
                C=c,
                epsilon=1,
                gamma="scale"
            )
        )

    # Kernel ridge regression
    for alpha in [0.01, 0.1, 1.0]:

        candidates[f"krr{alpha}"] = make_pipeline(
            StandardScaler(),
            PCA(
                n_components=64,
                random_state=SEED
            ),
            KernelRidge(
                alpha=alpha,
                kernel="rbf",
                gamma=0.0005
            )
        )

    # Regularized linear regression
    candidates["ridge"] = make_pipeline(
        StandardScaler(),
        Ridge(alpha=100)
    )

    return candidates


# ==========================================
# CROSS-VALIDATION
# ==========================================

def evaluate_model(model, X, y, folds):

    n_train = len(y)

    X_train = X[:n_train]
    X_test = X[n_train:]

    oof = np.zeros(n_train)
    predictions = np.zeros(len(X_test))

    for train_idx, val_idx in folds:

        estimator = clone(model)

        estimator.fit(
            X_train[train_idx],
            y[train_idx]
        )

        oof[val_idx] = estimator.predict(
            X_train[val_idx]
        )

        predictions += (
            estimator.predict(X_test) / len(folds)
        )

    oof = np.clip(
        oof,
        y.min(),
        y.max()
    )

    predictions = np.clip(
        predictions,
        y.min(),
        y.max()
    )

    return oof, predictions


# ==========================================
# ENSEMBLE WEIGHT OPTIMIZATION
# ==========================================

def optimize_weights(y, matrix):

    n_models = matrix.shape[1]

    initial = np.ones(n_models) / n_models

    def objective(weights):

        predictions = matrix @ weights

        mse = np.mean(
            (y - predictions) ** 2
        )

        penalty = 0.5 * np.sum(
            weights ** 2
        )

        return mse + penalty

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * n_models,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1
            }
        ],
        options={
            "maxiter": 500,
            "ftol": 1e-10
        }
    )

    if not result.success:
        return initial

    weights = np.maximum(result.x, 0)

    return weights / weights.sum()


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print(f"Using device: {DEVICE}")

    train, test = load_data()

    y = train["Age"].to_numpy(
        dtype=np.float64
    )

    names = (
        train["Image"].tolist()
        + test["Image"].tolist()
    )

    image_paths = build_image_index()

    missing = [
        name for name in names
        if name.lower() not in image_paths
    ]

    print(f"Training images: {len(train)}")
    print(f"Testing images: {len(test)}")
    print(f"Images found: {len(image_paths)}")
    print(f"Missing images: {len(missing)}")

    if missing:
        raise FileNotFoundError(missing[:20])

    # --------------------------------------
    # DINOv2 Base
    # --------------------------------------

    base = extract_embeddings(
        "dinov2",
        "vit_base_patch14_dinov2.lvd142m",
        names,
        image_paths
    )

    feature_sets = {
        "dinov2_base": base
    }

    # --------------------------------------
    # DINOv2 Large
    # --------------------------------------

    if USE_DINO_LARGE:

        try:

            large = extract_embeddings(
                "dinov2_large",
                "vit_large_patch14_dinov2.lvd142m",
                names,
                image_paths,
                batch_size=1
            )

            feature_sets["dinov2_large"] = large

            feature_sets["dinov2_combined"] = (
                np.concatenate(
                    [base, large],
                    axis=1
                )
            )

        except Exception as error:

            print(f"DINOv2 Large unavailable: {error}")

        finally:

            clear_memory()

    # --------------------------------------
    # Age-specific visual features
    # --------------------------------------

    if USE_AGE_MODEL:

        try:

            age_features = extract_age_features(
                names,
                image_paths
            )

            feature_sets["age_vit"] = age_features

            feature_sets["base_age"] = np.concatenate(
                [base, age_features],
                axis=1
            )

            if "dinov2_large" in feature_sets:

                feature_sets["large_age"] = (
                    np.concatenate(
                        [large, age_features],
                        axis=1
                    )
                )

                feature_sets["all_transformers"] = (
                    np.concatenate(
                        [base, large, age_features],
                        axis=1
                    )
                )

        except Exception as error:

            print(f"Age model unavailable: {error}")

        finally:

            clear_memory()

    # --------------------------------------
    # Reconstruct original combined features
    # --------------------------------------

    resnet = extract_embeddings(
        "resnet50",
        "resnet50.a1_in1k",
        names,
        image_paths
    )

    efficientnet = extract_embeddings(
        "efficientnet",
        "efficientnet_b0.ra_in1k",
        names,
        image_paths
    )

    statistics = np.stack([
        extract_statistics(
            image_paths[name.lower()]
        )
        for name in tqdm(
            names,
            desc="Extracting statistics"
        )
    ])

    combined_v1 = np.concatenate(
        [
            statistics,
            base,
            resnet,
            efficientnet
        ],
        axis=1
    )

    # --------------------------------------
    # Validation splits
    # --------------------------------------

    bins = pd.qcut(
        y,
        q=10,
        labels=False,
        duplicates="drop"
    )

    splitter = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    folds = list(
        splitter.split(
            np.zeros(len(y)),
            bins
        )
    )

    results = []

    def record(name, model, X):

        oof, pred = evaluate_model(
            model,
            X,
            y,
            folds
        )

        score = rmse(y, oof)

        results.append({
            "name": name,
            "score": score,
            "oof": oof,
            "pred": pred
        })

        print(f"{name:45s} RMSE: {score:.4f}")

        return oof, pred

    # --------------------------------------
    # Evaluate reconstructed V1 baseline
    # --------------------------------------

    print("\n========== V1 BASELINE ==========")

    pca_svr, svr, lightgbm = create_baseline_models()

    baseline = [
        record(
            "v1_pca_svr",
            pca_svr,
            base
        ),
        record(
            "v1_svr",
            svr,
            base
        ),
        record(
            "v1_lightgbm",
            lightgbm,
            combined_v1
        )
    ]

    baseline_oof = np.mean(
        [item[0] for item in baseline],
        axis=0
    )

    baseline_pred = np.mean(
        [item[1] for item in baseline],
        axis=0
    )

    baseline_score = rmse(
        y,
        baseline_oof
    )

    print(f"V1 ensemble RMSE: {baseline_score:.4f}")

    # --------------------------------------
    # Evaluate V2 models
    # --------------------------------------

    candidates = build_candidates()

    with threadpool_limits(limits=4):

        for feature_name, X in feature_sets.items():

            print(
                f"\n========== "
                f"{feature_name.upper()} =========="
            )

            for model_name, model in candidates.items():

                record(
                    f"{feature_name}_{model_name}",
                    model,
                    X
                )

    # --------------------------------------
    # Model rankings
    # --------------------------------------

    results.sort(
        key=lambda item: item["score"]
    )

    print("\n========== TOP 15 MODELS ==========")

    for item in results[:15]:

        print(
            f"{item['name']:45s} "
            f"{item['score']:.4f}"
        )

    # --------------------------------------
    # Weighted ensemble
    # --------------------------------------

    selected = results[:10]

    selected.append({
        "name": "v1_ensemble",
        "score": baseline_score,
        "oof": baseline_oof,
        "pred": baseline_pred
    })

    oof_matrix = np.column_stack([
        item["oof"]
        for item in selected
    ])

    test_matrix = np.column_stack([
        item["pred"]
        for item in selected
    ])

    weights = optimize_weights(
        y,
        oof_matrix
    )

    final_oof = oof_matrix @ weights
    final_pred = test_matrix @ weights

    final_score = rmse(
        y,
        final_oof
    )

    print("\n========== V2 ENSEMBLE ==========")

    for item, weight in zip(selected, weights):

        if weight > 0.001:

            print(
                f"{item['name']:45s} "
                f"Weight: {weight:.4f}"
            )

    print(f"\nV1 RMSE: {baseline_score:.4f}")
    print(f"V2 RMSE: {final_score:.4f}")

    improvement = (
        (baseline_score - final_score)
        / baseline_score * 100
    )

    print(f"Local improvement: {improvement:.2f}%")

    # --------------------------------------
    # Save validation results
    # --------------------------------------

    pd.DataFrame({
        "Image": train["Image"],
        "Actual_Age": y,
        "V1_Prediction": baseline_oof,
        "V2_Prediction": final_oof
    }).to_csv(
        OUTPUT_DIR / "age_validation_v2.csv",
        index=False
    )

    # Save model rankings
    pd.DataFrame([
        {
            "Model": item["name"],
            "RMSE": item["score"]
        }
        for item in results
    ]).to_csv(
        OUTPUT_DIR / "age_model_scores_v2.csv",
        index=False
    )

    # Save ensemble weights
    pd.DataFrame({
        "Model": [
            item["name"]
            for item in selected
        ],
        "Weight": weights
    }).to_csv(
        OUTPUT_DIR / "age_ensemble_weights_v2.csv",
        index=False
    )

    # Save individual model predictions
    prediction_data = {
        "Image": test["Image"]
    }

    for item in selected:

        prediction_data[item["name"]] = item["pred"]

    pd.DataFrame(prediction_data).to_csv(
        OUTPUT_DIR / "age_candidate_predictions_v2.csv",
        index=False
    )

    # --------------------------------------
    # Generate V2 submission
    # --------------------------------------

    submission = pd.DataFrame({
        "Image": test["Image"],
        "Age": np.clip(
            final_pred,
            y.min(),
            y.max()
        )
    })

    assert len(submission) == len(test)
    assert submission["Image"].is_unique
    assert np.isfinite(submission["Age"]).all()

    output_path = (
        SUBMISSION_DIR / "submission_age_v2.csv"
    )

    submission.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------
    # Generate conservative V1/V2 blend
    # --------------------------------------

    original_path = (
        SUBMISSION_DIR / "submission_age.csv"
    )

    blend_base = baseline_pred

    # Use the actual original submission when available
    if original_path.exists():

        original = pd.read_csv(original_path)

        if (
            {"Image", "Age"}.issubset(original.columns)
            and original["Image"].is_unique
        ):

            aligned = test[["Image"]].merge(
                original[["Image", "Age"]],
                on="Image",
                how="left"
            )

            original_ages = pd.to_numeric(
                aligned["Age"],
                errors="coerce"
            ).to_numpy()

            if np.isfinite(original_ages).all():

                blend_base = original_ages

                print(
                    "\nUsing original submission "
                    "for V1/V2 blend."
                )

    blended = submission.copy()

    blended["Age"] = np.clip(
        0.5 * blend_base
        + 0.5 * final_pred,
        y.min(),
        y.max()
    )

    blend_path = (
        SUBMISSION_DIR / "submission_age_v2_blend.csv"
    )

    blended.to_csv(
        blend_path,
        index=False
    )

    # --------------------------------------
    # Final results
    # --------------------------------------

    print("\n========== FINAL RESULTS ==========")

    print(f"V1 local RMSE: {baseline_score:.4f}")
    print(f"V2 local RMSE: {final_score:.4f}")

    print("\nPrediction statistics:")
    print(submission["Age"].describe())

    print("\nFirst 10 predictions:")
    print(submission.head(10))

    print(f"\nV2 submission saved to: {output_path}")
    print(f"Blended submission saved to: {blend_path}")


if __name__ == "__main__":
    main()
