from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LOCAL_DATA_PATH = Path(__file__).with_name("local_mix_data.csv")
RDA_REFERENCE_PATH = Path(__file__).with_name("rda_local_reference.csv")
OFFICE_DATA_PATH = Path(__file__).with_name("office_cube_data.csv")


def rda_reference_strength(mixes):
    """Return the published Sri Lankan RDA w/c-strength reference."""
    binder = mixes[["Cement", "Blast Furnace Slag", "Fly Ash", "Silica Fume"]].sum(axis=1)
    water_cement = mixes["Water"] / binder.clip(lower=1e-9)
    strength_7 = 588.44 * np.exp(-7.327 * water_cement)
    strength_28 = 1032.9 * np.exp(-7.712 * water_cement)
    age_fraction = np.log(mixes["Age"].clip(lower=1) / 7) / np.log(28 / 7)
    return strength_7 + age_fraction * (strength_28 - strength_7)


def local_features(mixes, baseline_predictions):
    binder = mixes[["Cement", "Blast Furnace Slag", "Fly Ash", "Silica Fume"]].sum(axis=1)
    return mixes[
        ["Design grade", "Water", "Fly Ash", "Superplasticizer", "Coarse Aggregate", "Fine Aggregate"]
    ].assign(
        log_age=np.log(mixes["Age"]),
        binder_to_water=binder / mixes["Water"],
        blended_cement=mixes["Cement type"].ne("OPC").astype(int),
        silica_share=mixes["Silica Fume"] / binder,
        baseline_strength=baseline_predictions,
        rda_local_reference=rda_reference_strength(mixes),
    )


def office_features(mixes):
    """Features available consistently in the office cube-testing records."""
    if "Water cement ratio" in mixes:
        water_cement = mixes["Water cement ratio"]
    else:
        binder = mixes[["Cement", "Blast Furnace Slag", "Fly Ash", "Silica Fume"]].sum(axis=1)
        water_cement = mixes["Water"] / binder.clip(lower=1e-9)
    return pd.DataFrame(
        {
            "grade": mixes["Design grade"],
            "log_age": np.log(mixes["Age"].clip(lower=1)),
            "cement": mixes["Cement"],
            "wc": water_cement,
            "grade_wc": mixes["Design grade"] * water_cement,
        },
        index=mixes.index,
    )


def fit_office_model(data=None):
    """Fit the site-cube calibration model to batch means, not cube replicates."""
    data = pd.read_csv(OFFICE_DATA_PATH) if data is None else data
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(office_features(data), data["Strength"])
    return model


def recipe_groups(data, baseline_columns):
    ingredients = [column for column in baseline_columns if column != "Age"]
    return data.groupby(ingredients + ["Silica Fume"], sort=False).ngroup()


class ConservativeLocalModel:
    """Blend detailed mix fitting with the more stable grade/age estimate."""

    def __init__(self, mix_model, grade_model, mix_weight=0.25):
        self.mix_model = mix_model
        self.grade_model = grade_model
        self.mix_weight = mix_weight

    def predict(self, features):
        mix_prediction = self.mix_model.predict(features)
        grade_prediction = self.grade_model.predict(features[["Design grade", "log_age"]])
        return self.mix_weight * mix_prediction + (1 - self.mix_weight) * grade_prediction


def fit_local_model(features, strengths, groups):
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [1, 5, 15]},
        cv=GroupKFold(n_splits=5),
        scoring="neg_mean_absolute_error",
    )
    search.fit(features, strengths, groups=groups)
    grade_model = make_pipeline(StandardScaler(), Ridge(alpha=1))
    grade_model.fit(features[["Design grade", "log_age"]], strengths)
    return ConservativeLocalModel(search.best_estimator_, grade_model)


def evaluate_local_model(data, baseline_predictions, baseline_columns):
    features = local_features(data, baseline_predictions)
    strengths = data["Strength"]
    recipes = recipe_groups(data, baseline_columns)
    baseline_predictions = np.asarray(baseline_predictions)
    grade_features = features[["Design grade", "log_age"]]
    c70 = data["Design grade"].eq(70)

    for label, groups in (("Recipe", recipes), ("Project", data["Project"])):
        local = np.empty(len(data))
        grade_only = np.empty(len(data))
        for train, test in LeaveOneGroupOut().split(features, groups=groups):
            model = fit_local_model(features.iloc[train], strengths.iloc[train], recipes.iloc[train])
            local[test] = model.predict(features.iloc[test])
            grade_model = make_pipeline(StandardScaler(), Ridge(alpha=1))
            grade_model.fit(grade_features.iloc[train], strengths.iloc[train])
            grade_only[test] = grade_model.predict(grade_features.iloc[test])

        for subset, mask in (("All grades", np.ones(len(data), dtype=bool)), ("C70", c70)):
            print(f"\n{label} held out | {subset} | {mask.sum()} results")
            for name, predictions in (
                ("Random Forest", baseline_predictions),
                ("Design grade and age", grade_only),
                ("Sri Lanka local model", local),
            ):
                mae = mean_absolute_error(strengths[mask], predictions[mask])
                rmse = np.sqrt(mean_squared_error(strengths[mask], predictions[mask]))
                print(f"  {name:22} MAE {mae:5.2f} MPa | RMSE {rmse:5.2f} MPa")

        examples = data.loc[c70, ["Project", "Table row", "Age", "Strength"]].assign(
            random_forest=baseline_predictions[c70], local=local[c70]
        )
        print(examples.round(2).to_string(index=False))


if __name__ == "__main__":
    from concrete_strength_predictor import preprocess, train_model

    baseline_data = pd.read_csv(Path(__file__).with_name("concrete_data.csv"))
    training_inputs, _, training_strengths, _, scaler, columns = preprocess(baseline_data)
    baseline = train_model(training_inputs, training_strengths)
    data = pd.read_csv(LOCAL_DATA_PATH)
    predictions = baseline.predict(scaler.transform(data[columns]))
    evaluate_local_model(data, predictions, columns)
