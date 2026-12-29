import os

# One thread per library keeps results repeatable and the laptop usable (8 GB friendly).
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(var, "1")

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import argparse
import json
import time
import hashlib, optuna, features, sklearn, platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from features import (
    CAT,
    DAY,
    FEATURES,
    KEYS,
    NUM,
    TARGET,
    TRAIN_END,
    VAL_END,
    USE_KILOS,
    Predictor,
    add_features,
    forecast_rows,
    load_data,
    snapshot,
    split_data,
)

HIGH_VALUE_SHARE = (
    0.10  # the dearest 10% of grades (judged on training data) are "high-value"
)

INTERPRETABILITY = (
    {  # a plain-language note for the recommendation, not a measured value
        "Ridge": "high (one coefficient per feature)",
        "RandomForest": "medium (feature importance, many trees)",
        "ExtraTrees": "medium (feature importance, many trees)",
        "GradientBoosting": "medium (feature importance, sequential trees)",
        "XGBoost": "medium (feature importance, sequential trees)",
        "LightGBM": "medium (feature importance, sequential trees)",
        "ANN": "low (black box)",
    }
)



# Data checks and design of one evaluation round

def check_data(d):
    """Stop early, with a clear message, if the workbook has problems we should not train on."""
    need = KEYS + [DAY, TARGET, "sold kilos"]
    absent = [c for c in need if c not in d.columns]
    if absent:
        raise ValueError(f"Missing columns: {absent}")
    if d[need].isna().any().any():
        raise ValueError(
            "There are missing values in the key columns. Look at them before training."
        )
    for c in [TARGET, "sold kilos"]:
        if not (np.isfinite(d[c]) & (d[c] > 0)).all():
            raise ValueError(f"'{c}' must be positive everywhere.")
    if d.duplicated(KEYS + [DAY]).any():
        raise ValueError(
            "Several lots for one estate, grade and day. Combine them first."
        )
    return d.sort_values(DAY, kind="stable").reset_index(drop=True)


def design(past, future):
    """One round: learn from `past` (each row sees only earlier sales), forecast `future`
    using history frozen at the end of `past`."""
    f = add_features(past)
    return (
        f[FEATURES],
        f[TARGET].to_numpy(),
        forecast_rows(future, snapshot(past)),
        future[TARGET].to_numpy(),
    )



# Models

class KerasMLP(RegressorMixin, BaseEstimator):
    """A small neural network (with dropout) that behaves like any scikit-learn model."""

    def __init__(
        self, layers=(64, 32), 
        act="relu", 
        drop=0.0,
        lr=0.003, 
        batch=128,
        epochs=40,
        l2=0.0,
        optimizer ="adam",
        loss="mae"
    ):
        self.layers =layers
        self.act=act
        self.drop=drop 
        self.lr=lr
        self.batch=batch
        self.epochs=epochs
        self.l2=l2
        self.optimizer = optimizer
        self.loss =loss

    def fit(self, X, y):
        import tensorflow as tf

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(1)

        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        net = tf.keras.Sequential([tf.keras.Input((X.shape[1],))])

        #build hidden layer
        for units in self.layers:
            net.add(tf.keras.layers.Dense(units, activation=self.act,
            kernel_regularizer=(
                tf.keras.regularizers.L2(self.l2)
                if self.l2 else None
            )))
            net.add(
                tf.keras.layers.Dropout(self.drop)
            ) 
             # output layer for regression
        net.add(tf.keras.layers.Dense(1))

#select optimizer
        optim =  {
            "adam": tf.keras.optimizers.Adam,
            "rmsprop": tf.keras.optimizers.RMSprop
        }[self.optimizer]

        #select loss funtion
        loss =(
            tf.keras.losses.Huber()
            if self.loss == "huber"
            else self.loss
        )

        net.compile(optimizer=optim(learning_rate = self.lr),
                    loss = loss)
        
        net.fit(X, y, batch_size=self.batch, epochs=self.epochs, verbose=0)
        self.net_ = net
        return self

    def predict(self, X):
        return self.net_.predict(
            np.asarray(X, float), verbose=0).ravel()


def search_spaces(quick):
    trees = 40 if quick else 120
    models = {
        "Ridge": (Ridge(), {"alpha": [0.1, 1, 3, 10, 30, 100, 300]}),
        "RandomForest": (
            RandomForestRegressor(n_estimators=trees, random_state=42, n_jobs=2),
            {"min_samples_leaf": [2, 5, 10], "max_features": [0.3, 0.6, 1.0]},
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(n_estimators=trees, random_state=42, n_jobs=2),
            {"min_samples_leaf": [2, 5, 10], "max_features": [0.3, 0.6, 1.0]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [150, 300],
                "learning_rate": [0.03, 0.08],
                "max_depth": [2, 3, 4],
                "loss": ["huber", "squared_error"],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=42, n_jobs=2, tree_method="hist"),
            {
                "n_estimators": [200, 400],
                "learning_rate": [0.02, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.7, 1.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=42, verbose=-1, n_jobs=2),
            {
                "n_estimators": [200, 400],
                "learning_rate": [0.02, 0.05],
                "num_leaves": [15, 31, 63],
                "min_child_samples": [10, 30],
            },
        ),
        "ANN": (
            KerasMLP(),
            {
                "layers": [(32,), (64, 32), (128, 64), (64, 32, 16),(128, 64, 32),(128, 64, 32, 16)],
                "act": ["relu", "tanh"],
                "drop": [0.0, 0.1, 0.2],
                "lr": [0.001, 0.003, 0.005],
                "batch": [64, 128],
                "optimizer":["adam","rmsprop"],
                "loss":["mae","huber","mse"],
                "l2":[0.0,0.001,0.0001],
                "epochs": [8] if quick else [40, 60],
            },
        ),
    }

    for name in ("RandomForest", "ExtraTrees"):
        models[name][1].update(
            n_estimators=[40] if quick else [80, 140, 200],
            max_depth=[8, 15, None],
            min_samples_split=[2, 8, 15],
        )

        models["ExtraTrees"][1]["bootstrap"] = [
        False, True
    ]

    models["RandomForest"][1]["max_samples"] = [
        None, 0.7, 0.9
    ]

    models["GradientBoosting"][1]["min_samples_leaf"] = [
        1, 5, 10
    ]

    for name in ("LightGBM", "XGBoost"):
        models[name][1].update(
            colsample_bytree=[1.0, 0.75],
            reg_lambda=[0.0, 1.0, 5.0]
        )

    if quick:
        for name in ("GradientBoosting", "LightGBM", "XGBoost"):
            models[name][1]["n_estimators"] = [15, 30]
    return models

def reference_trials(name):

    earlier = {
        "Ridge": dict(alpha=3),

        "RandomForest": dict(
            min_samples_leaf=5,
            max_features=0.3,
            n_estimators=140,
            max_depth=None,
            min_samples_split=2,
            max_samples=None
        ),

        "ExtraTrees": dict(
            min_samples_leaf=2,
            max_features=0.3,
            n_estimators=80,
            max_depth=None,
            min_samples_split=2,
            bootstrap=False
        ),

        "GradientBoosting": dict(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            loss="huber",
            min_samples_leaf=1
        ),

        "LightGBM": dict(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            colsample_bytree=1.0,
            reg_lambda=0.0
        ),

        "XGBoost": dict(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.7,
            colsample_bytree=1.0,
            reg_lambda=1.0
        ),
    }

    if name != "ANN":
        return [earlier[name]]

    return [
        dict(
            layers=layers,
            act="tanh",
            drop=0.1,
            lr=0.003,
            batch=128,
            epochs=60,
            optimizer="adam",
            loss="mae",
            l2=0.0
        )
        for layers in [
            (64, 32),
            (64, 32, 16),
            (128, 64, 32, 16),
            (32,)
        ]
    ]

def wrap(regressor):
    """Preprocessing + model + log-price target, so the saved model answers directly in LKR per kg."""
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                NUM,
            ),
        ],
        sparse_threshold=0,
    )  # keep the matrix dense (the network needs that)
    target = make_pipeline(
        FunctionTransformer(np.log, inverse_func=np.exp), StandardScaler()
    )
    return make_pipeline(
        prep, TransformedTargetRegressor(regressor=regressor, transformer=target)
    )



# Scoring

def metrics(actual, pred):
    return dict(
        MAE=mean_absolute_error(actual, pred),
        RMSE=root_mean_squared_error(actual, pred),
        MAPE=float(np.mean(abs(actual - pred) / actual) * 100),
        R2=r2_score(actual, pred) if len(actual) > 1 else np.nan,
    )


def breakdown(frame, pred, high_grades):
    """Error by estate, grade, month and high-value band, with n and bias so small groups stand out."""
    r = pd.DataFrame(
        {
            "estate": frame["estate"].to_numpy(),
            "grade": frame["tea grade"].to_numpy(),
            "month": frame[DAY].dt.strftime("%Y-%m").to_numpy(),
            "actual": frame[TARGET].to_numpy(),
            "pred": pred,
        }
    )
    r["band"] = np.where(
        r["grade"].isin(high_grades), "high-value grades", "other grades"
    )
    r["abs_err"] = abs(r.actual - r.pred)
    r["squared_error"] = r.abs_err ** 2
    r["ape"] = r.abs_err / r.actual * 100
    r["bias"] = r.pred - r.actual
    parts = [
        r.groupby(c)
        .agg(
            n=("abs_err", "size"),
            MAE=("abs_err", "mean"),
            RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
            MAPE=("ape", "mean"),
            bias=("bias", "mean"),
        )
        .rename_axis("group")
        .reset_index()
        .assign(segment=c)
        for c in ["estate", "grade", "month", "band"]
    ]
    return pd.concat(parts, ignore_index=True)


BASE = "Last price"
ENSEMBLE = "Ensemble"
VERSION = "OLAX-8"
ROOT = Path(__file__).resolve().parent


def premium(d):
    med = d.groupby("tea grade")[TARGET].median()
    return med[med >= med.quantile(1 - HIGH_VALUE_SHARE)].index.tolist()


def grade_score(y, p, base):
    # A score below one beats the benchmark on this mix of errors.
    a, b = metrics(y, p), metrics(y, base)
    return sum(
        w * a[k] / max(b[k], 1e-8)
        for k, w in [("MAE", 0.45), ("RMSE", 0.25), ("MAPE", 0.30)]
    )


def fingerprint(d, args):
    # Any change to data, code or dependencies starts a separate study.
    digest = hashlib.sha256()
    for path in (__file__, features.__file__):
        digest.update(Path(path).read_bytes())
    digest.update(pd.util.hash_pandas_object(d, index=True).values.tobytes())
    versions = [
        version(k) for k in ("scikit-learn", "pandas", "numpy", "lightgbm", "optuna")
    ]
    import xgboost
    import importlib.metadata as meta

    packages = {
        p.metadata["Name"]: p.version
        for p in meta.distributions()
        if p.metadata["Name"].lower().startswith(("keras", "tensorflow"))
    }
    digest.update(
        str(
            (
                versions,
                xgboost.__version__,
                sorted(packages.items()),
                platform.python_version(),
                args.quick,
                args.trials,
                FEATURES,
                TRAIN_END,
                VAL_END,
            )
        ).encode()
    )
    return digest.hexdigest()[:20]


def folds_for(d):
    days = np.sort(d[DAY].unique())
    folds = []
    for i, j in TimeSeriesSplit(3).split(days):
        past = d[d[DAY].isin(days[i])]
        future = d[d[DAY].isin(days[j])]
        assert past[DAY].max() < future[DAY].min()
        a, y, x, z = design(past, future)
        ref = Predictor(None, premium(past), np.mean(y), (0, 0))
        folds.append(
            (a, y, x, z, ref.base(x), x["tea grade"].isin(ref.grades).to_numpy())
        )
    return folds


def tune(name, space, folds, cache, out, args):
    base, grid = space
    limit = min(2 if args.quick else args.trials, 
                len(ParameterGrid(grid)))
    # Save tuning progress in a local SQLite database
    cache.mkdir(parents=True, exist_ok=True)

    db_path = (cache / f"{name}.db").resolve()

    storage = f"sqlite:///{db_path.as_posix()}"

    def sampler(seed):
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(3, limit - 1))

    def study(seed):
        return optuna.create_study(
            storage=storage, study_name=name, load_if_exists=True, sampler=sampler(seed)
        )

    # If Optuna repeats a configuration, try an unused one instead.
    # The study is local and only one worker runs it at a time.
    def signature(params):
        return json.dumps(params, sort_keys=True)

    def objective(trial):
        params = {
            k: v[trial.suggest_categorical(k, list(range(len(v))))]
            for k, v in grid.items()
        }
        if signature(params) in seen:
            raise optuna.TrialPruned()
        trial.set_user_attr("params", params)
        forecasts = []
        for a, y, x, z, b, high in folds:
            pipe = wrap(clone(base).set_params(**params)).fit(a, y)
            forecasts.append((z, pipe.predict(x), b, high))
        # Tune separate correction strengths for ordinary and premium grades.
        choices = []
        for regular in (0.25, 0.5, 1.0):
            for special in (0.0, 0.25, 0.5, 1.0):
                scores = []
                for z, p, b, high in forecasts:
                    pred = b + np.where(high, special, regular) * (p - b)
                    scores.append(grade_score(z, pred, b))
                choices.append(
                    (np.mean(scores) + 0.1 * np.std(scores), regular, special, scores)
                )
        score, r, h, values = min(choices)
        trial.set_user_attr("weights", [r, h])
        trial.set_user_attr("fold_scores", values)
        return score

    s = study(42)

    if not s.trials and not args.quick:
        for config in reference_trials(name)[:limit]:
            s.enqueue_trial({
                k:grid[k].index(v)
                for k,v in config.items()
            })
    complete = optuna.trial.TrialState.COMPLETE

    seen = {signature(t.user_attrs["params"]) for t in s.trials if t.state == complete}
    while len(seen) < limit:
        s = study(42 + len(s.trials))
        s.optimize(objective, n_trials=1)
        trial = max(
            s.get_trials(
                states=(
                    complete,
                    optuna.trial.TrialState.PRUNED
                )
            ),
            key=lambda t: t.number
        )
        if trial.state != complete:
            remaining = [p for p in ParameterGrid(grid) if signature(p) not in seen]
            fallback = remaining[
                np.random.default_rng(42 + trial.number).integers(len(remaining))
            ]
            s.enqueue_trial({k: grid[k].index(v) for k, v in fallback.items()})
            continue
        seen.add(signature(trial.user_attrs["params"]))
        print(
            name,
            len(seen),
            "/",
            limit,
            "CV",
            round(trial.value, 4),
            "best",
            round(s.best_value, 4),
            flush=True,
        )
    print(name, "selected", s.best_trial.user_attrs["params"], flush=True)
    pd.DataFrame(
        [
            dict(trial=t.number, score=t.value, **t.user_attrs)
            for t in s.trials
            if t.state == complete
        ]
    ).to_csv(out / f"tuning_{name}.csv", index=False)
    return s.best_trial.user_attrs


def search(d, args, out, cache):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = folds_for(d)
    spaces = search_spaces(args.quick)
    return {
        name: tune(name, space, folds, cache, out, args)
        for name, space in spaces.items()
    }


def rank_score(y, p, b, seg, ref):
    # Overall error gets 70%. Each group gets equal say within its category.
    overall = grade_score(y, p, b)
    parts = {}
    for key in ("estate", "grade", "month", "band"):
        g = seg[seg.segment == key]
        g = g[g.group == "high-value grades"] if key == "band" else g[g.n >= 10]
        rows = g.merge(ref[ref.segment == key], on="group", suffixes=("", "_base"))
        ratio = (
            rows.MAE.mean() / max(rows.MAE_base.mean(), 1e-8) if len(rows) else overall
        )
        parts[key] = ratio
    score = (
        0.70 * overall
        + 0.07 * parts["estate"]
        + 0.07 * parts["grade"]
        + 0.06 * parts["month"]
        + 0.10 * parts["band"]
    )
    return dict(score=score, overall=overall, **parts)


def explain(model, x, y, out, make_shap):
    # Shuffle validation columns to see how much MAE increases.
    rng = np.random.default_rng(42)
    original = mean_absolute_error(y, model.predict(x))
    rows = []
    for c in FEATURES:
        q = x.copy()
        errors = []
        for _ in range(5):
            q[c] = rng.permutation(x[c].to_numpy())
            errors.append(mean_absolute_error(y, model.predict(q)) - original)
        rows.append(dict(feature=c, importance=np.mean(errors), std=np.std(errors)))
    pd.DataFrame(rows).sort_values("importance", ascending=False).to_csv(
        out / "feature_importance.csv", index=False
    )
    if not make_shap:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    # Approximate interventional SHAP with sampled feature orders.
    # Work with the original strings so all pipelines can be explained.
    data = x.sample(min(64, len(x)), random_state=427).reset_index(drop=True)
    contributions = np.zeros(data.shape)
    for _ in range(12):
        q = x.sample(
            len(data), replace=True, random_state=int(rng.integers(100000))
        ).reset_index(drop=True)
        order = rng.permutation(len(FEATURES))
        steps = [q.copy()]
        for j in order:
            col = FEATURES[j]
            q[col] = data[col]
            steps.append(q.copy())
        prices = model.predict(pd.concat(steps, ignore_index=True)).reshape(
            len(steps), len(data)
        )
        contributions[:, order] += np.diff(prices, axis=0).T / 12
    values = shap.Explanation(values=contributions, feature_names=FEATURES)
    shap.plots.bar(values, max_display=14, show=False)
    plt.xlabel("Mean absolute estimated SHAP value (LKR/kg)")
    plt.tight_layout()
    plt.savefig(out / "shap.png", dpi=160, bbox_inches="tight")
    plt.close()


def average_models(members, fitted):
    """Average fitted OLAX predictions in LKR/kg, after each model's own blending."""
    from sklearn.ensemble import VotingRegressor

    # The predictors are already fitted. Calling fit again would discard their settings.
    vote = VotingRegressor([(n, fitted[n]) for n in members])
    vote.estimators_ = [fitted[n] for n in members]
    return vote


def evaluate(d, chosen, args, out, dest):
    train, val, test = split_data(d)
    grades = premium(train)
    spaces = search_spaces(args.quick)
    names = [BASE] + list(chosen)
    scores, segments, ranking = [], [], []

    def fit(name, a, y):
        if name == ENSEMBLE:
            return average_models(members, {n: fit(n, a, y) for n in members})
        if name == BASE:
            return Predictor(None, grades, np.mean(y), (0, 0))
        settings = chosen[name]
        est = clone(spaces[name][0]).set_params(**settings["params"])
        pipe = wrap(est).fit(a, y)
        deployed = Predictor(
            pipe, grades, np.mean(y), settings["weights"], name == "ANN"
        )
        if name == "ANN":
            check = a.head(100)
            np.testing.assert_allclose(
                deployed.raw(check), pipe.predict(check), rtol=0.0001, atol=0.01
            )
        return deployed

    def record(name, part, frame, p):
        scores.append(
            dict(
                model=name,
                split=part,
                n=len(frame),
                **metrics(frame[TARGET].to_numpy(), p),
            )
        )
        seg = breakdown(frame, p, grades)
        segments.append(seg.assign(model=name, split=part))
        return seg

    a, y, x, z = design(train, val)
    benchmark = fit(BASE, a, y).predict(x)
    ref = breakdown(val, benchmark, grades)
    best = None
    best_score = np.inf
    finalists = {}
    members = []
    for name in names + [ENSEMBLE]:
        if name == ENSEMBLE:
            # Select the three best non-ANN regressors before looking at test data.
            members = list(finalists)
            model = average_models(members, finalists)
            print("Equal-weight ensemble:", ", ".join(members), flush=True)
        else:
            model = fit(name, a, y)
        # Use the same rows for all training scores.
        known = (a.Log_Previous.notna() | a.Grade_History.notna()).to_numpy()
        scores.append(
            dict(
                model=name,
                split="train",
                n=int(known.sum()),
                **metrics(y[known], model.predict(a.loc[known])),
            )
        )
        pred = model.predict(x)
        seg = record(name, "validation", val, pred)
        rank = rank_score(z, pred, benchmark, seg, ref)
        ranking.append(dict(model=name, **rank))
        if name not in (BASE, "ANN", ENSEMBLE):
            finalists[name] = model
            ordered = sorted(ranking, key=lambda row: row["score"])
            top = [row["model"] for row in ordered if row["model"] in finalists][:3]
            finalists = {n: finalists[n] for n in top}
        if name != BASE and rank["score"] < best_score:
            best_score = rank["score"]
            best = model
    finalists.clear()
    ensemble_info = {
        "members": members,
        "weights": {n: 1 / len(members) for n in members},
        "selection": "Top three non-ANN regressors by validation score",
    }
    rank = pd.DataFrame(ranking).sort_values("score", kind="stable")
    rank.to_csv(out / "ranking.csv", index=False)
    winner = rank.iloc[0].model
    best_ml = rank[rank.model != BASE].iloc[0].model
    print(rank.round(4).to_string(index=False), flush=True)
    print("Locked choice", winner, "| best ML", best_ml, flush=True)
    policy = dict(
        ensemble=ensemble_info,
        winner=winner,
        best_ml=best_ml,
        version=VERSION,
        use_kilos=USE_KILOS,
        validation_start=TRAIN_END,
        test_start=VAL_END,
    )
    (out / "selection.json").write_text(json.dumps(policy, indent=2))
    (out / "hyperparameters.json").write_text(
        json.dumps(
            dict(selected=chosen, ensemble=ensemble_info, spaces={k: v[1] for k, v in spaces.items()}),
            indent=2,
            default=str,
        )
    )
    # Refit on train and validation. No test price enters these inputs.
    dev = d[d[DAY] < VAL_END]
    c, u, q, t = design(dev, test)
    member_preds = []
    for name in names:
        p = fit(name, c, u).predict(q)
        record(name, "test", test, p)
        if name in members:
            member_preds.append(p)
    record(ENSEMBLE, "test", test, np.mean(member_preds, axis=0))
    results = pd.DataFrame(scores)
    results.to_csv(out / "model_comparison.csv", index=False)
    groups = pd.concat(segments, ignore_index=True)
    groups.to_csv(out / "segments.csv", index=False)
    print(results.round(3).to_string(index=False), flush=True)

    # After scoring, use every completed sale for future predictions.
    full = add_features(d)
    state = snapshot(d)
    dest.mkdir(exist_ok=True, parents=True)
    # Keep a separate experimental copy even when the ensemble loses.
    for name in dict.fromkeys([winner, best_ml, ENSEMBLE]):
        model = fit(name, full[FEATURES], full[TARGET].to_numpy())
        bundle = dict(
            model=model,
            name=name,
            features=FEATURES,
            state=state,
            cutoff=d[DAY].max(),
            high_value_grades=grades,
            version=VERSION,
            selection=policy,
        )
        filename = "ensemble.joblib" if name == ENSEMBLE else "best_ml.joblib"
        path = dest / ("model.joblib" if name == winner else filename)
        temp = path.with_suffix(".tmp")
        joblib.dump(bundle, temp, compress=3)
        restored = load_bundle(temp)
        rows = state[0][KEYS].assign(**{DAY: state[1], "sold kilos": 100.0})
        probe = forecast_rows(rows, state)
        pred = restored["model"].predict(probe)
        if not (np.isfinite(pred) & (pred > 0)).all():
            raise ValueError("Invalid prediction after reload")
        np.testing.assert_allclose(pred, model.predict(probe))
        temp.replace(path)
        print("Saved and verified", name, path, flush=True)

    scores = results[results.split == "test"].set_index("model")
    lines = [
        f"Validation selection: {winner}. Leading ML pipeline: {best_ml}.",
        "Ensemble averages the three validation leaders excluding ANN and baseline: " + ", ".join(members) + ".",
        "This requires maintaining three predictors and running all three for each estimate.",
        "Validation score uses error ratios to last price. Lower is better. The baseline scores 1.",
        "70% overall (45% MAE, 25% RMSE and 30% MAPE), 7% estate, 7% grade, 6% month and 10% premium MAE ratios.",
        "Group scores compare equally weighted mean group MAEs for groups with 10+ sales. Premium includes every sale in the top decile of training grade medians.",
        "Three expanding folds tune the pipeline and blending weights using overall ratios plus 0.1 times their standard deviation.",
        "A weight of zero repeats the last price. A weight of one uses the regressor alone.",
        "Training metrics use rows with history. Validation and test freeze price history at each cutoff.",
        "This period informed prior development. Verify on fresh dates before automated use.",
        "Review rare and premium estimates with a person. Monitor monthly against last price and refresh the snapshot after new sales.",
        f"Importance charts explain {best_ml} on validation. Permutation estimates can vary when historical features overlap.",
        "Last price is easy to explain. ML models require versioned dependencies and preprocessing.",
    ]
    for name in dict.fromkeys([BASE, best_ml, ENSEMBLE]):
        v = scores.loc[name]
        lines.append(
            f"{name} test MAE {v.MAE:.2f}, RMSE {v.RMSE:.2f}, MAPE {v.MAPE:.2f}%, R2 {v.R2:.3f}."
        )
    lines.extend(
        f"{name} interpretability: {note}" for name, note in INTERPRETABILITY.items()
    )
    (out / "recommendation.txt").write_text("\n".join(lines), encoding="utf8")
    explain(best, x, z, out, not args.no_shap)


def load_bundle(path):
    # Only open trusted local artifacts.
    b = joblib.load(path)
    if b["version"] != VERSION or b["features"] != FEATURES:
        raise ValueError("Retrain with matching features.py")
    return b


def predict_sale(bundle, date, estate, grade, kilos):
    day = pd.Timestamp(date).normalize()
    kilos = float(kilos)
    if pd.isna(day) or day <= bundle["cutoff"]:
        raise ValueError("Select a date after the latest sale.")
    if not np.isfinite(kilos) or kilos <= 0:
        raise ValueError("Enter positive expected kilos.")
    table = bundle["state"][0]
    if not ((table["estate"] == estate) & (table["tea grade"] == grade)).any():
        raise ValueError("Unknown estate and grade combination.")
    row = pd.DataFrame(
        [[day, estate, grade, kilos]], columns=[DAY] + KEYS + ["sold kilos"]
    )
    price = round(
        float(bundle["model"].predict(forecast_rows(row, bundle["state"]))[0]), 2
    )
    if price <= 0 or not np.isfinite(price * kilos):
        raise ValueError("Cannot estimate this sale.")
    return dict(
        price=price,
        proceeds=round(price * kilos, 2),
        model=bundle["name"],
        version=VERSION,
        warnings=(
            ["Premium grade. Request manual review."]
            if grade in bundle["high_value_grades"]
            else []
        ),
        disclaimer="An estimate only. The selling price is not guaranteed.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=next(
            (
                r / "sale_data.xlsx"
                for r in [ROOT / "data", ROOT / "data/raw", ROOT.parent / "data"]
                if (r / "sale_data.xlsx").exists()
            ),
            ROOT / "data/sale_data.xlsx",
        ),
    )
    parser.add_argument("--out", type=Path, default=ROOT / "olax_outputs_improved")
    parser.add_argument("--trials", "--n-iter", type=int, default=15)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("Use at least two trials.")
    if hasattr(os, "umask"):
        os.umask(0o077)
    d = check_data(load_data(args.data))
    tr, va, te = split_data(d)
    if tr[DAY].nunique() < 8 or va.empty or te.empty:
        parser.error("Review date cutoffs.")
    print(VERSION, "train, validation, test", len(tr), len(va), len(te))
    root = args.out / "quick" if args.quick else args.out
    root.mkdir(parents=True, exist_ok=True)
    (root / ".gitignore").write_text("*\n")
    out = root / "reports"
    cache = root / "cache" / fingerprint(tr, args)
    for folder in (out, cache):
        folder.mkdir(exist_ok=True, parents=True)
    chosen = search(tr, args, out, cache)
    evaluate(d, chosen, args, out, root / "models")


if __name__ == "__main__":
    main()
