"""Model classes that need to live in their own importable file.

The web app loads the saved model with joblib, and joblib can only rebuild a class if it can import it.
That is why these are not defined inside train.py."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


class ChangeFromLast(RegressorMixin, BaseEstimator):
    """Predict the CORRECTION to 'the last price' instead of the price itself.

    Prices follow their own history very closely (correlation about 0.96), so the model's job becomes
    the small adjustment on top of a strong starting guess:
        log(price) = log(last price) + learned correction
    The starting guess is the previous price of the same estate and grade, then the grade's history,
    then the training average. The saved model still answers directly in LKR per kg."""

    def __init__(self, inner=None):
        self.inner = inner

    def _start(self, X):
        return X["Log_Previous"].fillna(X["Grade_History"]).fillna(self.fallback_).to_numpy()

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.fallback_ = float(np.log(y).mean())
        self.inner_ = clone(self.inner).fit(X, np.log(y) - self._start(X))
        return self

    def predict(self, X):
        return np.exp(self._start(X) + self.inner_.predict(X))


class KerasMLP(RegressorMixin, BaseEstimator):
    """A small neural network (with dropout) that behaves like any scikit-learn model."""

    def __init__(self, layers=(64, 32), act="relu", drop=0.0, lr=0.003, batch=128, epochs=40):
        self.layers, self.act, self.drop, self.lr, self.batch, self.epochs = layers, act, drop, lr, batch, epochs

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(1)
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        net = tf.keras.Sequential([tf.keras.Input((X.shape[1],))])
        for units in self.layers:
            net.add(tf.keras.layers.Dense(units, activation=self.act))
            net.add(tf.keras.layers.Dropout(self.drop))      # switches units off at random to avoid memorising
        net.add(tf.keras.layers.Dense(1))
        net.compile(tf.keras.optimizers.Adam(self.lr), "mae")
        net.fit(X, y, batch_size=self.batch, epochs=self.epochs, verbose=0)
        self.net_ = net
        return self

    def predict(self, X):
        return self.net_.predict(np.asarray(X, float), verbose=0).ravel()


class AverageModel(RegressorMixin, BaseEstimator):
    """Averages the predictions of several models (an ensemble).

    Models make different mistakes, so their average is usually steadier than any single one.
    `fit` trains every member on the same data; `predict` returns the mean in LKR per kg."""

    def __init__(self, estimators=None):
        self.estimators = estimators

    def fit(self, X, y):
        for estimator in self.estimators:
            estimator.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([estimator.predict(X) for estimator in self.estimators], axis=0)
