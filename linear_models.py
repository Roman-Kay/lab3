"""Линейные модели с пакетным градиентным спуском."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from grader_contracts.linear_models import (
    BaselineComparisonResult, ClassificationInput, ClassificationResult,
    ClassificationMetrics, RegressionInput, RegressionResult,
)


def _arrays(data):
    x = np.asarray(data.train_features, dtype=float)
    y = np.asarray(data.train_target, dtype=float).reshape(-1)
    test = np.asarray(data.test_features, dtype=float)
    if x.ndim != 2 or test.ndim != 2 or test.shape[1] != x.shape[1]:
        raise ValueError("Признаки должны быть двумерными с одинаковым числом столбцов")
    if len(x) == 0 or len(y) != len(x):
        raise ValueError("Обучающая выборка пуста или размеры X и y не совпадают")
    if not all(np.isfinite(a).all() for a in (x, y, test)):
        raise ValueError("Данные должны содержать только конечные числа")
    if data.epochs < 1 or data.learning_rate <= 0:
        raise ValueError("epochs и learning_rate должны быть положительными")
    return x, y, test


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Минимизировать MSE пакетным градиентным спуском на готовых признаках."""
    x, y, test = _arrays(data)
    weights, bias, history = np.zeros(x.shape[1]), 0.0, []
    for _ in range(data.epochs):
        error = x @ weights + bias - y
        weights -= data.learning_rate * 2 * (x.T @ error) / len(y)
        bias -= data.learning_rate * 2 * error.mean()
        history.append(float(np.mean((x @ weights + bias - y) ** 2)))
    return RegressionResult(weights, float(bias), history, test @ weights + bias)


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Минимизировать бинарную кросс-энтропию без регуляризации."""
    x, y, test = _arrays(data)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Классы должны быть закодированы числами 0 и 1")
    weights, bias, history = np.zeros(x.shape[1]), 0.0, []
    for _ in range(data.epochs):
        error = _sigmoid(x @ weights + bias) - y
        weights -= data.learning_rate * (x.T @ error) / len(y)
        bias -= data.learning_rate * error.mean()
        logits = x @ weights + bias
        history.append(float(np.mean(np.logaddexp(0, logits) - y * logits)))
    probabilities = _sigmoid(test @ weights + bias)
    return ClassificationResult(weights, float(bias), history, probabilities,
                                (probabilities >= 0.5).astype(int))


def classification_metrics(target, predictions, probabilities):
    """ROC-AUC по вероятностям; остальные метрики по меткам при пороге 0.5."""
    return ClassificationMetrics(
        float(roc_auc_score(target, probabilities)),
        float(accuracy_score(target, predictions)),
        float(precision_score(target, predictions, zero_division=0)),
        float(recall_score(target, predictions, zero_division=0)),
        float(f1_score(target, predictions, zero_division=0)),
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравнить sklearn Logistic Regression, Decision Tree и KNN на одном split.

    Собственная логистическая модель оценивается отдельно как own_logistic
    в experiment_results.json; поля результата заданы неизменяемым контрактом.
    """
    x, y, test = _arrays(data)
    models = [LogisticRegression(C=1.0, max_iter=2000, random_state=42),
              DecisionTreeClassifier(max_depth=5, random_state=42),
              KNeighborsClassifier(n_neighbors=5)]
    results = []
    for model in models:
        model.fit(x, y)
        results.append(classification_metrics(data.test_target, model.predict(test),
                                              model.predict_proba(test)[:, 1]))
    return BaselineComparisonResult(*results)
