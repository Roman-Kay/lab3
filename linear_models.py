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
    return 1 / (1 + np.exp(-z))


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Минимизировать MSE пакетным градиентным спуском на готовых признаках."""
    x, y, test = _arrays(data)
    # вес, смещение, список для mse x.shape[1] - кол во столбцов
    weights, bias, history = np.zeros(x.shape[1]), 0.0, []
    for _ in range(data.epochs):
        # для каждого студентка вес на признак + смезение и вычитаем правльные овтеты
        error = x @ weights + bias - y
        
        for feature_index in range(x.shape[1]):
            # Берём этот признак у всех студентов.значния столбца по индексу
            feature_values = x[:, feature_index]

            # Вычисляем производную ошибки по его весу. по парну feature_values на error и берем среднее
            gradient = 2 * np.mean(feature_values * error)

            # Корректируем текущий вес небольшим шагом.
            weights[feature_index] -= data.learning_rate * gradient
        # берем производную от MSE по смещению bias. Берем среднее от ошибки и умножаем на 2
        bias -= data.learning_rate * 2 * error.mean()
        # Вычисляем MSE на обучающей выборке и добавляем в историю.
        history.append(float(np.mean((x @ weights + bias - y) ** 2)))

    return RegressionResult(weights, float(bias), history, test @ weights + bias)


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Минимизировать бинарную кросс-энтропию без регуляризации."""
    x, y, test = _arrays(data)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Классы должны быть закодированы числами 0 и 1")
    # вес, смещение, список для mse 
    weights, bias, history = np.zeros(x.shape[1]), 0.0, []
    for _ in range(data.epochs):
        error = _sigmoid(x @ weights + bias) - y
        for feature_index in range(x.shape[1]):
            feature_values = x[:, feature_index]
            # Вычисляем производную ошибки по его весу. по парно feature_values на error и берем среднее
            gradient = np.mean(feature_values * error)
            weights[feature_index] -= data.learning_rate * gradient
        bias -= data.learning_rate * error.mean()
        logits = x @ weights + bias
        history.append(float(np.mean(np.logaddexp(0, logits) - y * logits)))
    probabilities = _sigmoid(test @ weights + bias)
    return ClassificationResult(weights, float(bias), history, probabilities,
                                (probabilities >= 0.5).astype(int))


def classification_metrics(target, predictions, probabilities):
    """ROC-AUC по вероятностям; остальные метрики по меткам при пороге 0.5."""
    return ClassificationMetrics(
        # Оцениваем способность модели различать классы 0 и 1 чем больше правльных ответов тем больше roc_auc_score. 0.5 - случайная модель, 1.0 - идеальная модель
        float(roc_auc_score(target, probabilities)),
        # тоже самое но уже не по вероятностям а по меткам. 
        float(accuracy_score(target, predictions)),
        # сколько из предсказанных моделью единиц действительно являются единицами.
        float(precision_score(target, predictions, zero_division=0)),
        # показывает, сколько реально существующих единиц модель смогла правильно обнаружить
        float(recall_score(target, predictions, zero_division=0)),
        # насколько хорошо модель одновременно предсказывает единицы и не пропускает их.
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
        # Обучаем текущую модель.
        model.fit(x, y)

        # Получаем классы 0 или 1 для расчёта Accuracy,
        # Precision, Recall и F1.
        predictions = model.predict(test)

        # Получаем вероятности класса 1 для расчёта ROC-AUC.
        # Вероятность класса 0 не нужна, так как P(0) = 1 - P(1).
        probabilities = model.predict_proba(test)[:, 1]
        # Вычисляем метрики качества модели.
        metrics = classification_metrics(
            data.test_target,
            predictions,
            probabilities
        )

        results.append(metrics)
    return BaselineComparisonResult(*results)
