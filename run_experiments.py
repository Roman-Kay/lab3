"""Запуск: python run_experiments.py из любого каталога."""
from pathlib import Path
from dataclasses import asdict
import json
import platform
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from grader_contracts.linear_models import RegressionInput, ClassificationInput
from linear_models import train_linear_regression, train_logistic_classifier, compare_classical_models, classification_metrics

ROOT = Path(__file__).resolve().parent


def prepare(frame, target, stratify=False):
    y = frame[target].to_numpy()
    # берем все кроме target
    x = frame.drop(columns=target).to_numpy(dtype=float)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y if stratify else None)
    
    scaler = StandardScaler()
    # fit_transform вычелисть по формуле (знач - среднее стобца) / стандратное отклоенение fit еще вычеляет и запомниает отклоенения каждого столбца поэтому поэтому мы в transform используем уже запомненные числа
    return scaler.fit_transform(x_train), y_train, scaler.transform(x_test), y_test


def main():
    students = pd.read_csv(ROOT / 'Student_Performance.csv')
    students['Extracurricular Activities'] = students['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    credit = pd.read_csv(ROOT / 'german.csv', sep=';')
    # * распоковка в отедльные аргементы
    reg_data = RegressionInput(*prepare(students, 'Performance Index'))
    cls_data = ClassificationInput(*prepare(credit, 'Creditability', True))
    reg = train_linear_regression(reg_data)
    cls = train_logistic_classifier(cls_data)
    baselines = compare_classical_models(cls_data)
    # качесвто наей
    own = classification_metrics(cls_data.test_target, cls.predictions, cls.probabilities)
    results = {'linear_regression': {'test_mse': float(mean_squared_error(reg_data.test_target, reg.predictions))},
               'classification': {'own_logistic': asdict(own), **asdict(baselines)}}
    (ROOT / 'experiment_results.json').write_text(json.dumps(results, indent=2) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, history, title in zip(axes, [reg.loss_history, cls.loss_history], ['Linear regression: train MSE', 'Logistic regression: train BCE']):
        # Строим график изменения ошибки при обучении.
        # По оси X — номера эпох от 1 до количества эпох.
        # По оси Y — значения ошибки, сохранённые в history.
        ax.plot(np.arange(1, len(history) + 1), history)
        ax.set(xlabel='Epoch', ylabel='Loss', title=title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / 'loss_curves.png', dpi=150)
    plt.close(fig)
    rows = '\n'.join('| ' + name + ' | ' + ' | '.join(f'{v:.6f}' for v in metrics.values()) + ' |' for name, metrics in results['classification'].items())
    experiments = []
    for lr, epochs in [(0.01, 1000), (0.1, 100), (0.1, 1000), (0.1, 3000)]:
        trial = train_logistic_classifier(ClassificationInput(cls_data.train_features, cls_data.train_target, cls_data.test_features, cls_data.test_target, lr, epochs))
        metric = classification_metrics(cls_data.test_target, trial.predictions, trial.probabilities)
        experiments.append(f'| {lr} | {epochs} | {trial.loss_history[-1]:.6f} | {metric.roc_auc:.6f} | {metric.f1:.6f} |')
    report = f'''# Отчёт: лабораторная №3

## Данные и подготовка

Student_Performance.csv: {len(students)} строк, {students.shape[1]-1} признаков;
цель — Performance Index. Extracurricular Activities: Yes → 1, No → 0.
german.csv: {len(credit)} строк, {credit.shape[1]-1} признаков; цель — Creditability,
положительный класс — 1. Разделитель german.csv — точка с запятой.
Пропуски: students — {int(students.isna().sum().sum())}, german — {int(credit.isna().sum().sum())}.

Разбиение train/test — 80/20, random_state=42; для классификации стратификация
по цели. Все признаки стандартизованы StandardScaler, обученным только на train.
Категории German Credit оставлены в исходной числовой кодировке; это упрощение
навязывает порядок категориям и может ухудшать линейную модель и расстояния KNN.

## Гипотезы и эксперименты

Линейная регрессия оптимизирует MSE полным градиентом, learning_rate=0.05,
800 эпох. Логистическая регрессия оптимизирует BCE, learning_rate=0.1,
1000 эпох, без регуляризации. Веса и смещение инициализированы нулями.
Сигмоида и BCE вычисляются через logaddexp для численной устойчивости.
Порог классификации — 0.5. ROC-AUC вычисляется по вероятностям.

Гипотеза: увеличение числа шагов снижает train BCE; качество на test может
меняться иначе. Дополнительные запуски собственной логистической модели:

| Learning rate | Эпохи | Train BCE | Test ROC-AUC | Test F1 |
| --- | --- | --- | --- | --- |
{chr(10).join(experiments)}

Это исследовательское сравнение на одном test, а не независимая оценка
подобранных гиперпараметров. Основные параметры зафиксированы заранее;
для полноценного подбора нужна отдельная validation-выборка или кросс-валидация.

## Метрики

Test MSE линейной регрессии: **{results['linear_regression']['test_mse']:.6f}**.
Train MSE после первой/последней эпохи: {reg.loss_history[0]:.6f} / {reg.loss_history[-1]:.6f}.
Train BCE после первой/последней эпохи: {cls.loss_history[0]:.6f} / {cls.loss_history[-1]:.6f}.

| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
{rows}

Все классификаторы используют один train/test и одинаковые признаки.
Sklearn LogisticRegression: C=1.0, max_iter=2000, random_state=42;
DecisionTreeClassifier: max_depth=5, random_state=42;
KNeighborsClassifier: n_neighbors=5. Остальные параметры — значения по умолчанию
зафиксированной версии sklearn.

![История обучения](loss_curves.png)

## Выводы

Собственная модель получает ROC-AUC {own.roc_auc:.6f} и F1 {own.f1:.6f}.
Разность ROC-AUC собственной модели и sklearn Logistic Regression:
{own.roc_auc-baselines.logistic_regression.roc_auc:+.6f}; дерева:
{own.roc_auc-baselines.decision_tree.roc_auc:+.6f}; KNN:
{own.roc_auc-baselines.knn.roc_auc:+.6f}.
Положительная разность означает преимущество собственной модели по ROC-AUC,
отрицательная — отставание. Аналогичные разности F1:
{own.f1-baselines.logistic_regression.f1:+.6f},
{own.f1-baselines.decision_tree.f1:+.6f}, {own.f1-baselines.knn.f1:+.6f}.

Логистическая модель задаёт линейную границу; дерево и KNN допускают нелинейные
зависимости. Возможные причины отличий — регуляризация sklearn, ограниченная
глубина дерева, чувствительность KNN к кодировке категорий и конечное число
шагов градиентного спуска. Этот эксперимент не изолирует их причинный вклад.
Оценка относится к одному разбиению, без доверительных интервалов.

## Воспроизводимость

Python {platform.python_version()}, NumPy {np.__version__}, Pandas {pd.__version__},
scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py
python -m unittest discover -s tests -v
```

Сценарий сохраняет experiment_results.json, loss_curves.png и этот REPORT.md
рядом с исходными файлами. Контракты grader_contracts не изменены.
'''
    (ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
