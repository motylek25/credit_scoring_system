# Credit Scoring — Default of Credit Card Clients

Пет‑проект: предсказание дефолта по данным клиентов кредитных карт (UCI/Kaggle). Один ноутбук — полный цикл: EDA → обучение нескольких моделей → выбор лучшей → сохранение → инференс.

## Что делает
- Готовит данные (учитывает вариант таргета `dpnm` → переименует в `default`)
- EDA: баланс классов, корреляции, графики
- Обучает 3 модели: Logistic Regression, HistGradientBoosting, MLP (TensorFlow/Keras)
- Считает метрики: ROC-AUC, PR-AUC, F1; строит ROC/PR, confusion matrix
- Выбирает лучшую модель по валидации, подбирает порог по F1
- Сохраняет лучшую модель и порог, есть удобная функция инференса

## Технологии
- Python, pandas, numpy
- scikit-learn (LogReg, HistGradientBoosting)
- TensorFlow/Keras (простой MLP)
- Matplotlib, Seaborn (+ опционально Plotly)

## Что получил
На типичном запуске (стратифицированный train/val/test, seed=42):
- Лучшая модель: HistGradientBoosting
- Тестовые метрики: ROC-AUC ≈ 0.82, PR-AUC ≈ 0.42, F1 ≈ 0.48
Метрики могут отличаться из‑за версий/сидов.

## Как запустить
1) Установка окружения
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt