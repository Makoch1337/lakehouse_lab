# lakehouse_lab
# Лабораторная 3
- **Данные**: [US Flight Delays 2018–2024](https://www.kaggle.com/code/peymanradmanesh/flight-delay-analysis-2018-2024).
- **Хранилище**: MinIO (S3), бакеты `lakehouse` и `mlflow-artifacts`.
- **Обработка**: Polars lazy (+ scan_delta), Delta Lake (версионирование, MERGE, партиции, Z‑ORDER).
- **ML**: сравнение моделей регрессии и классификации, feature importance, логирование в MLflow.

## Запуск

### 1. Подготовка
- Поместить файл `flight_data_2018_2024.csv` в папку `data/`.

### 2. Забилдить и поднять сервисы
```
docker compose build
docker compose up -d
```

### 3. Выполнить слои пайпа
```
docker compose run --rm app -m src.bronze   # загрузка CSV в Delta 
docker compose run --rm app -m src.silver   # очистка, обогащение, партиции, MERGE
docker compose run --rm app -m src.gold     # аналитическая и ML-витрины
docker compose run --rm app -m src.ml_test  
docker compose run --rm app -m src.ml_train 
docker compose run --rm app -m src.ml_final 
```
