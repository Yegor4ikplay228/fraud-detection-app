# ruff: noqa: E402
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.config import DEFAULT_RANDOM_STATE, DEFAULT_TARGET, EXPORT_DIR
from app.data.loaders import DatasetLoader
from app.data.profiling import DatasetProfiler
from app.data.target_detection import detect_target_column
from app.data.validators import DatasetValidator
from app.ml.factory import ModelFactory
from app.scoring.risk import RiskWeights
from app.services.experiment_service import ExperimentService
from app.services.prediction_service import PredictionService
from app.ui.visualization import (
    adaptive_weight_profile,
    confusion_matrix_table,
    metrics_table,
    misclassification_table,
    overfit_summary,
    roc_curve_table,
    prediction_test_set_view,
)

st.set_page_config(page_title="Fraud Detection App", layout="wide")
st.title("Інтелектуальний додаток для виявлення шахрайських транзакцій")

uploaded_file = st.file_uploader(
    "Завантажте CSV/XLSX-файл із транзакціями",
    type=["csv", "xlsx", "xls"],
)

with st.sidebar:
    st.header("Параметри")
    st.caption("Цільову ознаку можна обрати після завантаження файлу.")
    algorithm = st.selectbox("Класифікатор", ModelFactory.ALGORITHMS, index=1)
    threshold = st.slider("Поріг рішення", 0.05, 0.95, 0.5, 0.05)
    test_size = st.slider("Частка тестової вибірки", 0.2, 0.5, 0.3, 0.05)
    random_state = st.number_input("random_state", value=DEFAULT_RANDOM_STATE, step=1)
    adaptive_weights = st.checkbox("Адаптивно визначати ваги ризику", value=True)

    weights = None
    if not adaptive_weights:
        st.subheader("Ручні ваги ризику")
        w_ml = st.slider("Модельний", 0.0, 1.0, 0.55, 0.05)
        w_t = st.slider("Транзакційний", 0.0, 1.0, 0.20, 0.05)
        w_b = st.slider("Поведінковий", 0.0, 1.0, 0.10, 0.05)
        w_c = st.slider("Контекстний", 0.0, 1.0, 0.10, 0.05)
        w_n = st.slider("Мережевий", 0.0, 1.0, 0.05, 0.05)
        weights = RiskWeights(w_ml, w_t, w_b, w_c, w_n)

if uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    frame = DatasetLoader().load(tmp_path)
    detected_target = detect_target_column(frame) or DEFAULT_TARGET
    columns = [str(column) for column in frame.columns]

    st.subheader("Вибір цільової ознаки")
    if detected_target in columns:
        default_index = columns.index(detected_target)
        st.info(f"Автоматично запропоновано цільову ознаку: {detected_target}")
    else:
        default_index = 0
        st.warning(
            "Цільову ознаку не вдалося визначити автоматично. "
            "Оберіть колонку з бінарною міткою 0/1 вручну. "
            "Для Kaggle Credit Card Fraud Detection зазвичай треба обрати колонку 'Class'."
        )

    target_column = st.selectbox("Цільова ознака", columns, index=default_index)

    validation = DatasetValidator().validate(frame, target_column)
    profile = DatasetProfiler().profile(frame)

    st.subheader("Профіль набору даних")
    st.json(profile)

    if validation.errors:
        for error in validation.errors:
            st.error(error)
    if validation.warnings:
        for warning in validation.warnings:
            st.warning(warning)

    st.subheader("Перші рядки набору даних")
    st.dataframe(frame.head())

    if validation.is_valid and st.button("Навчити модель і виконати класифікацію"):
        try:
            if weights is not None:
                weights.validate()

            model, metrics = ExperimentService().train_model(
                frame, target_column, algorithm, test_size, int(random_state)
            )
            test_frame = metrics.pop("test_frame")

            results = PredictionService().run_prediction(
                model, test_frame, target_column, threshold, weights
            )

            st.subheader("Метрики якості на тестовій вибірці")
            table = metrics_table(metrics)
            metric_columns = st.columns(len(table))
            for column, (_, row) in zip(metric_columns, table.iterrows(), strict=False):
                column.metric(row["metric"], f"{row['value']:.3f}")

            st.caption(
                "Метрики розраховано тільки на hold-out тестовій вибірці. "
                "Навчальна частина не використовується для підсумкової оцінки якості."
            )

            if metrics.get("accuracy") == 1.0 or metrics.get("f1") == 1.0:
                st.warning(
                    "Отримано ідеальне значення однієї з метрик. Для малих або синтетичних наборів "
                    "це може означати занадто простий тестовий приклад або ризик перенавчання. "
                    "Перевірте розмір тестової вибірки, матрицю помилок і різницю train/test."
                )

            left, right = st.columns(2)
            with left:
                st.caption("Матриця помилок")
                st.dataframe(confusion_matrix_table(metrics))
            with right:
                st.caption("Ознаки можливого перенавчання")
                st.dataframe(overfit_summary(metrics))

            roc_table = roc_curve_table(metrics)
            if not roc_table.empty:
                st.caption("ROC-крива на тестовій вибірці")
                st.line_chart(roc_table, x="false_positive_rate", y="true_positive_rate")
            else:
                st.info("ROC-крива недоступна: тестова вибірка містить лише один клас.")

            st.subheader("Тестова вибірка: істинні та прогнозовані позначки")
            st.caption(
                "Таблиця показує саме тестові рядки, їхні істинні мітки, прогноз системи, "
                "модельну ймовірність і підсумковий ризик."
            )
            st.dataframe(prediction_test_set_view(results))

            errors = misclassification_table(results)
            if not errors.empty:
                st.subheader("Помилково класифіковані рядки тестової вибірки")
                st.dataframe(errors)
            else:
                st.info("На тестовій вибірці помилково класифікованих рядків не виявлено.")

            st.subheader("Адаптивно визначені ваги ризику")
            st.dataframe(adaptive_weight_profile(results))

            export_path = EXPORT_DIR / "prediction_results_test_set.csv"
            PredictionService().export_results(results, export_path)
            st.success(f"Результати тестової вибірки експортовано: {export_path}")
        except Exception as exc:
            st.error(str(exc))
else:
    st.info(
        "Завантажте файл з транзакціями. "
        "Для вбудованого прикладу використайте data/samples/sample_transactions.csv. "
        "Для Kaggle Credit Card Fraud Detection цільова колонка має назву Class."
    )
