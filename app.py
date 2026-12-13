import json
import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (APP_DIR / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return json.loads((APP_DIR / "eda.json").read_text(encoding="utf-8"))


def prediction_form(artifact, categories):
    def category(label, column, default):
        options = categories[column]
        return st.selectbox(label, options, index=options.index(default))

    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", min_value=1900, value=2018)
            km_driven = st.number_input("Пробег, км", min_value=0, value=60_000)
            mileage = st.number_input("Расстояние на единицу топлива", min_value=0.0, value=20.0)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1197)
            max_power = st.number_input("Мощность, bhp", min_value=0.0, value=83.0)
        with right:
            fuel = category("Топливо", "fuel", "Petrol")
            seller_type = category("Тип продавца", "seller_type", "Individual")
            transmission = category("Коробка передач", "transmission", "Manual")
            owner = category("Владение", "owner", "First Owner")
            seats = category("Число мест", "seats", 5)
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame([{
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
        }])
        features = car[artifact["features"]]
        price = artifact["model"].predict(features)[0]
        if price <= 0:
            st.warning("Для этих параметров модель вернула неположительную цену. Проверьте данные.")
        else:
            st.metric("Прогноз цены продажи", f"{price:,.0f}".replace(",", " "))


def show_eda(eda):
    st.caption(f"{eda['size']:,} автомобилей в тренировочной выборке.".replace(",", " "))

    st.subheader("Распределение цен")
    prices = pd.DataFrame(eda["prices"])
    chart = alt.Chart(prices).mark_bar().encode(
        x=alt.X("interval:N", title="Цена продажи", sort=prices["interval"].tolist()),
        y=alt.Y("count:Q", title="Число автомобилей"),
        tooltip=[alt.Tooltip("interval:N", title="Цена"), alt.Tooltip("count:Q", title="Автомобили")],
    )
    st.altair_chart(chart)

    st.subheader("Медианная цена по году выпуска")
    years = pd.DataFrame(eda["years"])
    chart = alt.Chart(years).mark_line(point=True).encode(
        x=alt.X("year:O", title="Год выпуска"),
        y=alt.Y("median:Q", title="Медианная цена"),
        tooltip=[
            alt.Tooltip("year:O", title="Год"),
            alt.Tooltip("median:Q", title="Медиана", format=",.0f"),
            alt.Tooltip("count:Q", title="Число машин"),
        ],
    )
    st.altair_chart(chart)


def show_weights(transformer, ridge):
    names = [name.split("__", 1)[1] for name in transformer.get_feature_names_out()]
    weights = pd.DataFrame({"feature": names, "weight": ridge.coef_})
    order = weights["weight"].abs().sort_values(ascending=False).index
    chart = alt.Chart(weights).mark_bar().encode(
        x=alt.X("weight:Q", title="Коэффициент"),
        y=alt.Y("feature:N", title="Признак", sort=weights.loc[order, "feature"].tolist()),
        color=alt.condition(alt.datum.weight >= 0, alt.value("#16796a"), alt.value("#bd5936")),
        tooltip=[
            alt.Tooltip("feature:N", title="Признак"),
            alt.Tooltip("weight:Q", title="Коэффициент", format=",.0f"),
        ],
    )
    st.altair_chart(chart)
    st.caption(
        "Для числового признака вес показывает изменение прогноза при росте на одно стандартное "
        "отклонение. Для категории OneHot вес показывает отличие от базовой категории. "
        "Остальные признаки считаются фиксированными."
    )


st.set_page_config(page_title="Цена автомобиля")
st.title("Цена автомобиля")

artifact = load_model()
model = artifact["model"]
transformer = model.named_steps["columntransformer"]
encoder = transformer.named_transformers_["onehotencoder"]
categories = dict(zip(encoder.feature_names_in_, (values.tolist() for values in encoder.categories_)))

prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты Ridge"])
with prediction_tab:
    prediction_form(artifact, categories)
with eda_tab:
    show_eda(load_eda())
with weights_tab:
    show_weights(transformer, model.named_steps["ridge"])
