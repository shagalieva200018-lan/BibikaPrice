import streamlit as st
import json
from names import russian
import joblib
import pandas as pd

st.set_page_config(
    page_title="БибикаПрайс",
    page_icon="🚗",
    layout="wide"
)

left, right = st.columns([1.2, 1], vertical_alignment="center")
with left:
    st.html("""
        <div style="font-size:clamp(32px,5vw,72px); font-weight:800; line-height:1.1">
            БибикаПрайс
        </div>

        <div style="font-size:26px; font-weight:700; margin-top:12px">
            Оценка стоимости автомобиля
        </div>

        <div>Архивные цены в долларах США 1990–2017</div>
    """)
with right:
    st.image("car.png", width="stretch")
st.html("""
<style>

.stTextInput div:has(> input),
.stSelectbox div:has(> input) {
    background-color: #FFF3DC;
}

.stTextInput input,
.stSelectbox input,
.stSelectbox button {
    color: #800020;
    font-weight: 600;
}

.stSelectbox svg {
    fill: #800020;
}
.stButton button {
    background-color: #FFF3DC;
    color: #800020;
    min-height: 54px;
    border-radius: 12px;
}

.stButton button p {
    font-size: 22px;
    font-weight: 700;
}

.stButton button:hover {
    background-color: #FFE2B8;
    color: #800020;
}
</style>
""")
with open("metadata.json", encoding="utf-8") as file:
    info = json.load(file)
with open("rules.json", encoding="utf-8") as file:
    rules = json.load(file)

brands = info["choices"]["Make"]
col1, col2, col3 = st.columns(3)
with col1:
    make = st.selectbox("Марка", brands, index=brands.index("BMW"))
brand = rules[make]
example = brand["default"]

hp_range = brand["hp_range"]
min_hp, max_hp = hp_range or info["limits"]["Engine HP"]

with col2:
    year = st.text_input(
        "Год выпуска",
        str(example["Year"]),
        key=f"year_{make}"
    )

with col3:
    start_hp = example["Engine HP"]

    hp = st.text_input(
        "Мощность, л. с.",
        "" if start_hp is None else str(start_hp),
        key=f"hp_{make}"
    )

def select_field(key):
    label = info["labels"][key]
    options = info["choices"][key]

    return st.selectbox(
        label,
        options,
        index=options.index(example[key]),
        format_func=russian,
        key=f"{key}_{make}"
    )

col1, col2, col3 = st.columns(3)
with col1:
    body = select_field("Vehicle Style")

with col2:
    fuel = select_field("Engine Fuel Type")

with col3:
    gearbox = select_field("Transmission Type")

col1, col2, col3, col4 = st.columns(4)

with col1:
    drive = select_field("Driven_Wheels")

with col2:
    size = select_field("Vehicle Size")

with col3:
    cylinders = select_field("Engine Cylinders")

with col4:
    doors = select_field("Number of Doors")
@st.cache_resource
def load_model():
    return joblib.load("intelligent_syst.joblib")
calculate = st.button("Рассчитать цену →", width="stretch")
if calculate:
    if not year.strip() or not hp.strip():
        st.error("Заполни год выпуска и мощность.")
        st.stop()
    try:
        year_num = int(year)
        hp_num = int(hp)
    except ValueError:
        st.error("Год и мощность нужно вводить целыми числами.")
        st.stop()
    if not 1990 <= year_num <= 2017:
        st.error("Укажи год от 1990 до 2017.")
        st.stop()
    if hp_num <= 0:
        st.error("Мощность должна быть больше нуля.")
        st.stop()
    if (fuel == "electric") != (cylinders == 0):
        st.error("Проверь количество цилиндров и тип топлива.")
        st.stop()
    car = {
        "Year": year_num,
        "Engine HP": hp_num,
        "Engine Cylinders": cylinders,
        "Number of Doors": doors,
        "Engine Fuel Type": fuel,
        "Transmission Type": gearbox,
        "Driven_Wheels": drive,
        "Vehicle Size": size,
        "Vehicle Style": body,
        "Make": make
    }
    row = pd.DataFrame([car], columns=info["features"])
    model = load_model()
    price = model.predict(row)[0]
    st.metric(
        "Прогноз архивной цены",
        f"{price:,.0f} USD".replace(",", " ")
    )
    st.write(
        f"{make} | {year_num} г. | {hp_num} л. с. | {russian(body)}"
    )
    unusual = (
        hp_range is None
        or not min_hp <= hp_num <= max_hp
        or year_num not in brand["years"]
        or any(
            car[key] not in values
            for key, values in brand["choices"].items()
        )
    )
    if "combinations" in brand:
        combination = [
            body, fuel, gearbox, drive,
            size, cylinders, doors
        ]

        if combination not in brand["combinations"]:
            unusual = True

    if unusual:
        st.warning("Прогноз может быть неточным.")
    import shap
    preprocessor = model[0]
    explainer = shap.TreeExplainer(model[-1])

    num_names = preprocessor.transformers_[0][2]
    cat_names = preprocessor.transformers_[1][2]
    encoder = preprocessor.named_transformers_["cat"][-1]

    owners = list(num_names)

    for col, categories in zip(cat_names, encoder.categories_):
        owners.extend([col] * len(categories))

    transformed = preprocessor.transform(row)
    values = explainer.shap_values(transformed)

    parts = pd.Series(values.ravel(), index=owners)
    parts = parts.groupby(level=0).sum()

    top = parts.sort_values(key=abs, ascending=False).head(5)

    with st.expander("Что повлияло на стоимость?"):
        rows = []

        for key, value in top.items():
            arrow = "↑" if value > 0 else "↓" if value < 0 else "—"
            amount = f"{abs(value):,.0f}".replace(",", " ")

            rows.append({
                "Характеристика": info["labels"][key],
                "Влияние": f"{arrow} {amount} USD"
            })

        st.table(
            pd.DataFrame(rows),
            hide_index=True,
            border="horizontal"
        )