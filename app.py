from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from preprocessing import prepare_features, RAW_COLUMNS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car Price Predictor', page_icon='🚗', layout='wide')

@st.cache_resource
def load_model():
    with (ROOT / 'model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'cars_train.csv')

st.title('🚗 Оценка стоимости автомобиля')
st.caption('Линейная регрессия с L1-регуляризацией • учебный проект')
page = st.sidebar.radio('Раздел', ['EDA', 'Предсказание', 'Коэффициенты модели'])

if page == 'EDA':
    st.header('Исследование данных')
    try:
        df = load_data()
    except (OSError, ValueError) as exc:
        st.error(f'Не удалось загрузить cars_train.csv: {exc}')
        st.stop()
    df = df.drop_duplicates(subset=df.columns.drop('selling_price')).copy()
    df['brand'] = df['name'].str.split().str[0]
    c1, c2, c3 = st.columns(3)
    c1.metric('Автомобилей', f'{len(df):,}')
    c2.metric('Медианная цена', f'{df.selling_price.median():,.0f}')
    c3.metric('Марок (первое слово)', df.brand.nunique())
    left, right = st.columns(2)
    with left:
        st.subheader('Распределение цен')
        fig, ax = plt.subplots(figsize=(6, 4))
        log = st.checkbox('Логарифм цены', value=True)
        prices = df.selling_price.dropna()
        ax.hist(np.log(prices[prices > 0]) if log else prices, bins=40)
        ax.set(xlabel='ln(цена)' if log else 'Цена', ylabel='Количество')
        st.pyplot(fig); plt.close(fig)
    with right:
        st.subheader('Цена и год выпуска')
        fig, ax = plt.subplots(figsize=(6, 4))
        med = df.groupby('year').selling_price.median()
        ax.plot(med.index, med.values, marker='o')
        ax.set(xlabel='Год выпуска', ylabel='Медианная цена')
        st.pyplot(fig); plt.close(fig)
    st.subheader('Разброс цен по маркам')
    brands = df.brand.value_counts().head(10).index.tolist()
    selected = st.multiselect('Выберите марки', df.brand.dropna().sort_values().unique().tolist(), default=brands)
    if selected:
        fig, ax = plt.subplots(figsize=(11, max(4, len(selected)*0.45)))
        groups = [df.loc[df.brand == b, 'selling_price'].dropna() for b in selected]
        ax.boxplot(groups, vert=False)
        ax.set_yticks(range(1, len(selected)+1), selected)
        ax.set_xlabel('Цена')
        if all((g > 0).all() for g in groups):
            ax.set_xscale('log')
        st.pyplot(fig); plt.close(fig)
        st.caption('Ящик — центральные 50% наблюдений; ось цены логарифмическая, если все цены положительны.')
    st.subheader('Связь пробега и цены')
    fig, ax = plt.subplots(figsize=(10, 4))
    valid = df[(df.km_driven >= 0) & (df.selling_price > 0)]
    ax.scatter(np.log1p(valid.km_driven), np.log(valid.selling_price), alpha=.2, s=12)
    ax.set(xlabel='ln(1 + пробег)', ylabel='ln(цена)')
    st.pyplot(fig); plt.close(fig)

elif page == 'Предсказание':
    st.header('Предсказание стоимости по CSV')
    st.write('Загрузите CSV с исходными характеристиками. Столбец selling_price не нужен и игнорируется. Единицы измерения — как в обучающих данных.')
    example = pd.DataFrame([{'name':'Maruti Swift Dzire VDI','year':2015,'km_driven':75000,'fuel':'Diesel','seller_type':'Individual','transmission':'Manual','owner':'First Owner','mileage':'23.4 kmpl','engine':'1248 CC','max_power':'74 bhp','torque':'190Nm@ 2000rpm','seats':5}], columns=RAW_COLUMNS)
    st.download_button('Скачать пример CSV', example.to_csv(index=False).encode('utf-8'), 'example.csv', 'text/csv')
    uploaded = st.file_uploader('CSV-файл', type=['csv'])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            if raw.empty:
                raise ValueError('CSV не содержит объектов.')
            st.dataframe(raw.head(10))
            if st.button('Предсказать стоимость', type='primary'):
                model = load_model()
                X = prepare_features(raw, model.feature_names_in_)
                pred = np.exp(model.predict(X))
                if not np.isfinite(pred).all():
                    raise ValueError('Получены неконечные прогнозы. Проверьте входные данные.')
                result = raw.copy()
                result['predicted_price'] = pred.round(2)
                st.success(f'Готово: {len(result)} прогнозов')
                st.dataframe(result)
                st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
        except Exception as exc:
            st.error(f'Не удалось выполнить обработку: {exc}')

else:
    st.header('Коэффициенты модели')
    try:
        model = load_model()
        names = model.named_steps['prep'].get_feature_names_out()
        weights = model.named_steps['model'].coef_
        table = pd.DataFrame({'feature': names, 'coefficient': weights})
        table['abs'] = table.coefficient.abs()
        table = table.sort_values('abs', ascending=False)
        st.write('Коэффициенты описывают изменение логарифма цены. Числовые признаки стандартизированы, OHE-признаки — нет, поэтому сравнение модулей не является строгой оценкой важности.')
        top = st.slider('Количество признаков', 1, len(table), min(20, len(table)))
        shown = table.head(top).sort_values('coefficient')
        fig, ax = plt.subplots(figsize=(10, max(4, top * .35)))
        ax.barh(shown.feature, shown.coefficient)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Коэффициент Lasso')
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.dataframe(table.drop(columns='abs'))
    except Exception as exc:
        st.error(f'Не удалось загрузить коэффициенты: {exc}')
