import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Предсказание цены автомобиля", page_icon="🎯", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent / "DataModel.pkl"


@st.cache_resource
def load_model():
    """Загружаем модель через pickle"""

    with open(MODEL_PATH, 'rb') as f:
        data_model = pickle.load(f)

    cat_features = data_model['model']['preprocessing_']['cat'].feature_names_in_
    num_features = data_model['model']['preprocessing_']['num'].feature_names_in_
    train_means_dict = data_model['train_means']
    model = data_model['model']
    return model,cat_features,num_features,train_means_dict


def prepare_features(df, cat_features,num_features,train_means):
    """Приводим данные к формату обучения модели."""
    df_proc = df.copy()
    # Обрабатываем колонки также как и в ноутбуке для обучения моделей
    features = np.append(num_features,cat_features)
    df_proc = df_proc[features]
    for key,val in train_means.items():
        df_proc[key] = df_proc[key].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype('Float32')
        df_proc[key]=df_proc[key].fillna(val)
    for col in cat_features:
        df_proc[col] = df_proc[col].astype('object')
    for col in num_features:
        df_proc[col] = df_proc[col].astype(float)  
    df_proc['name'] = df_proc['name'].apply(lambda x: x.split()[0])
    return df_proc[features]


# Загружаем модель
try:
    MODEL, CAT_FEATURES, NUM_FEATURES,TRAIN_MEANS = load_model()
except Exception as e:
    st.error(f"❌ Ошибка загрузки модели: {e}")
    st.stop()


# --- Основной интерфейс ---
st.title("Предсказание цены 🚗")

# Загрузка CSV файла
uploaded_file = st.file_uploader("Загрузите CSV файл", type=["csv"])
upload_link = st.text_input("Или вставьте ссылку для скачивания csv файла")

if uploaded_file is None and upload_link == "":
    st.info("👈 Загрузите CSV файл или вставьте ссылку для начала работы")
    st.stop()

# Загружаем данные и визуализируем базовые графики EDA
if uploaded_file:
    df = pd.read_csv(uploaded_file)
elif upload_link:
    try:
        df = pd.read_csv(upload_link)
    except:
        st.error('Ошибка загрузки через ссылку!')
        st.stop()
try:
    preproc_df = prepare_features(df,CAT_FEATURES,NUM_FEATURES,TRAIN_MEANS)
    predictions = MODEL.predict(preproc_df)
except Exception as e:
    st.error(f'Ошибка при обработке данных {e}')

st.subheader("📈 Визуализации основных EDA графиков")
pair_plot = sns.pairplot(data=preproc_df)
pair_plot.fig.suptitle("Pair Plot for downloaded data", 
                      y=1.02,
                      fontsize=16,
                      fontweight='bold')
st.pyplot(pair_plot.fig)

st.write('Теперь посмотрим на тепловую карту корреляций признаков')
fig, ax = plt.subplots(figsize=(10, 8))
heatmap = sns.heatmap(preproc_df.corr(numeric_only=True),annot=True,cmap = 'Blues',ax=ax)
plt.title("HeatMap of Pearson's feature correlations",fontsize = 16,fontweight='bold')
st.pyplot(fig)

st.subheader("Предсказания цен на загруженном датасете")
df_download = df.copy()
df_download['selling_price'] = predictions
csv = df_download.to_csv(index = False)
st.download_button(label = 'Скачать предсказания с исходным датасетом в формате csv',data = csv,file_name = 'Cars_with_prices.csv')

# Отобразим гистограмму получившихся предсказанных цен на машины
# Слайдер чтобы подбирать адеватно выглядящее количество бинов
nbins = st.slider(
    "Количество бинов:",
    min_value=5,
    max_value=100,
    value=20,  # значение по умолчанию
    step=5,
    help="Регулируйте количество интервалов на гистограмме"
)
fig2 = px.histogram(
    predictions,
    nbins=nbins,
    title=f'Распределение цен на машины'
)
fig2.update_layout(
    xaxis_title="Цена продажи автомобиля",
    yaxis_title="Количество"
)
st.plotly_chart(fig2,use_container_width = True)




# pred_counts = df['prediction'].value_counts().sort_index()
# fig1 = px.pie(
#     values=pred_counts.values,
#     names=['Останется' if idx == 0 else 'Уйдет' for idx in pred_counts.index],
#     title="Распределение предсказаний"
# )
# st.plotly_chart(fig1, use_container_width=True)

# fig2 = px.histogram(df, x='prob_leave', nbins=30, title="Распределение вероятностей оттока")
# st.plotly_chart(fig2, use_container_width=True)

# if 'internationalplan' in df.columns:
#     plan_df = df.groupby('internationalplan')['prob_leave'].mean().reset_index()
#     fig3 = px.bar(plan_df, x='internationalplan', y='prob_leave', 
#                   title="Средняя вероятность оттока по планам")
#     st.plotly_chart(fig3, use_container_width=True)


# # --- Форма для предсказания ---
# st.subheader("🔮 Сделать предсказание для нового клиента")

# with st.form("prediction_form"):
#     col_left, col_right = st.columns(2)
#     input_data = {}
    
#     with col_left:
#         st.write("**Категориальные:**")
#         for col in FEATURE_NAMES:
#             if df[col].dtype in ('object', 'bool'):
#                 unique_vals = sorted(df[col].astype(str).unique().tolist())
#                 input_data[col] = st.selectbox(col, unique_vals, key=f"cat_{col}")
    
#     with col_right:
#         st.write("**Числовые:**")
#         for col in FEATURE_NAMES:
#             if df[col].dtype not in ('object', 'bool'):
#                 val = float(df[col].median())
#                 input_data[col] = st.number_input(col, value=val, key=f"num_{col}")

#     submitted = st.form_submit_button("Предсказать", use_container_width=True)

# if submitted:
#     try:
#         input_df = pd.DataFrame([input_data])
#         prepared_input = prepare_features(input_df, FEATURE_NAMES)
#         prob = MODEL.predict_proba(prepared_input)[0][1]
#         pred = int(prob >= 0.5)

#         st.success(f"**Результат:** {'Уйдет' if pred else 'Останется'} | **Вероятность оттока:** {prob:.1%}")
#         st.progress(prob, text=f"Вероятность оттока: {prob:.1%}")
#     except Exception as e:
#         st.error(f"❌ Ошибка при предсказании: {e}")
