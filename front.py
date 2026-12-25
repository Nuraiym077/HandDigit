import streamlit as st
import requests
from PIL import Image

st.title("Hand Digit Classifier")
st.write("Загрузите изображение")

uploaded_file = st.file_uploader("Выберите изображение:", type=["png", "jpg", "jpeg"])
API_URL = "http://127.0.0.1:8000/predict/"

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Загрузите изображение")

    uploaded_file.seek(0)
    file_ret = {"file": [uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type]}
    response = requests.post(API_URL, files=file_ret)

    if response.status_code == 200:
        data = response.json()
        st.success(data)
    else:
        st.error(response.json())


