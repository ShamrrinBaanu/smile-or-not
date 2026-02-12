import streamlit as st
import numpy as np
import joblib 
from sklearn.preprocessing import StandardScaler
from PIL import Image
@st.cache_resource
def load_model():
    model=joblib.load("my_model.pkl")
    scalar=joblib.load("my_scalar.pkl")
    return model,scalar
model,scalar=load_model()
def preprocess_image(image):
    image=image.resize((64,64))
    image=image.convert('L')
    image=np.array(image).flatten().reshape(1,-1)
    image=scalar.transform(image)
    return image
st.title("Smile Stalker-Detect Smiles in Images")
uploaded_file=st.file_uploader("Upload an Image",type=["jpg","png","jpeg"])
if uploaded_file is not None:
    img=Image.open(uploaded_file)
    st.image(img,caption="Uploaded Image")
    processed_img=preprocess_image(img)
    prediction_proba=model.predict_proba(processed_img)[0][1]
    prediction=model.predict(processed_img)
    smile_score=int(prediction_proba*100)
    st.slider("Smile Score",0,100,smile_score,disabled=True)
    if prediction[0]==1:
        st.success(f"Smiling(Confident:{smile_score}%)")
    else:
        st.warning(f"Not Smiling(Confident:{smile_score}%)")