import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
import pandas as pd

# --- Load model and labels ---
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("fashion_mnist_cnn.h5")
    labels = np.load("class_names.npy", allow_pickle=True)
    return model, labels

model, CLASS_NAMES = load_model_and_labels()

# --- Page setup ---
st.set_page_config(
    page_title="Fashion-MNIST Classifier",
    page_icon="🧥",
    layout="centered"
)

# --- Title and description ---
st.title("👗 Fashion-MNIST Image Classifier")
st.header("BiOn AI LRCA Group 7")
st.markdown("""
            - Labiq Al Hanif (2802650393)
            - Retno Wiji Astutik (2802538984)
            - Suwandy (2802652474)
            - Vian Azis Tio Riawnto (2802548934)
            """)

st.write(
    """
    Aplikasi web berbasis **Convolutional Neural Network (CNN)** terhadap dataset 
    [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)
    untuk pengenalan citra pakaian, sepatu, dan tas.

    🧠 Model dilatih menggunakan TensorFlow dan Keras, kemudian dideploy pada Streamlit.
    
    **Cara Pemakaian:**
    1. Upload gambar pakaian (bebas ukuran dan warna).
    2. Gambar akan dikonversi menjadi 28×28 grayscale, agar sesuai dengan dataset training.
    3. Aplikasi akan memprediksi kategori fashion dan menampilkan skor confidence.
    """
)

st.divider()

# --- File upload section ---
uploaded = st.file_uploader("📸 Upload an image", type=["png", "jpg", "jpeg"])

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess uploaded image to match training input format."""
    img = image.convert("L")  # grayscale
    img = ImageOps.fit(img, (28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(img).astype("float32") / 255.0

    # Heuristic inversion (Fashion-MNIST expects dark clothes on light background)
    if arr.mean() < 0.5:
        arr = 1.0 - arr

    arr = np.expand_dims(arr, axis=(0, -1))  # shape (1, 28, 28, 1)
    return arr

if uploaded is not None:
    st.subheader("🖼️ Original Image")
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_column_width=True)

    # Preprocess and predict
    input_arr = preprocess_image(image)
    preds = model.predict(input_arr)
    top_indices = preds[0].argsort()[::-1][:3]

    # --- Display results ---
    st.divider()
    st.subheader("🔍 Prediction Results")

    st.write(f"**Top Prediction: {CLASS_NAMES[top_indices[0]]}**")
    st.write("**Confidence:** {:.2f}%".format(preds[0][top_indices[0]] * 100))

    # Probability chart
    df = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Probability": preds[0]
    }).sort_values("Probability", ascending=False)
    st.bar_chart(df.set_index("Class"))

else:
    st.info("👆 Please upload an image to get started.")
