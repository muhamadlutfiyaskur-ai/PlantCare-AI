import streamlit as st
from PIL import Image, UnidentifiedImageError

from prediction import (
    CLASS_CONFIG,
    IMAGE_SIZE,
    load_model_bundle,
    predict_image,
)


DISEASE_INFO = {
    "Bacterial Leaf Blight": {
        "description": "Hawar daun bakteri adalah penyakit yang dapat menyebabkan daun padi menguning dan mengering.",
        "symptoms": [
            "Lesi kekuningan atau seperti basah yang biasanya bermula dari tepi atau ujung daun.",
            "Bagian daun yang sakit dapat meluas dan berubah menjadi cokelat.",
            "Pada serangan berat, daun dapat mengering.",
        ],
        "cause": "Bakteri Xanthomonas oryzae pv. oryzae; penyebaran dapat terbantu oleh air, cuaca basah, dan sisa tanaman terinfeksi.",
        "control": [
            "Gunakan benih sehat dan varietas tahan yang direkomendasikan untuk wilayah setempat.",
            "Hindari pemupukan nitrogen berlebihan dan kelola sisa tanaman yang terinfeksi.",
            "Mintalah konfirmasi penyuluh sebelum menggunakan produk pengendalian.",
        ],
    },
    "Brown Spot": {
        "description": "Brown spot atau bercak cokelat menimbulkan bercak pada daun dan dapat mengganggu pertumbuhan tanaman.",
        "symptoms": [
            "Bercak cokelat berbentuk bulat atau oval pada permukaan daun.",
            "Bercak dapat memiliki bagian tengah lebih pucat dan tepi lebih gelap.",
            "Jumlah bercak dapat meningkat pada tanaman yang mengalami stres.",
        ],
        "cause": "Jamur Bipolaris oryzae; benih atau sisa tanaman terinfeksi dan kondisi tanaman yang kurang sehat dapat berperan.",
        "control": [
            "Gunakan benih sehat dan varietas yang sesuai dengan rekomendasi setempat.",
            "Jaga pemupukan dan kondisi tanaman tetap seimbang; hindari kekurangan atau kelebihan unsur hara.",
            "Kelola sisa tanaman terinfeksi dan konsultasikan diagnosis kepada penyuluh.",
        ],
    },
    "Leaf Smut": {
        "description": "Leaf smut adalah penyakit daun padi yang menimbulkan bintik atau garis gelap pada permukaan daun.",
        "symptoms": [
            "Bintik kecil berwarna cokelat tua hingga hitam pada daun.",
            "Bintik dapat tampak memanjang atau menyatu menjadi garis pendek.",
            "Gejala dapat sulit dibedakan dari kerusakan atau penyakit daun lain hanya melalui foto.",
        ],
        "cause": "Jamur Entyloma oryzae; identifikasi lapangan dapat diperlukan untuk membedakannya dari penyebab bercak lainnya.",
        "control": [
            "Gunakan benih sehat dan varietas yang direkomendasikan untuk wilayah setempat.",
            "Kelola sisa tanaman dan jaga pemupukan tetap seimbang.",
            "Mintalah pemeriksaan penyuluh jika gejala menyebar atau diagnosis tidak jelas.",
        ],
    },
}


@st.cache_resource(show_spinner="Memuat model PlantCare AI...")
def get_model_bundle():
    return load_model_bundle()


def main() -> None:
    st.set_page_config(
        page_title="PlantCare AI",
        page_icon="🌱",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f7faf7; }
        h1, h2, h3 { color: #174b32; }
        div[data-testid="stMetric"] {
            background: #edf5ee;
            border: 1px solid #d5e6d8;
            padding: 1rem;
            border-radius: 0.8rem;
        }
        .plantcare-note { color: #496454; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🌱 PlantCare AI")
    st.markdown(
        '<p class="plantcare-note">Bantu mengenali tiga penyakit daun padi dari foto.</p>',
        unsafe_allow_html=True,
    )

    try:
        model, metadata = get_model_bundle()
    except (
        FileNotFoundError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        st.error("Model PlantCare AI belum tersedia atau gagal dimuat.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.info(
            "Prediksi baru tersedia setelah model dilatih dan file model beserta "
            "konfigurasinya tersedia di folder model/."
        )
        st.stop()

    st.caption(
        "Hasil adalah bantuan skrining dari foto, bukan diagnosis pasti. "
        "Model hanya membandingkan tiga kategori penyakit yang tersedia."
    )
    uploaded_file = st.file_uploader(
        "Unggah foto daun padi",
        type=["jpg", "jpeg", "png"],
        help="Gunakan foto daun yang jelas dan cukup terang.",
    )
    if uploaded_file is None:
        st.info("Pilih gambar JPG, JPEG, atau PNG untuk memulai deteksi.")
        return

    try:
        with Image.open(uploaded_file) as source_image:
            image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Gambar tidak dapat dibuka: {exc}")
        return

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.image(image, caption="Gambar yang diunggah", width="stretch")

    try:
        scores = predict_image(model, image, metadata)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Deteksi gagal: {exc}")
        return

    best_index = int(scores.argmax())
    class_item = metadata["classes"][best_index]
    disease_name = class_item["display"]
    confidence = float(scores[best_index])
    information = DISEASE_INFO[disease_name]

    with right:
        st.subheader("Hasil deteksi")
        st.markdown(f"## {disease_name}")
        st.metric("Confidence score", f"{confidence * 100:.1f}%")
        st.progress(confidence)
        st.markdown("#### Informasi")
        st.write(information["description"])
        st.markdown("#### Gejala umum")
        for symptom in information["symptoms"]:
            st.markdown(f"- {symptom}")
        st.markdown("#### Penyebab")
        st.write(information["cause"])
        st.markdown("#### Saran penanganan")
        for recommendation in information["control"]:
            st.markdown(f"- {recommendation}")

    st.caption(
        f"Ukuran input model: {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} piksel. "
        "Confidence adalah skor model dan bukan kepastian diagnosis."
    )


if __name__ == "__main__":
    main()
