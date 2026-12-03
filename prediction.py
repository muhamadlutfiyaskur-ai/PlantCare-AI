from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIRECTORY = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIRECTORY / "plantcare_mobilenetv2.keras"
METADATA_PATH = MODEL_DIRECTORY / "metadata.json"
IMAGE_SIZE = (224, 224)
PREPROCESSING = "rescale_0_255_to_minus1_1"
CLASS_CONFIG = (
    {"folder": "Bacterial leaf blight", "display": "Bacterial Leaf Blight"},
    {"folder": "Brown spot", "display": "Brown Spot"},
    {"folder": "Leaf smut", "display": "Leaf Smut"},
)


class ModelArtifactError(RuntimeError):
    """Raised when a saved model and its metadata are inconsistent."""


def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. Jalankan training "
            "setelah dataset dan rencana training disetujui."
        )
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Konfigurasi kelas/preprocessing tidak ditemukan: {METADATA_PATH}."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    if not isinstance(metadata, dict):
        raise ModelArtifactError("Format metadata model harus berupa objek JSON.")
    if metadata.get("classes") != list(CLASS_CONFIG):
        raise ModelArtifactError(
            "Urutan atau nama kelas pada metadata tidak cocok dengan aplikasi."
        )
    if metadata.get("image_size") != list(IMAGE_SIZE):
        raise ModelArtifactError(
            f"Ukuran gambar metadata harus {list(IMAGE_SIZE)}."
        )
    if metadata.get("preprocessing") != PREPROCESSING:
        raise ModelArtifactError(
            f"Preprocessing model tidak didukung: {metadata.get('preprocessing')}."
        )

    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    output_shape = model.output_shape
    if not isinstance(output_shape, tuple) or output_shape[-1] != len(CLASS_CONFIG):
        raise ModelArtifactError(
            "Jumlah output model tidak cocok dengan tiga kelas PlantCare AI."
        )
    return model, metadata


def predict_image(
    model: Any,
    image: Image.Image,
    metadata: dict[str, Any],
) -> np.ndarray:
    import numpy as np
    from PIL import Image

    image_size = metadata["image_size"]
    resized = image.convert("RGB").resize(
        (image_size[1], image_size[0]),
        Image.Resampling.BILINEAR,
    )
    batch = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]
    predictions = model.predict(batch, verbose=0)
    scores = np.asarray(predictions, dtype=np.float32).reshape(-1)

    if scores.size != len(CLASS_CONFIG):
        raise ValueError(
            f"Model menghasilkan {scores.size} skor, seharusnya "
            f"{len(CLASS_CONFIG)}."
        )
    if not np.isfinite(scores).all():
        raise ValueError("Model menghasilkan confidence score yang tidak valid.")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Skor model berada di luar rentang probabilitas 0 sampai 1.")
    if not np.isclose(float(scores.sum()), 1.0, atol=1e-3):
        raise ValueError("Skor model tidak membentuk distribusi probabilitas.")
    return scores
