import argparse
import hashlib
import json
from pathlib import Path

from prediction import (
    CLASS_CONFIG,
    IMAGE_SIZE,
    MODEL_DIRECTORY,
    MODEL_PATH,
    PREPROCESSING,
    PROJECT_ROOT,
)


DATASET_ROOT = PROJECT_ROOT / "rice_leaf_diseases_split"
SPLIT_NAMES = ("train", "validation", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SEED = 42
BATCH_SIZE = 8
EPOCHS = 20


def audit_dataset() -> tuple[dict[str, dict[str, int]], list[str]]:
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(
            f"Folder dataset split tidak ditemukan: {DATASET_ROOT}"
        )

    expected_classes = {item["folder"] for item in CLASS_CONFIG}
    counts: dict[str, dict[str, int]] = {}
    hash_locations: dict[str, tuple[str, str, Path]] = {}
    audit_issues: set[str] = set()

    for split_name in SPLIT_NAMES:
        split_directory = DATASET_ROOT / split_name
        if not split_directory.is_dir():
            raise FileNotFoundError(
                f"Folder split '{split_name}' tidak ditemukan: {split_directory}"
            )
        actual_classes = {
            item.name for item in split_directory.iterdir() if item.is_dir()
        }
        if actual_classes != expected_classes:
            raise ValueError(
                f"Kelas pada {split_directory} tidak cocok. "
                f"Diharapkan: {sorted(expected_classes)}; "
                f"ditemukan: {sorted(actual_classes)}"
            )

        counts[split_name] = {}
        for class_item in CLASS_CONFIG:
            class_name = class_item["folder"]
            class_directory = split_directory / class_name
            image_files = sorted(
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_files:
                raise ValueError(
                    f"Tidak ada gambar untuk kelas '{class_name}' "
                    f"pada split '{split_name}'."
                )
            counts[split_name][class_name] = len(image_files)

            for image_path in image_files:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                previous = hash_locations.get(digest)
                if previous is not None:
                    previous_split, previous_class, previous_path = previous
                    if previous_split != split_name:
                            audit_issues.add(
                            "Duplikat gambar identik ditemukan lintas split: "
                            f"{previous_path} dan {image_path}"
                        )
                    if previous_class != class_name:
                            audit_issues.add(
                            "Gambar identik ditemukan pada dua label kelas: "
                            f"{previous_path} dan {image_path}"
                        )
                else:
                    hash_locations[digest] = (split_name, class_name, image_path)

    return counts, sorted(audit_issues)


def print_dataset_report(counts: dict[str, dict[str, int]]) -> None:
    class_names = [item["folder"] for item in CLASS_CONFIG]
    print("\nLaporan gambar per kelas:")
    print(f"{'Kategori':<28} {'Training':>10} {'Validation':>12} {'Testing':>9} {'Total':>8}")
    for class_name in class_names:
        train_count = counts["train"][class_name]
        validation_count = counts["validation"][class_name]
        test_count = counts["test"][class_name]
        total = train_count + validation_count + test_count
        print(
            f"{class_name:<28} {train_count:>10} {validation_count:>12} "
            f"{test_count:>9} {total:>8}"
        )
    print("Pemeriksaan hash: tidak ada duplikat identik lintas split.")


def make_dataset(tf: object, directory: Path, shuffle: bool) -> object:
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=[item["folder"] for item in CLASS_CONFIG],
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED if shuffle else None,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def run_training() -> None:
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    tf.keras.utils.set_random_seed(SEED)
    train_dataset = make_dataset(tf, DATASET_ROOT / "train", shuffle=True)
    validation_dataset = make_dataset(
        tf,
        DATASET_ROOT / "validation",
        shuffle=False,
    )
    test_dataset = make_dataset(tf, DATASET_ROOT / "test", shuffle=False)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="training_augmentation",
    )
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    values = augmentation(inputs)
    values = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name="mobilenetv2_preprocessing",
    )(values)
    values = base_model(values, training=False)
    values = tf.keras.layers.GlobalAveragePooling2D()(values)
    values = tf.keras.layers.Dropout(0.2)(values)
    outputs = tf.keras.layers.Dense(
        len(CLASS_CONFIG),
        activation="softmax",
        name="disease_probabilities",
    )(values)
    model = tf.keras.Model(inputs, outputs, name="plantcare_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
        ),
    ]
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        shuffle=False,
    )

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    true_labels = np.concatenate(
        [labels.numpy() for _, labels in test_dataset],
    )
    probabilities = model.predict(test_dataset, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)
    display_names = [item["display"] for item in CLASS_CONFIG]
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASS_CONFIG))),
        target_names=display_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASS_CONFIG))),
    )
    metadata = {
        "architecture": "MobileNetV2 transfer learning",
        "classes": list(CLASS_CONFIG),
        "image_size": list(IMAGE_SIZE),
        "preprocessing": PREPROCESSING,
    }
    evaluation = {
        "test_samples": int(len(true_labels)),
        "accuracy": float(report["accuracy"]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_order": display_names,
    }
    history_data = {
        metric: [float(value) for value in values]
        for metric, values in history.history.items()
    }

    (MODEL_DIRECTORY / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIRECTORY / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIRECTORY / "training_history.json").write_text(
        json.dumps(history_data, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluasi pada data testing:")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(len(CLASS_CONFIG))),
            target_names=display_names,
            zero_division=0,
        )
    )
    print("Confusion matrix (baris=label aktual, kolom=prediksi):")
    print(matrix)
    print(f"\nModel tersimpan di: {MODEL_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit dataset secara default. Training hanya berjalan dengan "
            "--approve-dataset setelah persetujuan."
        )
    )
    parser.add_argument(
        "--approve-dataset",
        action="store_true",
        help="Mulai training setelah dataset diperiksa dan disetujui.",
    )
    args = parser.parse_args()

    counts, audit_issues = audit_dataset()
    print_dataset_report(counts)
    if audit_issues:
        raise ValueError("Audit dataset gagal:\n- " + "\n- ".join(audit_issues))
    if not args.approve_dataset:
        print("\nMode audit saja: training tidak dijalankan.")
        print(
            "Training memerlukan persetujuan terpisah dan flag "
            "--approve-dataset."
        )
        return 0

    run_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
