import math
import random
import shutil
import tempfile
from pathlib import Path

# Baseline custom-CNN pipeline: deterministic split, light augmentation, and compact test reporting.

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img


BASE_DIR = Path(__file__).resolve().parent
RAW_TRAIN_DIR = BASE_DIR / "Train_final"
RAW_TEST_DIR = BASE_DIR / "test"
PREPARED_DIR = Path(tempfile.gettempdir()) / "classification_cnn_fruits_prepared_dataset"
TRAIN_DIR = PREPARED_DIR / "train"
VAL_DIR = PREPARED_DIR / "validation"
TEST_DIR = PREPARED_DIR / "test"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = ARTIFACTS_DIR / "baseline"
CLASS_NAMES = ["apple", "banana", "mixed", "orange"]
IMAGE_SIZE = (256, 256)
TRAIN_BATCH_SIZE = 16
VAL_BATCH_SIZE = 16
TEST_BATCH_SIZE = 32
SEED = 42
TRAIN_SPLIT = 0.7
EPOCHS = 35
LEARNING_RATE = 0.00075
BEST_WEIGHTS_PATH = RESULTS_DIR / "best_model.weights.h5"
MIN_TRAIN_COUNTS = {
    "mixed": 64,
}


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def _is_image_file(path: Path) -> bool:
    """Check whether a file looks like an image."""
    return path.suffix.lower() in {".jpg", ".jpeg", ".png"}


def _count_images(directory: Path) -> int:
    """Count supported images in a directory."""
    return sum(1 for path in directory.iterdir() if path.is_file() and _is_image_file(path))


def _copy_files(files, destination_dir: Path) -> None:
    """Copy files into the prepared split folder."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        _save_normalized_image(src, destination_dir / src.name)


def _save_normalized_image(src: Path, destination: Path) -> None:
    """Copy an image while normalizing palette/alpha formats to plain RGB."""
    try:
        with Image.open(src) as image:
            if image.mode == "P" and "transparency" in image.info:
                # PIL warns when palette transparency is converted straight to RGB.
                image = image.convert("RGBA")

            if image.mode in {"RGBA", "LA"}:
                background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
            else:
                image = image.convert("RGB")

            save_kwargs = {"quality": 95} if destination.suffix.lower() in {".jpg", ".jpeg"} else {}
            image.save(destination, **save_kwargs)
    except OSError:
        shutil.copy2(src, destination)


def _training_image_generator() -> ImageDataGenerator:
    """Return the augmentation settings used for training batches."""
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )


def _mixed_boost_image_generator() -> ImageDataGenerator:
    """Return the stronger augmentation policy used only for generated mixed images."""
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.12,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.75, 1.25],
        fill_mode="nearest",
    )


def _augment_training_class(
    class_dir: Path,
    target_count: int,
    seed: int,
    datagen: ImageDataGenerator,
) -> int:
    """Create extra augmented images for one training class up to a target size."""
    image_files = [
        path
        for path in sorted(class_dir.iterdir())
        if path.is_file()
        and _is_image_file(path)
        and "_aug_" not in path.name.lower()
        and "_boost_" not in path.name.lower()
    ]
    current_count = _count_images(class_dir)
    needed = max(0, target_count - current_count)
    if needed == 0 or not image_files:
        return 0

    rng = random.Random(seed)
    generated = 0
    while generated < needed:
        source_path = image_files[generated % len(image_files)]
        image = load_img(source_path, target_size=IMAGE_SIZE, color_mode="rgb")
        image_array = img_to_array(image).reshape((1,) + (IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
        aug_iter = datagen.flow(image_array, batch_size=1, seed=rng.randint(0, 10**9))
        augmented = next(aug_iter)[0].astype("uint8")
        save_path = class_dir / f"{source_path.stem}_boost_{generated + 1}.jpg"
        Image.fromarray(augmented).save(save_path)
        generated += 1

    return generated


def _find_class_dir(root: Path, class_name: str) -> Path:
    """Find a class folder even if its letter case differs."""
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() == class_name:
            return child
    raise FileNotFoundError(f"Could not find class folder '{class_name}' under {root}")


def audit_training_filenames() -> list[Path]:
    """Flag non-mixed class folders whose filenames mention a different class."""
    suspicious = []
    for class_name in ("apple", "banana", "orange"):
        source_dir = _find_class_dir(RAW_TRAIN_DIR, class_name)
        other_labels = [name for name in CLASS_NAMES if name != class_name]
        for path in sorted(source_dir.iterdir()):
            if not path.is_file() or not _is_image_file(path):
                continue
            lower_name = path.name.lower()
            if any(label in lower_name for label in other_labels):
                suspicious.append(path)
    return suspicious


def prepare_dataset_splits() -> dict[str, dict[str, int]]:
    """Build a clean train/validation/test layout for the current run."""
    if PREPARED_DIR.exists():
        shutil.rmtree(PREPARED_DIR, ignore_errors=True)

    for split_dir in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        split_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    split_summary: dict[str, dict[str, int]] = {}

    for class_name in CLASS_NAMES:
        source_dir = _find_class_dir(RAW_TRAIN_DIR, class_name)
        originals = [
            path
            for path in sorted(source_dir.iterdir())
            if path.is_file()
            and _is_image_file(path)
            and "_aug_" not in path.name.lower()
            and "_boost_" not in path.name.lower()
        ]
        legacy_augmented = [
            path
            for path in sorted(source_dir.iterdir())
            if path.is_file()
            and _is_image_file(path)
            and "_aug_" in path.name.lower()
        ]

        rng.shuffle(originals)
        split_index = max(1, int(len(originals) * TRAIN_SPLIT))
        train_files = originals[:split_index] + legacy_augmented
        val_files = originals[split_index:]

        _copy_files(train_files, TRAIN_DIR / class_name)
        _copy_files(val_files, VAL_DIR / class_name)

        boosted = 0
        target_count = MIN_TRAIN_COUNTS.get(class_name)
        if target_count is not None:
            datagen = _mixed_boost_image_generator() if class_name == "mixed" else _training_image_generator()
            boosted = _augment_training_class(TRAIN_DIR / class_name, target_count, SEED, datagen)

        split_summary[class_name] = {
            "train": _count_images(TRAIN_DIR / class_name),
            "validation": len(val_files),
            "boosted": boosted,
        }

    for class_name in CLASS_NAMES:
        source_dir = _find_class_dir(RAW_TEST_DIR, class_name)
        test_files = [
            path for path in sorted(source_dir.iterdir()) if path.is_file() and _is_image_file(path)
        ]
        _copy_files(test_files, TEST_DIR / class_name)
        split_summary[class_name]["test"] = len(test_files)

    return split_summary


def create_model():
    """Build the CNN classifier."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
            tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(filters=128, kernel_size=(3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(filters=256, kernel_size=(3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(units=len(CLASS_NAMES), activation="softmax"),
        ]
    )
    return model


class MinimalEpochLogger(Callback):
    """Print a short epoch summary instead of the full Keras log line."""

    def __init__(self, total_epochs: int) -> None:
        super().__init__()
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None) -> None:
        logs = logs or {}
        summary = (
            f"Epoch {epoch + 1}/{self.total_epochs} "
            f"- loss: {logs.get('loss', 0.0):.4f} "
            f"- val_loss: {logs.get('val_loss', 0.0):.4f} "
            f"- val_accuracy: {logs.get('val_accuracy', 0.0):.4f}"
        )
        print(summary, flush=True)


class ValidationSelectionCallback(Callback):
    """Compute silent validation metrics used for model selection."""

    def __init__(self, validation_generator, accuracy_weight: float = 0.7, macro_f1_weight: float = 0.3) -> None:
        super().__init__()
        self.validation_generator = validation_generator
        self.accuracy_weight = accuracy_weight
        self.macro_f1_weight = macro_f1_weight

    def on_epoch_end(self, epoch, logs=None) -> None:
        logs = logs or {}
        self.validation_generator.reset()
        probabilities = self.model.predict(self.validation_generator, verbose=0)
        y_pred = np.argmax(probabilities, axis=1)
        y_true = self.validation_generator.classes
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        val_accuracy = float(logs.get("val_accuracy", 0.0))
        selection_score = (self.accuracy_weight * val_accuracy) + (self.macro_f1_weight * macro_f1)

        logs["val_macro_f1"] = float(macro_f1)
        logs["val_selection_score"] = float(selection_score)
        self.validation_generator.reset()


def plot(history) -> None:
    """Save training curves to the results folder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training vs validation loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "Accuracy.png", dpi=150)
    plt.close()

    macro_f1_path = RESULTS_DIR / "validation_macro_f1.png"
    if "val_macro_f1" in history.history:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history["val_macro_f1"], label="Validation Macro F1")
        plt.title("Validation Macro F1")
        plt.xlabel("Epochs")
        plt.ylabel("Macro F1")
        plt.legend()
        plt.tight_layout()
        plt.savefig(macro_f1_path, dpi=150)
        plt.close()
    elif macro_f1_path.exists():
        macro_f1_path.unlink()


def evaluate_and_report(model, test_generator) -> dict[str, float]:
    """Print and save the final test metrics."""
    test_generator.reset()
    probabilities = model.predict(test_generator, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = test_generator.classes
    class_names = [name for name, _ in sorted(test_generator.class_indices.items(), key=lambda item: item[1])]

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    plt.title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    return {
        "accuracy": float(report_dict["accuracy"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "mixed_recall": float(report_dict["mixed"]["recall"]),
    }


def weighted_categorical_focal_loss(alpha, gamma=2.0, label_smoothing=0.05):
    """Create a focal loss that emphasizes harder classes."""
    alpha = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        if label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1.0 - label_smoothing) + label_smoothing / num_classes

        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        cross_entropy = -y_true * tf.math.log(y_pred)
        focal_factor = tf.pow(1.0 - y_pred, gamma)
        weighted = alpha * focal_factor * cross_entropy
        return tf.reduce_sum(weighted, axis=-1)

    return loss


def main() -> None:
    """Run the full training and evaluation pipeline."""
    set_global_seed(SEED)

    suspicious_files = audit_training_filenames()
    if suspicious_files:
        print(f"Suspicious training filenames detected: {len(suspicious_files)}")

    split_summary = prepare_dataset_splits()
    train_counts_summary = " ".join(f"{name}={split_summary[name]['train']}" for name in CLASS_NAMES)
    print(f"Train counts: {train_counts_summary}")

    model = create_model()

    train_augment = _training_image_generator()
    train_augment.rescale = 1 / 255
    eval_generator = ImageDataGenerator(rescale=1 / 255)

    train_generator = train_augment.flow_from_directory(
        directory=str(TRAIN_DIR),
        color_mode="rgb",
        target_size=IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )

    valid_generator = eval_generator.flow_from_directory(
        directory=str(VAL_DIR),
        color_mode="rgb",
        target_size=IMAGE_SIZE,
        batch_size=VAL_BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = eval_generator.flow_from_directory(
        directory=str(TEST_DIR),
        color_mode="rgb",
        target_size=IMAGE_SIZE,
        batch_size=TEST_BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    class_counts = np.bincount(train_generator.classes)
    total_samples = int(np.sum(class_counts))
    class_alpha = np.array(
        [total_samples / (len(class_counts) * count) for count in class_counts if count > 0],
        dtype=np.float32,
    )

    loss_fn = weighted_categorical_focal_loss(class_alpha, gamma=2.0, label_smoothing=0.05)
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(loss=loss_fn, optimizer=optimizer, metrics=["accuracy"])

    validation_selector = ValidationSelectionCallback(valid_generator)
    checkpoint = ModelCheckpoint(
        filepath=str(BEST_WEIGHTS_PATH),
        monitor="val_selection_score",
        verbose=0,
        save_best_only=True,
        save_weights_only=True,
        mode="max",
    )
    early_stop = EarlyStopping(
        monitor="val_selection_score",
        patience=8,
        restore_best_weights=True,
        mode="max",
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=0,
    )
    epoch_logger = MinimalEpochLogger(EPOCHS)

    steps_per_epoch = max(1, math.ceil(train_generator.n / train_generator.batch_size))
    history = model.fit(
        x=train_generator,
        validation_data=valid_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        callbacks=[validation_selector, checkpoint, early_stop, reduce_lr, epoch_logger],
        verbose=0,
    )

    if BEST_WEIGHTS_PATH.exists():
        model.load_weights(str(BEST_WEIGHTS_PATH))

    test_loss, test_acc = model.evaluate(test_generator, verbose=0)
    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy of best model: {test_acc * 100:.2f}%")

    test_metrics = evaluate_and_report(model, test_generator)
    print(
        "Test summary:",
        f"accuracy={test_metrics['accuracy'] * 100:.2f}%",
        f"macro_f1={test_metrics['macro_f1']:.4f}",
        f"mixed_recall={test_metrics['mixed_recall']:.4f}",
    )

    plot(history)


if __name__ == "__main__":
    main()
