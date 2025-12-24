from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DIR = PROJECT_ROOT / "data" / "processed" / "train"
DEFAULT_VAL_DIR = PROJECT_ROOT / "data" / "processed" / "val"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "MyBestModel.h5"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def build_model(input_shape: tuple[int, int, int]) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Conv2D(
                filters=32, kernel_size=(3, 3), activation="relu", input_shape=input_shape
            ),
            layers.Conv2D(filters=64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPool2D(pool_size=(2, 2)),
            layers.Conv2D(filters=128, kernel_size=(3, 3), activation="relu"),
            layers.MaxPool2D(pool_size=(2, 2)),
            layers.Conv2D(filters=256, kernel_size=(3, 3), activation="relu"),
            layers.MaxPool2D(pool_size=(2, 2)),
            layers.Dropout(rate=0.25),
            layers.Flatten(),
            layers.Dense(units=64, activation="relu"),
            layers.Dropout(rate=0.25),
            layers.Dense(units=1, activation="sigmoid"),
        ]
    )

    model.compile(
        loss=keras.losses.binary_crossentropy, optimizer="adam", metrics=["accuracy"]
    )
    return model


def plot_history(history: keras.callbacks.History, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics = history.history

    plt.figure()
    plt.plot(metrics.get("accuracy", []))
    plt.plot(metrics.get("val_accuracy", []), c="red")
    plt.title("Accuracy vs. Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(figures_dir / "accuracy.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(metrics.get("loss", []))
    plt.plot(metrics.get("val_loss", []), c="red")
    plt.title("Loss vs. Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(figures_dir / "loss.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the brain tumor CNN model.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    model = build_model(input_shape=(args.image_size, args.image_size, 3))
    model.summary()

    train_datagen = ImageDataGenerator(
        zoom_range=0.2, shear_range=0.2, rescale=1.0 / 255, horizontal_flip=True
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_datagen.flow_from_directory(
        directory=args.train_dir,
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode="binary",
    )
    val_data = val_datagen.flow_from_directory(
        directory=args.val_dir,
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode="binary",
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    es = EarlyStopping(
        monitor="val_accuracy",
        min_delta=0.01,
        patience=5,
        verbose=1,
        mode="auto",
    )
    mc = ModelCheckpoint(
        filepath=args.model_path,
        monitor="val_accuracy",
        verbose=1,
        mode="auto",
        save_best_only=True,
    )

    history = model.fit(
        x=train_data,
        epochs=args.epochs,
        verbose=1,
        validation_data=val_data,
        callbacks=[es, mc],
    )

    plot_history(history, args.figures_dir)
    print(f"Saved training curves to {args.figures_dir}")


if __name__ == "__main__":
    main()
