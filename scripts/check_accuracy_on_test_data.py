from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "test"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "MyBestModel.h5"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "predictions" / "predict_img.jpg"


def find_sample_image(test_dir: Path) -> Path | None:
    for class_dir in sorted(test_dir.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and not image_path.name.startswith("."):
                return image_path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the model on the test set and run a single prediction."
    )
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--show", action="store_true", help="Display the image window.")
    args = parser.parse_args()

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_data = test_datagen.flow_from_directory(
        directory=args.test_dir,
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode="binary",
        shuffle=False,
    )

    print("test_data.class_indices:", test_data.class_indices)

    model = load_model(args.model_path)

    acc = model.evaluate(x=test_data, verbose=1)[1]
    print(f"Test accuracy: {acc:.4f}")

    image_path = args.image_path or find_sample_image(args.test_dir)
    if image_path is None:
        raise SystemExit(f"No images found under {args.test_dir}")

    img = image.load_img(image_path, target_size=(args.image_size, args.image_size))
    img_array = image.img_to_array(img) / 255.0
    input_arr = np.expand_dims(img_array, axis=0)

    prediction = model.predict(input_arr, verbose=0)[0][0]
    result = int(round(prediction))
    index_to_class = {v: k for k, v in test_data.class_indices.items()}
    label = index_to_class.get(result, str(result))

    print(f"Prediction score: {prediction:.4f}")
    print(f"Predicted label: {label}")

    output_path = args.output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img_result = cv2.imread(str(image_path))
    if img_result is None:
        raise SystemExit(f"Failed to read image: {image_path}")

    font = cv2.FONT_HERSHEY_COMPLEX
    cv2.putText(img_result, label, (10, 30), font, 0.8, (255, 0, 0), 2)
    cv2.imwrite(str(output_path), img_result)
    print(f"Saved annotated image to {output_path}")

    if args.show:
        cv2.imshow("prediction", img_result)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
