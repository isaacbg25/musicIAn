"""Rule-based rhythm recognition and comparison with the trained neural network."""

import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RHYTHMS = ("minim", "crochet", "quaver", "double-quaver")
RHYTHM_IDS = {rhythm: index for index, rhythm in enumerate(RHYTHMS)}


def _rhythm_features(image):
    """Extract shape measurements after suppressing long staff lines."""
    gray = np.asarray(image.convert("L"))
    _, ink = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    lines = cv2.HoughLinesP(
        ink,
        1,
        np.pi / 180,
        threshold=17,
        minLineLength=max(20, round(gray.shape[1] * 0.55)),
        maxLineGap=4,
    )
    staff_mask = np.zeros_like(ink)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            if abs(x2 - x1) >= gray.shape[1] * 0.55 and abs(y2 - y1) <= 6:
                cv2.line(
                    staff_mask,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    255,
                    2,
                )
    symbol_ink = cv2.subtract(ink, staff_mask)

    ys, xs = np.where(symbol_ink > 0)
    if not len(xs):
        raise ValueError("Image contains no note symbol after staff-line removal")

    symbol = symbol_ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = symbol.shape
    area = int(np.count_nonzero(symbol))
    aspect_ratio = width / height

    return area, aspect_ratio


def predict_rhythm(image):
    """Classify a note image from head count, head fill, and flag geometry."""
    area, aspect_ratio = _rhythm_features(image)

    # Two noteheads and their beam create substantially more foreground ink.
    if area >= 95:
        return "double-quaver"

    # Hollow minim heads produce less foreground ink than filled noteheads.
    if area <= 40:
        return "minim"

    # A flag makes a quaver wider relative to its height than an unflagged crochet.
    if aspect_ratio >= 0.50:
        return "quaver"
    return "crochet"


def _score_predictions(labels, predictions):
    confusion = np.zeros((len(RHYTHMS), len(RHYTHMS)), dtype=int)
    for label, prediction in zip(labels, predictions):
        confusion[RHYTHM_IDS[label], RHYTHM_IDS[prediction]] += 1

    class_counts = confusion.sum(axis=1)
    class_accuracy = {
        rhythm: (
            float(confusion[index, index] / class_counts[index])
            if class_counts[index]
            else 0.0
        )
        for index, rhythm in enumerate(RHYTHMS)
    }
    return {
        "accuracy": float(np.trace(confusion) / confusion.sum()),
        "balanced_accuracy": float(np.mean(list(class_accuracy.values()))),
        "class_accuracy": class_accuracy,
        "confusion_matrix": confusion,
    }


def compare_rhythm_baseline(data_dir=None, model_path=None, verbose=True):
    """Compare rule-based and neural-network rhythm accuracy on one labeled set.

    ``data_dir`` can contain ``labels.csv`` and the image paths listed in it,
    or PNG files whose names include their rhythm label. Filename labels may
    be rhythm-only (for example, ``crochet_11.png``) or follow one or two note
    labels (for example, ``Do5_crochet_9.png``).
    Returns the metrics for both classifiers, including per-class accuracy.
    """
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "notes" / "test_dataset"
    else:
        data_dir = Path(data_dir)

    images = []
    labels = []
    labels_path = data_dir / "labels.csv"
    if labels_path.exists():
        with labels_path.open(newline="", encoding="utf-8") as label_file:
            entries = list(csv.DictReader(label_file))
        if not entries:
            raise ValueError(f"No labeled images found in {labels_path}")

        for entry in entries:
            rhythm = entry["rhythm"]
            if rhythm not in RHYTHM_IDS:
                raise ValueError(f"Unknown rhythm {rhythm!r} in {labels_path}")
            image_path = data_dir / entry["file"]
            with Image.open(image_path) as image:
                images.append(image.convert("L").copy())
            labels.append(rhythm)
    else:
        for image_path in sorted(data_dir.glob("*.png")):
            parts = image_path.stem.split("_")
            rhythm_positions = [
                index for index, part in enumerate(parts) if part in RHYTHM_IDS
            ]
            has_note_labels = (
                len(rhythm_positions) == 1 and rhythm_positions[0] in (1, 2)
            )
            has_only_rhythm_label = (
                len(rhythm_positions) == 1
                and rhythm_positions[0] == 0
                and (
                    len(parts) == 1
                    or (len(parts) == 2 and parts[1].isdigit())
                )
            )
            if not (has_note_labels or has_only_rhythm_label):
                print(f"Skipping image without a valid rhythm label: {image_path.name}")
                continue

            with Image.open(image_path) as image:
                images.append(image.convert("L").copy())
            labels.append(parts[rhythm_positions[0]])

        if not images:
            raise ValueError(
                f"No rhythm-labeled PNG images found in {data_dir}"
            )

    baseline_predictions = [predict_rhythm(image) for image in images]

    if model_path is None:
        model_path = Path(__file__).resolve().with_name("rhythm_net.pkl")
    else:
        model_path = Path(model_path)
    with model_path.open("rb") as model_file:
        rhythm_net = pickle.load(model_file)

    neural_predictions = []
    for start in range(0, len(images), 256):
        neural_inputs = []
        for image in images[start:start + 256]:
            pixels = 1.0 - np.asarray(image) / 255.0
            if pixels.size != rhythm_net.sizes[0]:
                raise ValueError(
                    f"Prediction image has {pixels.size} pixels, but the neural network "
                    f"expects {rhythm_net.sizes[0]}"
                )
            neural_inputs.append(pixels.reshape(-1, 1))
        outputs = rhythm_net.feedforward(np.hstack(neural_inputs))
        neural_predictions.extend(
            RHYTHMS[int(index)] for index in np.argmax(outputs, axis=0)
        )

    results = {
        "baseline": _score_predictions(labels, baseline_predictions),
        "neural_network": _score_predictions(labels, neural_predictions),
        "sample_count": len(labels),
    }

    if verbose:
        for name in ("baseline", "neural_network"):
            metrics = results[name]
            print(
                f"{name}: accuracy={metrics['accuracy']:.4f}, "
                f"balanced_accuracy={metrics['balanced_accuracy']:.4f}"
            )
            for rhythm, accuracy in metrics["class_accuracy"].items():
                print(f"  {rhythm}: {accuracy:.4f}")
            print(
                "  confusion matrix (rows=true, columns=predicted):\n"
                f"{metrics['confusion_matrix']}"
            )

    return results
