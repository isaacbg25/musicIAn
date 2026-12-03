import os
from pathlib import Path
import time 

import cv2
import numpy as np
from notes.image_dimensions import IMAGE_ASPECT_RATIO, IMAGE_HEIGHT, IMAGE_WIDTH
from PIL import Image, ImageDraw


def _staff_line_groups(horizontal_lines, image_width):
    row_counts = np.count_nonzero(horizontal_lines, axis=1)
    active_rows = np.flatnonzero(row_counts >= max(10, image_width * 0.1))
    if not len(active_rows):
        return []

    bands = []
    start = previous = int(active_rows[0])
    for row in active_rows[1:]:
        row = int(row)
        if row > previous + 1:
            bands.append((start, previous))
            start = row
        previous = row
    bands.append((start, previous))
    return [round((top + bottom) / 2) for top, bottom in bands]


def _staff_bounds(staff_lines, note_center_y):
    """Find the closest plausible group of five evenly spaced staff lines."""
    best_group = None
    best_score = float("inf")
    for start in range(len(staff_lines) - 4):
        group = staff_lines[start:start + 5]
        gaps = np.diff(group)
        typical_gap = float(np.median(gaps))
        if typical_gap <= 0 or np.max(gaps) > typical_gap * 1.8:
            continue
        if np.min(gaps) < typical_gap * 0.5:
            continue
        unevenness = float(np.std(gaps) / typical_gap)
        distance = abs((group[0] + group[-1]) / 2 - note_center_y) / typical_gap
        score = unevenness + 0.2 * distance
        if score < best_score:
            best_group = group
            best_score = score

    if best_group is None:
        return None
    return int(best_group[0]), int(best_group[-1])


def _expanded_crop(
    boxes,
    index,
    image_shape,
    staff_lines=(),
    vertical_margin=0,
    horizontal_margin=0,
):
    """Expand around the note and its five staff lines without crossing neighbors."""
    x, y, width, height = boxes[index]
    image_height, image_width = image_shape[:2]
    left_limit = 0 if index == 0 else (boxes[index - 1][0] + boxes[index - 1][2] + x) // 2
    right_limit = (
        image_width
        if index == len(boxes) - 1
        else (x + width + boxes[index + 1][0]) // 2
    )
    center_x = x + width / 2
    center_y = y + height / 2
    staff_bounds = _staff_bounds(staff_lines, center_y)
    if staff_bounds is not None:
        staff_top, staff_bottom = staff_bounds
        staff_spacing = (staff_bottom - staff_top) / 4
        padding = max(1, round(staff_spacing * 0.35))
        note_bottom = y + height
        y = min(y, staff_top - padding)
        height = max(note_bottom, staff_bottom + padding + 1) - y

    if width / height < IMAGE_ASPECT_RATIO:
        width = min(right_limit - left_limit, round(height * IMAGE_ASPECT_RATIO))
        x = max(left_limit, min(right_limit - width, round(center_x - width / 2)))
    else:
        height = min(image_height, round(width / IMAGE_ASPECT_RATIO))
        y = round(center_y - height / 2)

    height = min(height, image_height)
    y = max(0, min(image_height - height, y))

    if vertical_margin or horizontal_margin:
        crop_center_x = x + width / 2
        crop_center_y = y + height / 2
        expansion = max(1 + 2 * vertical_margin, 1 + 2 * horizontal_margin)
        max_width = right_limit - left_limit
        scale = min(expansion, max_width / width, image_height / height)
        width = min(max_width, round(width * scale))
        height = min(image_height, round(width / IMAGE_ASPECT_RATIO))
        x = max(
            left_limit,
            min(right_limit - width, round(crop_center_x - width / 2)),
        )
        y = max(
            0,
            min(image_height - height, round(crop_center_y - height / 2)),
        )

    return x, y, x + width, y + height


def segment_measure(
    image_name,
    output_dir=Path(__file__).parent.resolve() / "segmented_notes",
    vertical_margin=0.1,
    horizontal_margin=0.1,
):
    """it segments the measure in single notes and preprocess each one before passing to the NN. image_name syntax: "name.png" """
    if not 0 <= vertical_margin < 1.0 or not 0 <= horizontal_margin < 1.0:
        raise ValueError("vertical_margin and horizontal_margin must be between 0 and 0.5")

    image_path=Path(__file__).parent.resolve()/"measures_to_predict"/ image_name
    # 1. Load the image in grayscale
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Binarization (Convert to pure black and white using Otsu)
    # (chooses a color threshold between 0 and 255, e.g., 50, so all pixels with a value greater than 50 become white (255) and the rest pure black (0))
    # Invert colors so the notes/figures (black) become white (255) and the background black (0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # remove staff lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, img.shape[1] // 5), 1))
    horizontal_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel)
    thresh_without_lines = cv2.subtract(thresh, horizontal_lines)
    staff_lines = _staff_line_groups(horizontal_lines, img.shape[1])

    # reconnect split notes
    merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
    thresh_without_lines = cv2.morphologyEx(thresh_without_lines, cv2.MORPH_CLOSE, merge_kernel)

    cv2.namedWindow("Threshold without lines", cv2.WINDOW_NORMAL)
    cv2.imshow("Threshold without lines", thresh_without_lines)
    cv2.moveWindow("Threshold without lines", 100, 100)
    cv2.waitKey(0)  # Wait until a key is pressed
    cv2.destroyAllWindows()

    # 3. Find contours of the figures
    contours, _ = cv2.findContours(thresh_without_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4. Extract bounding boxes and filter
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        
        # Size filter: avoid very small noise or long horizontal staff lines
        # (These values are adjusted according to your image size)
        touches_right_edge = x + w >= img.shape[1] - 1
        if (
            w >= 4
            and h >= 10
            and w <= 200
            and h <= 200
            and area >= 10
            and not touches_right_edge
        ):
            boxes.append((x, y, w, h))

    # 5. CRITICAL SORTING: From left to right according to the X coordinate
    sorted_boxes = sorted(boxes, key=lambda b: b[0])

    # 6. Crop and save each segmented note
    os.makedirs(output_dir, exist_ok=True)
    for old_image in Path(output_dir).glob("note_*.png"):
        old_image.unlink()

    for i, box in enumerate(sorted_boxes):
        x_start, y_start, x_end, y_end = _expanded_crop(
            sorted_boxes,
            i,
            gray.shape,
            staff_lines,
            vertical_margin,
            horizontal_margin,
        )
        retall = gray[y_start:y_end, x_start:x_end]
        resized_retall = cv2.resize(
            retall,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        # Save the segmented image
        file_path = os.path.join(output_dir, f"note_{i:02d}.png")
        cv2.imwrite(file_path, resized_retall)

    print(f"Segmented and saved {len(sorted_boxes)} notes successfully!")

def add_to_dataset(image_name, output_dir=Path(__file__).parent.parent.resolve()/"notes"/"retraining_dataset"):
    segment_measure(image_name, output_dir)
    new_images = sorted(output_dir.glob("note_*.png"))
    if not new_images:
        raise ValueError(f"No note images were segmented from {image_name}")

    existing_labeled_images = [
        path for path in output_dir.glob("*.png") if not path.name.startswith("note_")
    ]
    next_number = len(existing_labeled_images) + 1
    for image_path in new_images:
        image = Image.open(image_path).convert("L") 
        cv2.namedWindow("label the image", cv2.WINDOW_NORMAL)
        cv2.imshow("label the image", np.asarray(image))
        cv2.moveWindow("label the image", 100, 100)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1) 
        time.sleep(0.1)
        name = input(
            "Enter note(s) and rhythm, without a number "
            "(examples: Sol5_Sol3_double-quaver,Si4_quaver,Mi4_crochet,Mi5_minim): ").strip()
        if not name:
            print("The image won't be considered")
        else:
            target_path = output_dir / f"{name}_{next_number}.png"
            while target_path.exists():
                next_number += 1
                target_path = output_dir / f"{name}_{next_number}.png"
            image_path.rename(target_path)
            next_number += 1
