import cv2
import numpy as np


def remove_staff_lines(image):
    """Whiten long horizontal staff lines in a grayscale image."""
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image")

    _, foreground = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    kernel_width = max(8, round(image.shape[1] * 0.55))
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, 1),
    )
    staff_lines = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )

    row_counts = np.count_nonzero(staff_lines, axis=1)
    active_rows = np.flatnonzero(row_counts >= max(5, round(image.shape[1] * 0.25)))
    if not len(active_rows):
        return image.copy()

    bands = []
    start = previous = int(active_rows[0])
    for row in active_rows[1:]:
        row = int(row)
        if row > previous + 1:
            bands.append((start, previous))
            start = row
        previous = row
    bands.append((start, previous))
    line_centers = [round((top + bottom) / 2) for top, bottom in bands]

    best_group = None
    best_score = float("inf")
    for start in range(len(line_centers) - 4):
        group = line_centers[start:start + 5]
        gaps = np.diff(group)
        typical_gap = float(np.median(gaps))
        if typical_gap <= 0 or np.min(gaps) < typical_gap * 0.5:
            continue
        if np.max(gaps) > typical_gap * 1.8:
            continue
        score = float(np.std(gaps) / typical_gap)
        if score < best_score:
            best_group = bands[start:start + 5]
            best_score = score

    if best_group is None:
        return image.copy()

    line_mask = np.zeros_like(staff_lines)
    for top, bottom in best_group:
        line_mask[top:bottom + 1, :] = staff_lines[top:bottom + 1, :]

    processed = image.copy()
    processed[line_mask > 0] = 255
    return processed
