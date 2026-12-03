import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from notes.image_dimensions import IMAGE_ASPECT_RATIO, IMAGE_HEIGHT, IMAGE_WIDTH

size = 140
image = Image.new("L", (size, size), color=255)
r = 5  # scale everything to 28x28 mode since we will resize to 28 at the end
spacing = 4 * r
y_initial = 4 * r
for i in range(5):
    y = y_initial + i * spacing
    ImageDraw.Draw(image).line((0, y, 28 * r - 1, y), fill=0, width=2)

draw = ImageDraw.Draw(image)

y_notes = {
    "Re4": 22 * r,
    "Mi4": 20 * r,
    "Fa4": 18 * r,
    "Sol4": 16 * r,
    "La4": 14 * r,
    "Si4": 12 * r,
    "Do5": 10 * r,
    "Re5": 8 * r,
    "Mi5": 6 * r,
    "Fa5": 4 * r,
    "Sol5": 2 * r,
}

def staff(tilt, spacing=4 * r, y_initial=4 * r):
    size = 140
    image = Image.new("L", (size, size), color=255)
    for i in range(5):
        y = y_initial + i * spacing
        ImageDraw.Draw(image).line((0, y - tilt, 28 * r - 1, y + tilt), fill=0, width=2)
    return image


def _stem_start_x(x, side, radius, stem_inset):
    if not 0 <= stem_inset <= radius:
        raise ValueError("stem_inset must be between 0 and the note-head radius")
    return x + side * (radius - stem_inset)


def _stem_width(stem_width, default):
    if stem_width is None:
        return default
    if not isinstance(stem_width, int) or stem_width < 1:
        raise ValueError("stem_width must be a positive integer")
    return stem_width


def draw_crochet(note, offset, tilt, image, size=2, stem_length=16, stem_width=None, stem_inset=0):
    x = 14 * r + offset * r
    octave = int(note[-1])
    y = y_notes[note]
    draw = ImageDraw.Draw(image)
    draw.ellipse((x - size * r, y - size * r, x + size * r, y + size * r), fill=1, width=1)
    width = _stem_width(stem_width, 7)
    if octave == 5:
        y_tip = min(y + stem_length * r, image.height - 1)
        x_start = _stem_start_x(x, -1, size * r, stem_inset)
        draw.line((x_start, y - size * r, x_start - tilt, y_tip), fill=0, width=width)
    else:
        y_tip = max(0, y - stem_length * r)
        x_start = _stem_start_x(x, 1, size * r, stem_inset)
        draw.line((x_start, y, x_start - tilt, y_tip), fill=0, width=width)
    return image


def draw_quaver(note, offset, tilt, image, size=2, stem_length=16, stem_width=None, stem_inset=0):
    x = 14 * r + offset * r
    octave = int(note[-1])
    y = y_notes[note]
    draw = ImageDraw.Draw(image)

    draw.ellipse((x - size * r, y - size * r, x + size * r, y + size * r), fill=0)
    width = _stem_width(stem_width, 5)

    if octave == 5:
        x_stem = _stem_start_x(x, -1, size * r, stem_inset) - tilt
        y_tip = min(y + stem_length * r, image.height - 1)
        x_start = _stem_start_x(x, -1, size * r, stem_inset)
        draw.line((x_start, y - size * r, x_stem, y_tip), fill=0, width=width)
        draw.line([(x_stem, y_tip), (x_stem + 6 * r, y_tip - 10 * r)],fill=0,width=10) #, (x_stem + 4 * r, y_tip - 7 * r)
    else:
        x_stem = _stem_start_x(x, 1, size * r, stem_inset) - tilt
        y_tip = max(0, y - stem_length * r)
        x_start = _stem_start_x(x, 1, size * r, stem_inset)
        draw.line((x_start, y, x_stem, y_tip), fill=0, width=width)
        draw.line([(x_stem, y_tip), (x_stem + 6* r, y_tip + 10 * r)],fill=0,width=10) #, (x_stem + 4 * r, y_tip + 7 * r)

    return image


def draw_minim(note, offset, tilt, image, size=2, stem_length=16, stem_width=None, stem_inset=0):
    x = 14 * r + offset * r
    octave = int(note[-1])
    y = y_notes[note]
    draw = ImageDraw.Draw(image)

    draw.ellipse((x - size * r, y - size * r, x + size * r, y + size * r), fill=255, outline=0, width=2)
    width = _stem_width(stem_width, 5)

    if octave == 5:
        y_tip = min(y + stem_length * r, image.height - 1)
        x_start = _stem_start_x(x, -1, size * r, stem_inset)
        draw.line((x_start, y - size * r, x_start - tilt, y_tip), fill=0, width=width)
    else:
        y_tip = max(0, y - stem_length * r)
        x_start = _stem_start_x(x, 1, size * r, stem_inset)
        draw.line((x_start, y, x_start - tilt, y_tip), fill=0, width=width)

    return image


def draw_double_quaver(note1, note2, offset1, offset2, tilt, image, size=2, stem_length=16, stem_width=None, stem_inset=0):
    x1 = 14 * r + (offset1 - 4) * r
    y1 = y_notes[note1]
    x2 = 14 * r + (offset2 + 4) * r
    y2 = y_notes[note2]
    draw = ImageDraw.Draw(image)

    # Both stems of a double-quaver must point in the same direction.
    direction = 1 if (y1 + y2) / 2 >= 12 * r else -1
    width = _stem_width(stem_width, 5)

    for x, y in ((x1, y1), (x2, y2)):
        draw.ellipse((x - size * r, y - size * r, x + size * r, y + size * r), fill=0, width=1)

    if direction == 1:
        start1 = (_stem_start_x(x1, 1, size * r, stem_inset), y1)
        start2 = (_stem_start_x(x2, 1, size * r, stem_inset), y2)
        tip1 = (start1[0] - tilt, max(0, y1 - stem_length * r))
        tip2 = (start2[0] - tilt, max(0, y2 - stem_length * r))
    else:
        start1 = (_stem_start_x(x1, -1, size * r, stem_inset), y1)
        start2 = (_stem_start_x(x2, -1, size * r, stem_inset), y2)
        tip1 = (start1[0] - tilt, min(image.height - 1, y1 + stem_length * r))
        tip2 = (start2[0] - tilt, min(image.height - 1, y2 + stem_length * r))

    draw.line((start1, tip1), fill=0, width=width)
    draw.line((start2, tip2), fill=0, width=width)
    draw.line((tip1, tip2), fill=0, width=20)
    return image


def _training_image(symbol, background, tilt=0, staff_margin=1):
    """Keep the staff and symbol with blank margin in a target-aspect-ratio crop."""
    symbol_mask = Image.eval(symbol, lambda pixel: 255 if pixel < 255 else 0)
    bbox = Image.eval(symbol, lambda pixel: 255 - pixel).getbbox()
    if bbox is None:
        raise ValueError("Generated note symbol contains no foreground pixels")

    left, top, right, bottom = bbox
    center_x = (left + right) / 2
    margin = round(staff_margin * spacing)
    content_top = min(top, y_initial - abs(tilt) - r) - margin
    content_bottom = max(bottom, y_initial + 4 * spacing + abs(tilt) + r + 1) + margin
    crop_height = content_bottom - content_top
    crop_width = max(right - left, round(crop_height * IMAGE_ASPECT_RATIO))
    crop_height = max(crop_height, round(crop_width / IMAGE_ASPECT_RATIO))
    crop_left = round(center_x - crop_width / 2)
    crop_top = round((content_top + content_bottom - crop_height) / 2)

    combined = Image.composite(symbol, background, symbol_mask)
    pad_left = max(0, -crop_left)
    pad_top = max(0, -crop_top)
    pad_right = max(0, crop_left + crop_width - combined.width)
    pad_bottom = max(0, crop_top + crop_height - combined.height)
    if pad_left or pad_top or pad_right or pad_bottom:
        padded = Image.new(
            "L",
            (
                combined.width + pad_left + pad_right,
                combined.height + pad_top + pad_bottom,
            ),
            color=255,
        )
        padded.paste(combined, (pad_left, pad_top))
        combined = padded
        crop_left += pad_left
        crop_top += pad_top

    return combined.crop(
        (crop_left, crop_top, crop_left + crop_width, crop_top + crop_height)
    ).resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS,
    )


def _augment_image(
    image,
    rotation_range=2.0,
    translation_range=2,
    scale_range=0.08,
    noise_std=3.0,
    tone_variation=25,
    line_degradation=0.15,
):
    """Apply mild scanner/handwriting-like augmentation to a training image."""
    if rotation_range < 0:
        raise ValueError("rotation_range must be non-negative")
    if translation_range < 0:
        raise ValueError("translation_range must be non-negative")
    if scale_range < 0:
        raise ValueError("scale_range must be non-negative")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    if tone_variation < 0:
        raise ValueError("tone_variation must be non-negative")
    if not 0 <= line_degradation <= 1:
        raise ValueError("line_degradation must be between 0 and 1")

    width, height = image.size

    # Scale around the centre, then add a small translation.
    scale = np.clip(np.random.normal(1.0, scale_range), 0.75, 1.25)
    scaled_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    scaled = image.resize(scaled_size, Image.Resampling.BICUBIC)

    canvas_color = max(220, round(np.random.normal(255, tone_variation)))
    canvas = Image.new("L", (width, height), color=canvas_color)
    paste_x = (width - scaled.width) // 2
    paste_y = (height - scaled.height) // 2
    canvas.paste(scaled, (paste_x, paste_y))

    angle = np.random.normal(0.0, rotation_range)
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=canvas_color)

    dx = int(np.random.uniform(-translation_range, translation_range + 1))
    dy = int(np.random.uniform(-translation_range, translation_range + 1))
    translated = Image.new("L", (width, height), color=canvas_color)
    translated.paste(canvas, (dx, dy))

    pixels = np.asarray(translated, dtype=np.float32)

    # Map near-white backgrounds and near-black ink to different gray tones.
    background = np.clip(np.random.normal(255.0, tone_variation), 220.0, 255.0)
    ink = np.clip(np.random.normal(0.0, tone_variation), 0.0, 100.0)
    pixels = ink + (pixels / 255.0) * (background - ink)

    if line_degradation > 0:
        pixel_image = pixels
        row_counts = np.count_nonzero(pixel_image < (ink + (background - ink) * 0.6), axis=1)
        line_rows = np.flatnonzero(row_counts >= max(4, width // 5))

        for row in line_rows:
            if np.random.random() >= line_degradation:
                continue
            start = int(np.random.uniform(0, max(1, width // 2)))
            gap_width = int(np.random.uniform(1, max(2, width // 8)))
            end = min(width, start + gap_width)
            pixels[row, start:end] = background

    if noise_std > 0:
        pixels += np.random.normal(0.0, noise_std, pixels.shape)

    pixels = np.clip(pixels, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


# generate the dataset
def generate_dataset(
    n_training=5000,
    n_validation=1000,
    n_test=1000,
    staff_tilt=5,
    stem_tilt=10,
    offset=10,
    offset1=3,
    offset2=3,
    note_size=2,
    note_size_variation=3,
    stem_length=12,
    stem_length_variation=2,
    stem_width=None,
    stem_width_variation=0,
    stem_inset=0,
    staff_margin=1,
    rotation_range=2.0,
    translation_range=2,
    scale_range=0.08,
    noise_std=3.0,
    tone_variation=25,
    line_degradation=0.15):
    """Generate datasets with configurable note-head sizes and stem properties.

    Dataset sizes are images per class. Note size, stem length, and staff margin
    are measured in staff-spacing units. Stem width and inset are pixels in the
    source image; variation arguments set the sampling spread. The augmentation
    arguments add mild rotation, translation, scaling, grayscale tones, noise,
    and staff-line gaps without changing the dataset labels.
    """
    if stem_width is not None and (not isinstance(stem_width, int) or stem_width < 1):
        raise ValueError("stem_width must be a positive integer")
    if stem_width_variation < 0:
        raise ValueError("stem_width_variation must be non-negative")
    if not isinstance(stem_inset, int) or not 0 <= stem_inset <= r:
        raise ValueError(f"stem_inset must be an integer between 0 and {r}")
    if staff_margin < 0:
        raise ValueError("staff_margin must be non-negative")
    if rotation_range < 0:
        raise ValueError("rotation_range must be non-negative")
    if translation_range < 0:
        raise ValueError("translation_range must be non-negative")
    if scale_range < 0:
        raise ValueError("scale_range must be non-negative")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    if tone_variation < 0:
        raise ValueError("tone_variation must be non-negative")
    if not 0 <= line_degradation <= 1:
        raise ValueError("line_degradation must be between 0 and 1")

    numbers = [n_training, n_validation, n_test]
    directories = ["training_dataset", "validation_dataset", "test_dataset"]
    
    for i in range(len(numbers)):
        n_classes = 0
        root = Path(__file__).resolve().parent / directories[i]
        images_dir = root / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        for old_image in images_dir.glob("*.png"):
            old_image.unlink()

        rhythms = {
            "crochet": draw_crochet,
            "quaver": draw_quaver,
            "minim": draw_minim,
        }

        n = numbers[i]  # number of images per class

        with (root / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
            fields = ["file", "note1", "note2", "rhythm"]
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()

            for note in y_notes:
                for rhythm, draw_func in rhythms.items():
                    n_classes = n_classes + 1
                    for i in range(n):
                        tilt = max(-staff_tilt, min(staff_tilt, int(np.rint(np.random.normal(0, 2)))))
                        current_stem_tilt = max(-stem_tilt, min(stem_tilt, int(np.rint(np.random.normal(0, 2)))))
                        current_offset = max(-offset, min(offset, int(np.rint(np.random.normal(0, 2)))))
                        current_size = max(2, int(np.rint(np.random.normal(note_size, note_size_variation))))
                        current_stem_length = max(1, int(np.rint(np.random.normal(stem_length, stem_length_variation))))
                        base_stem_width = stem_width if stem_width is not None else (7 if rhythm == "crochet" else 3)
                        current_stem_width = (
                            base_stem_width
                            if stem_width_variation == 0
                            else max(1, int(np.rint(np.random.normal(base_stem_width, stem_width_variation))))
                        )
                        symbol = draw_func(
                            note,
                            current_offset,
                            current_stem_tilt,
                            Image.new("L", (size, size), color=255),
                            size=current_size,
                            stem_length=current_stem_length,
                            stem_width=current_stem_width,
                            stem_inset=stem_inset,
                        )
                        image = _training_image(
                            symbol, staff(tilt), tilt, staff_margin
                        )
                        image = _augment_image(
                            image,
                            rotation_range=rotation_range,
                            translation_range=translation_range,
                            scale_range=scale_range,
                            noise_std=noise_std,
                            tone_variation=tone_variation,
                            line_degradation=line_degradation,
                        )

                        name = f"{note}_{rhythm}_{i:04d}.png"
                        image_path = images_dir / name
                        image.save(image_path)

                        writer.writerow({
                            "file": str(image_path.relative_to(root)),
                            "note1": note,
                            "note2": "",
                            "rhythm": rhythm,
                        })

            for note1 in y_notes:
                for note2 in y_notes:
                    n_classes = n_classes + 1
                    for i in range(n):
                        tilt = max(-staff_tilt, min(staff_tilt, int(np.rint(np.random.normal(0, 2)))))
                        current_stem_tilt = max(-stem_tilt, min(stem_tilt, int(np.rint(np.random.normal(0, 2)))))
                        current_offset1 = max(-offset1, min(offset1, int(np.rint(np.random.normal(0, 2)))))
                        current_offset2 = max(-offset2, min(offset2, int(np.rint(np.random.normal(0, 2)))))
                        current_size = max(1, int(np.rint(np.random.normal(note_size, note_size_variation))))
                        current_stem_length = max(
                            1, int(np.rint(np.random.normal(stem_length, stem_length_variation)))
                        )
                        base_stem_width = stem_width if stem_width is not None else 3
                        current_stem_width = (
                            base_stem_width
                            if stem_width_variation == 0
                            else max(1, int(np.rint(np.random.normal(base_stem_width, stem_width_variation))))
                        )

                        symbol = draw_double_quaver(
                            note1, note2, current_offset1, current_offset2,
                            current_stem_tilt,
                            Image.new("L", (size, size), color=255),
                            size=current_size, stem_length=current_stem_length,
                            stem_width=current_stem_width, stem_inset=stem_inset,
                        )
                        image = _training_image(
                            symbol, staff(tilt), tilt, staff_margin
                        )
                        image = _augment_image(
                            image,
                            rotation_range=rotation_range,
                            translation_range=translation_range,
                            scale_range=scale_range,
                            noise_std=noise_std,
                            tone_variation=tone_variation,
                            line_degradation=line_degradation,
                        )

                        name = f"{note1}_{note2}_double-quaver_{i:04d}.png"
                        image_path = images_dir / name
                        image.save(image_path)

                        writer.writerow({
                            "file": str(image_path.relative_to(root)),
                            "note1": note1,
                            "note2": note2,
                            "rhythm": "double-quaver",
                        })

    print("number of classes:", n_classes)