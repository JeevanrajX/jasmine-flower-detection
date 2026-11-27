from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset" / "raw"
OUTPUT = ROOT / "screenshots" / "class0_inspection"
OUTPUT.mkdir(parents=True, exist_ok=True)

count = 0

for label_path in DATASET.rglob("labels/*.txt"):
    lines = label_path.read_text().splitlines()

    if not any(line.strip().startswith("0 ") for line in lines):
        continue

    split = label_path.parent.parent.name
    image_dir = label_path.parent.parent / "images"

    image_path = next(
        (p for p in image_dir.glob(label_path.stem + ".*")
         if p.suffix.lower() in [".jpg", ".jpeg", ".png"]),
        None
    )

    if image_path is None:
        print("Image missing:", label_path.name)
        continue

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        color = "red" if class_id == 0 else "lime"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1, max(0, y1 - 15)), f"Class {class_id}", fill=color)

    output_path = OUTPUT / f"{split}_{image_path.name}"
    image.save(output_path)

    count += 1
    print("Saved:", output_path)

print(f"\nInspection complete. Generated {count} images.")
