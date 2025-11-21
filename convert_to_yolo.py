# convert_to_yolo.py
"""Utility to convert Pascal VOC XML annotations to YOLO format.

Usage:
    python convert_to_yolo.py

The script will:
  1. Scan the VOC2012_test/Annotations directory for *.xml files.
  2. Build a class list from all <name> tags and write it to classes.txt.
  3. For each XML file, create a corresponding .txt label file in a 'labels' sub‑folder.
  4. Write a data.yaml file that can be used directly with Ultralytics YOLOv8.

All output files are placed alongside this script:
  - classes.txt          (one class per line)
  - labels/              (folder containing <image_id>.txt files)
  - data.yaml            (YOLO data configuration)
"""

import xml.etree.ElementTree as ET
from pathlib import Path
import sys

def main():
    # Define paths relative to this script
    base_dir = Path(__file__).parent
    img_dir = base_dir / "JPEGImages"
    ann_dir = base_dir / "Annotations"
    label_dir = base_dir / "labels"
    label_dir.mkdir(exist_ok=True)

    # 1️⃣ Collect all unique class names
    class_set = set()
    for xml_path in ann_dir.glob("*.xml"):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            class_set.add(name)
    classes = sorted(class_set)
    class_to_id = {c: i for i, c in enumerate(classes)}

    # Write classes.txt
    (base_dir / "classes.txt").write_text("\n".join(classes) + "\n")

    # 2️⃣ Convert each XML to YOLO txt
    for xml_path in ann_dir.glob("*.xml"):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)
        lines = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text.strip()
            if cls_name not in class_to_id:
                continue
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)
            # YOLO format: class x_center y_center width height (all normalized)
            x_center = ((xmin + xmax) / 2) / w
            y_center = ((ymin + ymax) / 2) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            lines.append(f"{class_to_id[cls_name]} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")
        label_path = label_dir / f"{xml_path.stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))

    # 3️⃣ Write data.yaml for YOLOv8
    yaml_content = f"""train: {img_dir.as_posix()}
val: {img_dir.as_posix()}
nc: {len(classes)}
names: {classes}
"""
    (base_dir / "data.yaml").write_text(yaml_content)

    print("Conversion completed.")
    print(f"Found {len(classes)} classes → classes.txt")
    print(f"Created {len(list(label_dir.glob('*.txt')))} label files in {label_dir}")
    print("data.yaml written for YOLO training.")

if __name__ == "__main__":
    main()
