import os
import pandas as pd

from config import DATA_ROOT, LABEL_COLUMNS

NIH_CSV_IN = os.path.join(DATA_ROOT, "Data_Entry_2017.csv")
NIH_CSV_OUT = os.path.join(DATA_ROOT, "nih_labels.csv")


def _discover_image_dirs():

    dirs = []
    for name in os.listdir(DATA_ROOT):
        full = os.path.join(DATA_ROOT, name)
        if os.path.isdir(full) and name.startswith("images_"):
            dirs.append(name)
    if not dirs:
        raise FileNotFoundError(
            f"[NIH] No NIH image folders found in {DATA_ROOT}. "
            "Expected folders like 'images_001', 'images_002', etc."
        )
    print("[NIH] Found NIH image folders:", dirs)
    return dirs


def _find_image_relpath(img_name: str, image_dirs):

    img_name = str(img_name).strip() 

    for d in image_dirs:

        rel1 = os.path.join(d, img_name)
        abs1 = os.path.join(DATA_ROOT, rel1)


        rel2 = os.path.join(d, "images", img_name)
        abs2 = os.path.join(DATA_ROOT, rel2)

        if os.path.exists(abs1):
            return rel1.replace("\\", "/")
        if os.path.exists(abs2):
            return rel2.replace("\\", "/")

    return None


def build_nih_labels():
    if not os.path.exists(NIH_CSV_IN):
        raise FileNotFoundError(
            f"[NIH] Could not find Data_Entry_2017.csv at {NIH_CSV_IN}"
        )

    image_dirs = _discover_image_dirs()

    print(f"[NIH] Loading NIH labels from: {NIH_CSV_IN}")
    df = pd.read_csv(NIH_CSV_IN)

    if "Image Index" not in df.columns or "Finding Labels" not in df.columns:
        raise ValueError(
            "[NIH] Data_Entry_2017.csv must contain "
            "'Image Index' and 'Finding Labels' columns."
        )

    rows = []
    missing_images = 0

    for _, row in df.iterrows():
        img_name = str(row["Image Index"]).strip()
        labels_str = row["Finding Labels"]

        if isinstance(labels_str, str) and labels_str != "No Finding":
            present = set(labels_str.split("|"))
        else:
            present = set()

        label_vals = {lab: (1 if lab in present else 0) for lab in LABEL_COLUMNS}

        rel_img = _find_image_relpath(img_name, image_dirs)
        if rel_img is None:
            missing_images += 1
            continue

        out = {"image_path": rel_img}
        out.update(label_vals)
        rows.append(out)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(NIH_CSV_OUT, index=False)

    print(f"[NIH] Saved {len(df_out)} rows to {NIH_CSV_OUT}")
    print("[NIH] Missing images skipped:", missing_images)
    print("[NIH] Columns:", df_out.columns.tolist())


if __name__ == "__main__":
    build_nih_labels()
