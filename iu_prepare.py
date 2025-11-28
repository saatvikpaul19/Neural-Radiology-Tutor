import os
import pandas as pd

from config import DATA_ROOT, IU_CSV, LABEL_COLUMNS


def _assign_weak_labels(findings_text: str, impression_text: str):

    text = ((findings_text or "") + " " + (impression_text or "")).lower()
    label_values = {col: 0 for col in LABEL_COLUMNS}

    keyword_map = {
        "Atelectasis": ["atelectasis"],
        "Cardiomegaly": ["cardiomegaly", "enlarged cardiac silhouette"],
        "Consolidation": ["consolidation"],
        "Edema": ["edema", "oedema", "pulmonary edema"],
        "Effusion": ["effusion", "pleural effusion"],
        "Emphysema": ["emphysema"],
        "Fibrosis": ["fibrosis", "fibrotic"],
        "Hernia": ["hernia"],
        "Infiltration": ["infiltrate", "infiltration"],
        "Mass": ["mass lesion", "mass"],
        "Nodule": ["nodule", "nodular"],
        "Pleural_Thickening": ["pleural thickening"],
        "Pneumonia": ["pneumonia"],
        "Pneumothorax": ["pneumothorax", "ptx"],
    }

    for label_name, keywords in keyword_map.items():
        if any(kw in text for kw in keywords):
            label_values[label_name] = 1

    return label_values


def build_iu_csv_from_kaggle():

    kaggle_root = DATA_ROOT
    reports_csv = os.path.join(kaggle_root, "indiana_reports.csv")
    projections_csv = os.path.join(kaggle_root, "indiana_projections.csv")
    images_dir = os.path.join(kaggle_root, "images", "images_normalized")

    if not os.path.exists(reports_csv):
        raise FileNotFoundError(
            "[IU] Could not find indiana_reports.csv.\n"
            f"Expected here: {reports_csv}"
        )
    if not os.path.exists(projections_csv):
        raise FileNotFoundError(
            "[IU] Could not find indiana_projections.csv.\n"
            f"Expected here: {projections_csv}"
        )
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            "[IU] Could not find images_normalized/ directory.\n"
            f"Expected here: {images_dir}"
        )

    print(f"[IU] Loading reports from: {reports_csv}")
    df_rep = pd.read_csv(reports_csv)
    df_proj = pd.read_csv(projections_csv)

    if "uid" not in df_rep.columns or "uid" not in df_proj.columns:
        raise ValueError("Both CSV files must contain a 'uid' column.")
    if "filename" not in df_proj.columns:
        raise ValueError(
            "indiana_projections.csv must contain a 'filename' column. "
            "Open the CSV and check the column names."
        )

    df = pd.merge(df_proj, df_rep, on="uid", how="inner")

    rows = []
    missing_images = 0

    for _, row in df.iterrows():
        uid = str(row["uid"])


        raw_findings = row.get("findings")
        if isinstance(raw_findings, str):
            findings = raw_findings.replace("XXXX", "").strip()
        else:
            findings = ""


        raw_impression = row.get("impression")
        if isinstance(raw_impression, str):
            impression = raw_impression.replace("XXXX", "").strip()
        else:
            impression = ""


        if not findings and not impression:
            continue

        filename = row.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            missing_images += 1
            continue


        rel_img = os.path.join("images", "images_normalized", filename).replace("\\", "/")
        abs_img = os.path.join(DATA_ROOT, rel_img)

        if not os.path.exists(abs_img):
            missing_images += 1
            continue

        labels = _assign_weak_labels(findings, impression)

        out = {
            "image_path": rel_img,
            "findings": findings,
            "impression": impression,
        }
        out.update(labels)
        rows.append(out)

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(IU_CSV), exist_ok=True)
    df_out.to_csv(IU_CSV, index=False)

    print(f"[IU] Saved {len(df_out)} rows to {IU_CSV}")
    print("[IU] Missing / corrupt images skipped:", missing_images)
    print("[IU] Columns:", df_out.columns.tolist())


def prepare_iu_dataset():

    os.makedirs(DATA_ROOT, exist_ok=True)

    need_build = True
    if os.path.exists(IU_CSV):
        try:
            tmp = pd.read_csv(IU_CSV, nrows=5)
            if len(tmp.columns) > 0 and len(tmp) > 0:
                print(f"[IU] Using existing CSV at {IU_CSV}")
                need_build = False
            else:
                print(f"[IU] Existing CSV at {IU_CSV} is empty, rebuilding...")
        except Exception:
            print(f"[IU] Existing CSV at {IU_CSV} is invalid, rebuilding...")

    if need_build:
        build_iu_csv_from_kaggle()
