
import sqlite3
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "results" / "inspection_history.db"


def save_inspection(
    width_cm,
    height_cm,
    circularity,
    label_brightness,
    label_variation,
    edge_density,
    abnormal_regions,
    size_status,
    shape_status,
    label_status,
    defect_status,
    final_decision
):
    if final_decision not in ("ACCEPT", "REJECT"):
        raise ValueError("Decision must be ACCEPT or REJECT")

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO inspections (
                product_name,
                width_cm,
                height_cm,
                circularity,
                label_brightness,
                label_variation,
                edge_density,
                abnormal_regions,
                size_status,
                shape_status,
                label_status,
                defect_status,
                final_decision
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "Bottle",
            width_cm,
            height_cm,
            circularity,
            label_brightness,
            label_variation,
            edge_density,
            abnormal_regions,
            size_status,
            shape_status,
            label_status,
            defect_status,
            final_decision
        ))

    print(f"Saved inspection: {final_decision}")


if __name__ == "__main__":
    save_inspection(
        width_cm=10.86,
        height_cm=32.37,
        circularity=0.5262,
        label_brightness=134.51,
        label_variation=45.88,
        edge_density=0.0441,
        abnormal_regions=0,
        size_status="PASS",
        shape_status="PASS",
        label_status="PASS",
        defect_status="PASS",
        final_decision="ACCEPT"
    )
