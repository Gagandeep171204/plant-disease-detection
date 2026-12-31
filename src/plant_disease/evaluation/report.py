"""Build the report from the current local evidence, including partial runs."""

import csv

from docx import Document
from docx.shared import Inches, Pt, RGBColor

from plant_disease.config import MAN, PROD, REPORT, REV, RUNS, read


def report():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    for name, size in [("Normal", 12), ("Heading 1", 15), ("Title", 19)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("162F26")
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1

    def heading(text):
        doc.add_heading(text, 1)

    def table(headers, rows):
        t = doc.add_table(rows=0, cols=len(headers))
        t.style = "Light Shading Accent 1"
        for record in [headers, *rows]:
            for cell, value in zip(t.add_row().cells, record):
                cell.text = str(value)

    p = doc.add_paragraph
    final = (PROD / "metrics.json").exists()
    audit = read(MAN / "audit.json")
    doc.add_heading("Automated Plant Disease Detection", 1)
    p(
        "Independent evaluation report"
        if final
        else "Training progress report • Independent evaluation pending"
    )
    p(
        "Leaf Check ranks 38 possible crop and condition labels across 14 crops. A grower can inspect three model scores and request an attention overlay. The result can guide further inspection, but a single photograph cannot establish a diagnosis."
    )
    heading("Data quality and partitioning")
    p(
        f"The pinned release contained {audit['decoded']:,} RGB photographs. All decoded successfully. We excluded {audit['duplicates']} duplicate entries and quarantined ten training images linked to test groups. The local 15-class collection was kept separate."
    )
    rows = []
    for name in ["train", "validation", "test"]:
        with open(MAN / f"{name}.csv") as f:
            rows.append([name.title(), f"{sum(1 for r in csv.DictReader(f)):,}", 38])
    table(["Partition", "Images", "Labels"], rows)
    p(
        f"Leaf identifiers were unavailable for {audit['without_leaf_id']:,} images. Matching image hashes supplied an additional grouping check, but different photographs of the same leaf may remain unidentified."
    )
    heading("Model selection")
    p(
        "The baseline CNN, EfficientNet-B0 and ResNet50 use 224 × 224 RGB inputs. Training adds flips, rotation, zoom and color variation. We rank models by validation macro F1 and compare CPU latency within half a percentage point of the best score."
    )
    results = []
    for f in sorted(RUNS.glob("*/history.csv")):
        cfg = read(f.parent / "config.json")
        if cfg["smoke"]:
            continue
        with f.open() as stream:
            history = list(csv.DictReader(stream))
        if history:
            r = max(history, key=lambda x: float(x["macro_f1"]))
            results.append(
                [
                    cfg["architecture"],
                    r["epoch"],
                    f"{float(r['val_accuracy']):.2%}",
                    f"{float(r['macro_f1']):.2%}",
                ]
            )
    table(["Model", "Best epoch", "Validation accuracy", "Macro F1"], results)
    heading("Data source")
    p(
        "Mohanty et al. PlantVillage, RGB images, CC BY-SA 3.0. https://huggingface.co/datasets/mohanty/PlantVillage"
    )
    p("Revision " + REV)
    doc.add_page_break()
    heading("Class distribution")
    doc.add_picture(str(REPORT / "figures/distribution.png"), width=Inches(5.9))
    p(
        "The number of photographs varies by condition. Weighted training loss reduces the influence of large classes. Macro F1 gives every class equal weight during selection."
    )
    heading("Privacy and field use")
    p(
        "The Streamlit service processes uploads in session memory. It stores no user history. Model scores may be misleading for unfamiliar plants or field conditions. Grad-CAM highlights influential regions and cannot locate disease boundaries."
    )
    if final:
        doc.add_page_break()
        heading("Independent test results")
        m = read(PROD / "metrics.json")
        p("Selected run " + read(PROD / "metadata.json")["version"])
        table(
            ["Accuracy", "Macro F1", "Lowest recall", "Top three"],
            [[f"{m[k]:.2%}" for k in ["accuracy", "macro_f1", "min_recall", "top3"]]],
        )
        doc.add_picture(str(REPORT / "figures/normalized.png"), width=Inches(6.2))
        heading("CPU benchmark")
        b = read(REPORT / "benchmark.json")
        p(
            f"Warm local p95 was {b['prediction_ms']:.1f} ms for inference and {b['gradcam_ms']:.1f} ms with an overlay. Hosted latency must be measured separately."
        )
        doc.add_page_break()
        heading("Learning curves and attention examples")
        total = sum(map(sum, m["matrix"]))
        errors = total - sum(row[i] for i, row in enumerate(m["matrix"]))
        p(
            f"The selected model misclassified {errors} of {total:,} test images. Highlighted regions contributed to each prediction, including the incorrect ones."
        )
        curves = p()
        for name in ["loss", "accuracy"]:
            curves.add_run().add_picture(
                str(REPORT / f"figures/{name}.png"), width=Inches(2.75)
            )
        for name in ["correct", "incorrect"]:
            p(name.title() + " predictions")
            images = p()
            for img in sorted((REPORT / "gradcam" / name).glob("*.png"))[:3]:
                images.add_run().add_picture(str(img), width=Inches(1.78))
    path = REPORT / ("project_report.docx" if final else "training_progress.docx")
    doc.save(path)
    print(path)
