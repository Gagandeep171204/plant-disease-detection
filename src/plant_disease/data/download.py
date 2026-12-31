import subprocess
import zipfile

from plant_disease.config import DATA, REV, digest

FILES = {
    "splits/color_test.txt": "7a7257dcb5f9456feae6ae81248d29c28f45dc4cd41a00c13a5c5c198c5f2f8b",
    "splits/color_train.txt": "c43e0205b321d1c929116f5df1842348ac1e5c4861306e081416785d3c439dbd",
    "leaf_grouping/leaf-map.json": "3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b",
    "data.zip": "fba30c6a7965e49be94b47a62f8aff6cfb1c35c27f475f22092b56db41745e84",
}


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = DATA / name.split("/")[-1]
        if not dest.exists():
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{REV}/{name}",
                    "-o",
                    str(part),
                ],
                check=True,
            )
            if digest(part) != expected:
                raise ValueError(name)
            part.replace(dest)
        elif digest(dest) != expected:
            raise ValueError(f"Checksum mismatch for {dest}")
    with zipfile.ZipFile(DATA / "data.zip") as z:
        for item in z.infolist():
            if item.filename.startswith("raw/color/") and not item.is_dir():
                z.extract(item, DATA)
