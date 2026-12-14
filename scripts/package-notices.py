"""Record the package metadata and installed license paths of this image."""
import json
from importlib.metadata import distributions
from pathlib import Path


def describe(package):
    meta = package.metadata
    return {
        "name": meta["Name"],
        "version": package.version,
        "license_expression": meta.get("License-Expression"),
        "license": meta.get("License"),
        "classifiers": [
            item for item in meta.get_all("Classifier", []) if item.startswith("License ::")
        ],
        "urls": meta.get_all("Project-URL", []) or [meta.get("Home-page")],
        "notice_files": [
            str(package.locate_file(path))
            for path in package.files or []
            if path.name.lower().startswith(("license", "licence", "notice", "copying", "copyright"))
        ],
    }


if __name__ == "__main__":
    packages = sorted(map(describe, distributions()), key=lambda p: p["name"].lower())
    Path(__file__).with_name("python-packages.json").write_text(
        json.dumps(packages, indent=2) + "\n", encoding="utf-8"
    )
