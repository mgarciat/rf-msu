"""Publish RFMSU coverage reports and a dynamic coverage badge."""

import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    report_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    commit = sys.argv[3]

    xml_file = report_dir / "coverage.xml"
    html_dir = report_dir / "html"

    if not xml_file.is_file():
        raise FileNotFoundError(xml_file)

    if not (html_dir / "index.html").is_file():
        raise FileNotFoundError(html_dir / "index.html")

    root = ET.parse(xml_file).getroot()

    line_coverage = float(root.attrib["line-rate"]) * 100
    branch_coverage = float(root.attrib["branch-rate"]) * 100

    output_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        html_dir,
        output_dir,
        dirs_exist_ok=True,
    )

    summary = {
        "commit": commit,
        "line_coverage": round(line_coverage, 2),
        "branch_coverage": round(branch_coverage, 2),
        "lines_covered": int(root.attrib["lines-covered"]),
        "lines_total": int(root.attrib["lines-valid"]),
        "branches_covered": int(root.attrib["branches-covered"]),
        "branches_total": int(root.attrib["branches-valid"]),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=4) + "\n",
        encoding="utf-8",
    )

    value = f"{line_coverage:.1f}%"

    badge = f"""<svg xmlns="http://www.w3.org/2000/svg"
width="170" height="20" role="img">
<title>Line coverage: {value}</title>
<rect width="170" height="20" rx="3" fill="#555"/>
<rect x="110" width="60" height="20" rx="3" fill="#007ec6"/>
<g fill="#fff" text-anchor="middle" font-family="Verdana"
font-size="11">
<text x="55" y="14">line coverage</text>
<text x="140" y="14">{value}</text>
</g>
</svg>
"""

    (output_dir / "badge.svg").write_text(
        badge,
        encoding="utf-8",
    )

    print(f"Line coverage: {line_coverage:.2f}%")
    print(f"Branch coverage: {branch_coverage:.2f}%")
    print(f"Published coverage report: {output_dir}")


if __name__ == "__main__":
    main()
