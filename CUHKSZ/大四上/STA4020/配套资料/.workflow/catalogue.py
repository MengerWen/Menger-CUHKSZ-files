"""Course links are relative so the folder can be moved."""

from pathlib import Path
from support import link
from course import FOLDERS


def course_index(r, src, made, write, meta):
    page = r / "00 课程目录.md"
    md = sorted([r / p for p in made if p.endswith(".md")])
    if r.name == "STA4020":
        md += list((r / FOLDERS["Slides"]).glob("L01 *.md")) + list(
            (r / FOLDERS["Notes"]).glob("L01 *.md")
        )

    def entry(f, title=None):
        return link(page, f, title or f.stem)

    def of(k):
        return sorted(f for f in set(md) if f.is_relative_to(r / FOLDERS[k]))

    text = ["## 课件", ""]
    for f in of("Slides"):
        text.append("- " + entry(f))
    text += ["", "## 讲义", ""]
    for f in of("Notes"):
        text.append("- " + entry(f))
    text += ["", "## 作业", ""]
    tags = sorted(
        set(f.stem.split()[0] for f in of("Assignment") if f.stem.startswith("PS"))
    )
    for tag in tags:
        files = [p for p in of("Assignment") if p.stem.startswith(tag + " ")]
        text += [
            "### " + tag + " " + meta.get("Assignment", {}).get(str(int(tag[2:])), "")
            if tag[2:].isdigit()
            else "### " + tag,
            "",
        ]

        def short(f):
            if f.stem.startswith(tag + " 作业"):
                return "题目"
            if f.stem.startswith(tag + " 解答"):
                return "解答"
            if "Piotroski" in f.stem:
                return "配套论文"
            return f.stem[len(tag) :].strip()

        files.sort(key=lambda f: {"题目": 1, "解答": 2, "配套论文": 4}.get(short(f), 3))
        text += [" · ".join(entry(f, short(f)) for f in files), ""]
        if tag[2:].isdigit():
            data = [
                f
                for f in src
                if f.suffix in (".csv", ".zip", ".pkl")
                and ("PS" + str(int(tag[2:]))) in f.parts
            ]
            if data:
                text += [" · ".join(entry(f, f.name) for f in data), ""]
    text += ["- " + entry(f) for f in of("Assignment") if not f.name.startswith("PS")]
    text += ["## 测验", ""]
    for q in sorted(set(f.stem.split()[0] for f in of("Quiz"))):
        files = [f for f in of("Quiz") if f.stem.split()[0] == q]
        files.sort(key=lambda f: ("正式" in f.stem, "解答" in f.stem))
        text += [
            "- "
            + q
            + "　"
            + " · ".join(entry(f, f.stem[len(q) :].strip() or q) for f in files)
        ]
    text += [
        "- " + entry(f)
        for f in md
        if f.relative_to(r).parts[0] not in FOLDERS.values()
    ]
    sections = "\n".join(text).strip()
    import re

    sections = re.sub(r"(?m)^## [^\n]+\n\n(?=## |\Z)", "", sections + "\n\n").strip()
    write(page, sections + "\n")
