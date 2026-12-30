from course import *
from support import link, code_notes
from catalogue import course_index
from urllib.parse import unquote
import collections, shutil

FIG = re.compile(
    r"\[\[FIG\s*[:：]\s*(\d+)[,， ]+\s*(\d+)[,， ]+\s*(\d+)[,， ]+\s*(\d+)\s*[|｜]([^\n]*?)\]\]",
    re.I,
)


def compact(t):
    t = t.replace("\r", "").strip()
    t = re.sub(
        r"(?m)^([ \t]*(?:[-+*] |\d+[.)] )[^\n]+)\n\n(?=[ \t]*(?:[-+*] |\d+[.)] ))",
        r"\1\n",
        t,
    )
    t = re.sub(
        r'(?m)^([ \t]*- [^\n]+)\n( +<span style="display:inline-block;width:100%;text-align:center")',
        lambda m: m[1].rstrip() + "  \n" + m[2],
        t,
    )
    return t


def merge(prev, t, kind):
    if not prev or not t:
        return prev + t
    a = prev.splitlines()[-1]
    b = t.splitlines()[0]
    if (
        kind in ("Notes", "Paper")
        and not a.startswith(("#", "|", "!", "$", "$\\", "图 ", "表 "))
        and re.search(r"[A-Za-z\u4e00-\u9fff，、（]$", a)
    ):
        # Keep a floating picture or table outside the sentence it interrupts.
        floatblock = re.match(
            r"^(?:!\[|\*\*AR–GARCH 模型结果).+?\n\n(?:\*{0,2}图\s*\d+[：:　].*?)\n\n(?=[\u4e00-\u9fffA-Za-z（])",
            t,
            re.S,
        )
        if floatblock:
            tail = t[floatblock.end() :]
            blocks = prev.split("\n\n")
            prev = "\n\n".join(blocks[:-1] + [floatblock[0].strip(), blocks[-1]])
            t = tail
            b = tail.splitlines()[0]
        if re.match(r"^[a-zA-Z\u4e00-\u9fff，（]|^\$(?!\$)", b):
            gap = " " if re.search(r"[A-Za-z]$", a) or re.match(r"[$a-zA-Z]", b) else ""
            return prev + gap + t.lstrip()
    if a.startswith("|") and b.startswith("|"):
        head = prev.split("\n\n")[-1].splitlines()[0]
        if head.replace(" ", "") == b.replace(" ", "") and re.match(
            r"^\|[\s|:-]+\|", t.split("\n")[1] if "\n" in t else ""
        ):
            return prev + "\n" + t.split("\n", 2)[-1]
    if re.match(r"^\s*(?:- |\d+\. )", a) and re.match(r"^\s*(?:- |\d+\. )", b):
        return prev + "\n" + t
    if (
        kind != "Slides"
        and re.match(r"^[\u4e00-\u9fff，。；]", b)
        and not re.match(r"^[|#~!\x60<]", a)
        and re.search(r"[\u4e00-\u9fff，、（]$", a)
        and not re.match(r"^(图|表)\s*\d", b)
        and not re.match(r"^(图|表)\s*\d", a)
    ):
        return prev + t
    return prev + "\n\n" + t


def safe(x):
    return re.sub(r'[\\/:*?"<>|]+', " ", x).strip(". ")[:95]


def names(record, meta, first):
    kind = record["kind"]
    raw = record["name"]
    stem = Path(raw if type(raw) == str else raw[-1]).stem
    if kind == "Slides" and (m := re.search(r"_L(\d+)_", stem)):
        idx = int(m[1])
        tag = f"L{idx:02}"
        titles = meta.get("Slides", [])
        return (
            kind,
            tag,
            tag + " " + (titles[idx] if idx < len(titles) else safe(first)),
        )
    if kind == "Notes":
        return (
            kind,
            "N" + record["key"][:6],
            meta.get("Notes", {}).get(stem.split("Lecture_Note_")[-1], safe(first)),
        )
    if kind == "Assignment" and (m := re.search(r"PSet(\d+)", stem)):
        i = m[1]
        tag = f"PS{int(i):02}"
        return (
            kind,
            tag,
            tag
            + (" 解答" if "Solution" in stem else " 作业")
            + (" " + meta["Assignment"][i] if i in meta.get("Assignment", {}) else ""),
        )
    if kind == "Quiz" and (m := re.search(r"Quiz(\d+)", stem)):
        tag = f"Q{int(m[1]):02}"
        return (
            kind,
            tag,
            tag
            + (" 样卷" if "Sample" in stem else " 正式测验")
            + ("解答" if "Solution" in stem else ""),
        )
    if kind == "Paper":
        return (
            "Assignment",
            "Paper" + record["key"][:6],
            meta.get("Paper", {}).get(stem + ".pdf", safe(first)),
        )
    return kind, record["key"][:8], safe(first)


def crop(p, nums):
    w, h = p.rect.width, p.rect.height
    region = pdf.Rect(*[v * [w, h][j % 2] / 1000 for j, v in enumerate(nums)])
    if region.is_empty or not p.rect.intersects(region):
        raise ValueError(nums)
    candidates = []
    for img in p.get_image_info():
        b = pdf.Rect(img["bbox"])
        if not 0.008 * w * h < b.get_area() < 0.91 * w * h:
            continue
        score = (region & b).get_area() / (region | b).get_area()
        if score > 0.53:
            candidates.append((score, b))
    if candidates:
        return max(candidates, key=lambda x: x[0])[1] & p.rect, "pdf"
    return (region + (-w * 0.009, -h * 0.012, w * 0.009, h * 0.012)) & p.rect, "region"


def join_panels(t, p):
    # A single embedded plate may be identified as several adjacent plots.
    def pair(m):
        a, b = FIG.findall(m[0])
        left, top, right, bottom = map(int, a[:4])
        x, y, z, v = map(int, b[:4])
        if x < right - 35 or x > right + 75 or abs(top - y) > 90:
            return m[0]
        nums = [left, min(top, y), max(right, z), max(bottom, v)]
        if crop(p, nums)[1] != "pdf":
            return m[0]
        return "[[FIG:" + ",".join(map(str, nums)) + "|" + a[-1] + "与" + b[-1] + "]]"

    return re.sub(FIG.pattern + r"\s*" + FIG.pattern, pair, t)


def overlay_subset(doc, i):
    if i >= len(doc):
        return False
    a, b = doc[i - 1], doc[i]
    x, y = a.get_text(), b.get_text()
    num = re.search(r"(?m)^\d+/\d+\s*$", x)
    if not num or not re.search(r"(?m)^" + re.escape(num[0].strip()) + r"\s*$", y):
        return False
    short = lambda t: re.sub(r"\s+", "", re.sub(r"(?ms)^\d+/\d+\s*$.*", "", t))
    # A slide build can be dropped only if the next frame contains all of it.
    return short(y).startswith(short(x)) and all(
        info["bbox"][1] < 2 for info in a.get_image_info()
    )


def piotroski(rows):
    pages = {}
    notes = []
    for row in rows:
        i = row["page"]
        t = row["md"].strip()
        t = re.sub(r"(?m)^(#+) \*\*(.+)\*\*$", r"\1 \2", t)
        t = (
            t.replace("热门股", "魅力股")
            .replace("“热门”", "“魅力股”")
            .replace("“价值”", "“价值股”")
        )
        t = (
            t.replace("价值型／成长型", "价值股／魅力股")
            .replace("价值／成长", "价值股／魅力股")
            .replace("成长股", "魅力股")
            .replace("成长型", "魅力股")
            .replace("价值型", "价值股")
        )
        if i == 7:
            t = t.replace(r"\approx E[", r"\approx \mathbf{E}[")
        if i in [7, 9, 10, 12, 16, 17, 19, 22, 24] and "\n|" in t:
            t = FIG.sub("", t)
        if i in (9, 16):
            t = t.removesuffix("*（续）*")
        if i in (10, 17):
            t = t.split("*（续）*", 1)[1]
        notes += re.findall(r"(?m)^\[\^\d+\]:.*", t)
        t = re.sub(r"(?m)^\[\^\d+\]:.*", "", t).strip()
        pages[i] = re.sub(r"\n{3,}", "\n\n", t)
    start, credits = pages[1].split("\n\n---\n\n")
    top, para = start.split("\n\n大量文献", 1)
    pages[1] = top + "\n\n" + credits + "\n\n大量文献" + para
    # Place a floating table after the paragraph that refers to it.
    a, tab = pages[9].split("\n\n**表 1**", 1)
    tab2, tail = pages[10].rsplit("\n\n", 1)
    pages[9] = a + tail
    pages[10] = "**表 1**" + tab + "\n\n" + tab2
    pages[9], end = pages[9].rsplit(" 同样，在", 1)
    assert not end
    pages[11] = "同样，在" + pages[11]
    for left, right in [(11, 13), (15, 18), (21, 23), (23, 25)]:
        end, rest = pages[right].split("\n\n", 1)
        if left == 23:
            assert pages[left].endswith("这些") and end.startswith("在控制")
            pages[left] = pages[left][:-2]
        pages[left] += end
        pages[right] = rest
    for k, marker in [(13, "20.76%"), (27, "各组合各自的构建时点")]:
        block, tail = pages[k + 1].split("\n\n" + marker, 1)
        continuation, rest = (marker + tail).split("\n\n", 1)
        pages[k] += " " + continuation if k == 13 else continuation
        pages[k + 1] = block + "\n\n" + rest
    pages[3] += " Wurgler"
    pages[4] = pages[4].removeprefix("Wurgler")
    pages[4] += " 百分位数、"
    pages[5] = pages[5].removeprefix("百分位数、")
    pages[20] += "（REV），"
    pages[21] = pages[21].removeprefix("（REV），")
    pages[28] += " 和 Sloan"
    pages[29] = pages[29].removeprefix("和 Sloan")
    pages[30] = pages[30].replace(
        "以如下指标的变化来衡量", "以长期债务与总资产之比的变化来衡量。"
    )
    pages[31] = pages[31].removeprefix("长期债务与总资产之比。")
    pages[32] = (
        pages[32]
        .replace("## 附录 2\n\n## 样本筛选", "## 附录 2　样本筛选")
        .replace("### 参考文献", "## 参考文献")
    )
    pages[35] += "\n\n" + "\n\n".join(notes)
    assert len(notes) == 17
    for row in rows:
        row["md"] = pages[row["page"]]


def main(r, d):
    src, pdfs, papers = configure(r, d)
    catalog = js(d / "inventory.json")
    meta = js(d / "titles.json")
    patch = js(d / "fixes.json") if (d / "fixes.json").exists() else {}
    sections = js(d / "sections.json") if (d / "sections.json").exists() else {}
    stage = d / "stage"
    made = {}
    report = []
    issues = []
    figures = []

    def write(f, data):
        target = stage / f.relative_to(r)
        assert target.resolve().is_relative_to(stage.resolve())
        if f.relative_to(r).as_posix() in made and f.suffix == ".md":
            raise ValueError("Duplicate output: " + str(f))
        if isinstance(data, str):
            data = data.encode("utf8")
        if not target.exists() or target.read_bytes() != data:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        made[f.relative_to(r).as_posix()] = digest(target)

    code_notes(r, src, write)
    for item in catalog:
        key = item["key"]
        kind = item["kind"]
        nm = item["name"]
        if isinstance(nm, list):
            f = next(f for f, v in papers.items() if v == nm)
        else:
            f = r / nm
        assert digest(f)[:16] == key
        if key in FROZEN:
            continue
        rows = []
        for gr in item["groups"]:
            path = d / key / str(gr[0]) / "output.json"
            if not valid(path, gr):
                break
            rows += js(path)["pages"]
        if len(rows) != item["total"]:
            continue
        if key == "0aa232ceaac997ab":
            piotroski(rows)
        folder, tag, title = names(
            item, meta, rows[0]["md"].splitlines()[0].lstrip("# *") or f.stem
        )
        out = r / FOLDERS[folder]
        if kind == "Paper":
            group = next((s for s in Path(nm[0]).parts if re.fullmatch(r"PS\d+",s)),None)
            if group:
                out /= f"PS{int(group[2:]):02}"
        elif kind == "Assignment" and tag.startswith("PS"):
            out /= tag
        elif kind == "Quiz" and tag.startswith("Q"):
            out /= "Quiz" + tag[1:]
        dest = out / (title + ".md")
        if dest.relative_to(r).as_posix() in made:
            raise ValueError("duplicate destination " + str(dest))
        txt = ""
        prevfig = None
        lasthead = ""
        section = 0
        sub = 0
        headingcount = 0
        with pdf.open(f) as doc:
            assert len(rows) == len(doc)
            lecture_notes = (
                kind == "Notes"
                and item["toc"]
                and "STA4020" in doc[0].get_text()
                and "Chuan Shi" in doc[0].get_text()
                and "© 2024" in (doc[0].get_text() + doc[1].get_text())
                and "Fall 2026" in doc[0].get_text()
                and "Contents" in doc[0].get_text()
            )
            if lecture_notes:
                txt = "*STA4020 · 金融市场统计建模 · 2026 年秋季*  \n石川（Chuan Shi） · 香港中文大学（深圳）数据科学学院 · cshi@cuhk.edu.cn"
            for i, row in enumerate(rows, 1):
                p = doc[i - 1]
                t = compact(row["md"])
                if lecture_notes and i < item["toc"][0][2]:
                    continue
                k = key + ":" + str(i)
                for x, y in patch.get(k, []):
                    if x not in t:
                        raise ValueError((k, x[:40]))
                    t = t.replace(x, y)
                if (
                    not t
                    and len(p.get_text().strip()) > 110
                    and "Contents" not in p.get_text()
                ):
                    issues.append((k, "empty"))
                if kind == "Slides" and overlay_subset(doc, i):
                    t = "\n".join(re.findall(r"(?m)^### .*", t))
                    if not t:
                        continue
                num = 0

                def replace_fig(m):
                    nonlocal num, prevfig
                    if (
                        kind == "Slides"
                        and i == 1
                        and re.search(r"校徽|标志|logo|校标|校名", m[5], re.I)
                    ):
                        return ""
                    num += 1
                    nums = list(map(int, m.groups()[:4]))
                    rect, rule = crop(p, nums)
                    name = f"{key[:6]}-{i:03}-{num}.png"
                    path = r / PICTURES / tag / name
                    target = stage / path.relative_to(r)
                    coords = d / key / (name + ".json")
                    rc = list(rect)
                    if target.exists() and coords.exists() and js(coords) == rc:
                        data = target.read_bytes()
                    else:
                        data = p.get_pixmap(matrix=pdf.Matrix(3, 3), clip=rect).tobytes(
                            "png"
                        )
                        dump(coords, rc)
                    fp = hashlib.sha256(data).hexdigest()
                    figures.append([k, rule, name, list(map(round, rect))])
                    if prevfig and prevfig == (fp, i - 1):
                        prevfig = (fp, i)
                        return ""
                    prevfig = (fp, i)
                    write(path, data)
                    label = re.sub(
                        r"[\[\]|\n]",
                        " ",
                        m[5].replace("$", "").replace("[0,1]", "［0,1］"),
                    ).strip()
                    return "!" + link(dest, path, label or "图")

                if t.count("[[FIG:") > 1:
                    t = join_panels(t, p)
                t = FIG.sub(replace_fig, t).strip()
                if "[[FIG" in t:
                    issues.append((k, "badFigure"))
                if num == 0 and i > 1:
                    images = [
                        x
                        for x in p.get_image_info()
                        if (b := pdf.Rect(x["bbox"])).get_area()
                        > 0.07 * p.rect.get_area()
                        and b.get_area() < 0.90 * p.rect.get_area()
                    ]
                    if images:
                        issues.append([k, "image?", len(t)])
                if re.search(
                    r"<(?!/?(?:span|br|sup|sub|em|strong)\b)[a-zA-Z]+\b[^<>]{0,50}>", t
                ):
                    issues.append([k, "markup?"])
                if kind == "Slides":
                    toc = next(
                        (
                            v
                            for v in item["toc"]
                            if v[0] == 1
                            and v[2] == i
                            and "Table of Contents" in p.get_text()
                        ),
                        None,
                    )
                    if i == 1:
                        t = re.sub("^# (.+)", r"**\1**", t)
                        if (
                            "STA4020" in p.get_text()
                            and "Chuan Shi" in p.get_text()
                            and "Fall 2026" in p.get_text()
                            and len(p.get_text()) < 240
                        ):
                            t = (
                                t.splitlines()[0]
                                + "\n\n*STA4020 · 金融市场统计建模*  \n**石川（Chuan Shi）** · 香港中文大学（深圳）数据科学学院 · 2026 年秋季"
                            )
                    if toc:
                        section += 1
                        sub = 0
                        lasthead = ""
                        if "\n" in t:
                            issues.append((k, "toc", t[:62]))
                        t = (
                            "## "
                            + str(section)
                            + ". "
                            + re.sub(r"^\d+[.、．]?\s*", "", t.lstrip("# ")).strip()
                        )
                    elif i == len(rows) and "Questions?" in p.get_text():
                        t = re.sub(r"(?m)^#+ .*\n*", "", t)
                    else:

                        def subhead(m):
                            nonlocal lasthead, sub, headingcount
                            heading = re.sub(
                                r"^\d+(?:\.\d+)*[.、． ]+\s*", "", m[1]
                            ).strip()
                            if heading == lasthead and lasthead:
                                return ""
                            lasthead = heading
                            if key[:5] in sections and i not in sections[key[:5]]:
                                return "**" + heading.replace("**", "") + "**"
                            sub += 1
                            headingcount += 1
                            return (
                                f"### {section}.{sub} " + heading
                                if section
                                else "### " + heading
                            )

                        t = re.sub(r"(?m)^#{2,4} (.+)", subhead, t).strip()
                    cnt = p.get_text().count("•") if not overlay_subset(doc, i) else 0
                    actual = len(re.findall(r"(?m)^- ", t))
                    if cnt != actual and cnt:
                        issues.append([k, "bullets", cnt, actual])
                elif i == 1:
                    t = re.sub(r"^# ([^\n]+)", r"**\1**", t)
                t = re.sub(
                    r"\*\*[^*\n]+\*\*",
                    lambda m: (
                        m[0]
                        + (
                            " "
                            if m[0][-3] in "：）】。，“”》！？"
                            and re.match(
                                r"[\u4e00-\u9fffA-Za-z0-9]", t[m.end() : m.end() + 1]
                            )
                            else ""
                        )
                    ),
                    t,
                )
                if lecture_notes:
                    t = re.sub(
                        r"(?m)^#{1,6} (\d+(?:\.\d+)*)\.?[ \t]+",
                        lambda m: (
                            "#" * min(6, 2 + m[1].count("."))
                            + " "
                            + m[1]
                            + (". " if "." not in m[1] else " ")
                        ),
                        t,
                    )
                if k == "f2582a3ace25b95f:21":
                    block, t = t.split("纳入指示变量。", 1)
                    txt = txt.replace("## 5. 示例", block + "## 5. 示例")
                    t = "纳入指示变量。" + t
                if k == "e280384b4b56019f:17":
                    block, t = t.split("比英国和法国", 1)
                    txt = txt.replace(
                        "首先，假设我们只有一个观点",
                        block + "首先，假设我们只有一个观点",
                    )
                    t = "比英国和法国" + t
                txt = merge(txt, t, kind)
            if kind == "Notes":
                source_ids = [
                    w[4][1:-1]
                    for p in doc
                    for w in p.get_text("words")
                    if w[2] > p.rect.width * 0.90 and re.fullmatch(r"\(\d+\)", w[4])
                ]
                output_ids = re.findall(r"\\tag\{(\d+)\}", txt)
                if source_ids != output_ids:
                    issues.append([key, "equations", source_ids, output_ids])
                main_heads = re.findall(r"(?m)^## (\d+)[. ]", txt)
                expected = sum(entry[0] == 1 for entry in item["toc"])
                if expected and expected != len(main_heads):
                    issues.append([key, "main chapters", expected, len(main_heads)])
            report.append([key, title, len(rows), section, headingcount, len(txt)])
        if kind == "Slides" and (
            section == 0 or section != len([v for v in item["toc"] if v[0] == 1])
        ):
            issues.append([key, "sections", section])
        suffix = []
        if kind == "Assignment":
            suffix = [
                link(dest, q)
                for q in sorted(f.parent.iterdir())
                if q in src and q.suffix not in (".pdf", ".ipynb", ".py")
            ]
            if "Solution" in f.name:
                suffix.extend(
                    link(dest, r / path, Path(path).stem)
                    for path in made
                    if Path(path).parent == dest.parent.relative_to(r) and "代码" in path
                )
        if kind == "Paper":
            original = r / SOURCE / "配套论文" / Path(nm[-1]).name
            write(original, f.read_bytes())
        else:
            original = f
        if lecture_notes:
            txt += "\n\n© 2024–2026 Chuan Shi。保留所有权利。本资料仅供香港中文大学（深圳）本课程的选课学生使用。未经作者同意，严禁再分发或发表。"
        if (
            kind == "Slides"
            and "STA4020" in f.name
            and "Chuan Shi" in txt
            and "2026 年秋季" in txt
        ):
            suffix.append(
                "*© 2024–2026 Chuan Shi · 香港中文大学（深圳）数据科学学院 · "
                + link(dest, original, "英文课件")
                + "*"
            )
        else:
            suffix.append(
                link(dest, original, "英文讲义" if kind == "Notes" else "英文原件")
            )
        txt = (
            re.sub(r"\n{3,}", "\n\n", txt).strip() + "\n\n" + " · ".join(suffix) + "\n"
        )
        write(dest, txt)
    course_index(r, src, made, write, meta)
    dump(d / "products.json", made)
    dump(d / "quality.json", dict(report=report, issues=issues, figures=figures))
    print(
        len(report),
        "PDFs",
        len(made),
        "files",
        len(issues),
        "checks",
        len(figures),
        "figures",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
