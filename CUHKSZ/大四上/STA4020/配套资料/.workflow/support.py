import ast, base64, json, re, os, hashlib, zipfile, csv, io
from pathlib import Path
from urllib.parse import quote
from course import js, FOLDERS, PICTURES


def link(src, dest, title=None):
    return (
        "["
        + (title or dest.name)
        + "]("
        + quote(Path(os.path.relpath(dest, src.parent)).as_posix(), safe="/._-")
        + ")"
    )


def txt(x):
    return "".join(x) if isinstance(x, list) else x


def executable(code):
    t = ast.parse(code)
    for node in ast.walk(t):
        if (
            isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
            )
            and ast.get_docstring(node) is not None
        ):
            node.body[0].value.value = ""
    return ast.dump(t)


def translate_code(code, translations):
    s = code
    for a, b in translations.items():
        if a.startswith("# "):
            s = s.replace(a, b)
    for x in re.findall('"""(.*?)"""', s, re.S):
        if "Minimize portfolio variance" in x:
            s = s.replace(
                x,
                """\n    在以下约束下最小化投资组合方差：
        weights @ mean = target
        weights.sum() = 1

    允许卖空。

    参数
    ----
    mean : 类数组，形状为 (N,)
        以小数表示的预期简单收益率。
    covariance : 类数组，形状为 (N, N)
        收益率协方差矩阵。
    target : float
        同一频率下的目标预期收益率。

    返回值
    ------
    weights : ndarray，形状为 (N,)
    """,
            )
        elif "Independent double sorting" in x:
            s = s.replace(
                x,
                """\n    独立双重排序：F 分数组别 × 账面市值比组别。
    各组合按形成日市值加权计算收益率。
    若某组在形成日 t 没有股票，则将其 t+1 期收益率设为 0。
    """,
            )
        elif "Newey-West standard error" in x:
            s = s.replace(
                x,
                """\n    计算 x 的样本均值的 Newey-West 标准误。
    x：一维月收益率数组。
    max_lag：最大滞后阶数，默认为 3。
    """,
            )
    assert executable(code) == executable(s)
    return s


def code_notes(r, src, write):
    tr = js(Path(__file__).with_name("code-zh.json"))
    for f in src:
        if f.suffix.lower() not in [".py", ".ipynb"]:
            continue
        m = re.search(r"PS(\d+)", str(f.parent))
        if not m:
            raise ValueError(
                "Check assignment identifier before mapping code: " + str(f)
            )
        i = int(m[1])
        tag = f"PS{i:02}"
        folder = r / FOLDERS["Assignment"] / tag
        if f.suffix == ".py":
            dest = folder / (tag + " 辅助函数 " + f.stem + ".md")
            write(
                dest,
                "~~~python\n"
                + translate_code(f.read_text(encoding="utf-8-sig"), tr).rstrip()
                + "\n~~~\n\n"
                + link(dest, f)
                + "\n",
            )
            continue
        q = re.search("Problem([0-9]+)", f.name)
        if not q:
            raise ValueError("Check problem number before mapping notebook: " + str(f))
        q = q[1]
        dest = folder / (tag + " 第 " + q + " 题参考代码.md")
        obj = js(f)
        chunks = []
        count = 0
        for c in obj["cells"]:
            s = txt(c["source"]).strip("\n")
            if not s and not c.get("outputs"):
                continue
            if c["cell_type"] == "markdown":
                chunks.append(tr.get(s, s))
                continue
            if c["cell_type"] != "code":
                raise ValueError("Review non-code notebook cell: " + str(f))
            translated = translate_code(s, tr)
            chunks.append("~~~python\n" + translated + "\n~~~")
            for o in c.get("outputs", []):
                data = o.get("data", {})
                if data.get("image/png"):
                    count += 1
                    image = (
                        r
                        / PICTURES
                        / tag
                        / ("Q" + q + "-output-" + str(count) + ".png")
                    )
                    raw = base64.b64decode(txt(data["image/png"]))
                    assert raw.startswith(b"\x89PNG")
                    write(image, raw)
                    chunks.append("!" + link(dest, image, "第 " + q + " 题输出图"))
                else:
                    out = txt(o.get("text", data.get("text/plain", ""))).rstrip()
                    if out:
                        chunks.append("~~~text\n" + out + "\n~~~")
        chunks.append(link(dest, f, "原始 Notebook"))
        write(dest, "\n\n".join(chunks) + "\n")
