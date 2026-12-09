"""Text extraction. Documents are treated purely as DATA: nothing in them is ever executed.
External helper programs (tesseract, poppler) are run with fixed arguments, no shell, and a timeout."""
import io
import re
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path, PurePath


class UnsupportedDocument(Exception):
    pass


TEXT_EXT = {".txt", ".md", ".csv", ".log", ".json", ".tex", ".rst", ".py"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp",
        ".tif": "image/tiff", ".tiff": "image/tiff", ".gif": "image/gif"}
SUPPORTED = "txt, md, csv, json, html, docx, xlsx, pptx, odt, epub, rtf, pdf, and images (png, jpg, webp...)"
OCR_HELP = "OCR is needed for images and scanned PDFs. In Termux run:  pkg install tesseract   (then restart NOOR X)"
MAX_PDF_OCR_PAGES = 15


def reject_dangerous_xml(data: bytes):
    if b"<!DOCTYPE" in data[:4096].upper() or b"<!ENTITY" in data[:100000].upper():
        raise UnsupportedDocument("XML with DOCTYPE/ENTITY declarations is refused (security)")


def _run(argv, timeout=60):
    try:
        return subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None


def have(tool):
    return shutil.which(tool) is not None


def module_available(name):
    import importlib.util
    return importlib.util.find_spec(name) is not None


class _Strip(HTMLParser):
    def __init__(self):
        super().__init__(); self.out = []; self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"): self.skip += 1
        if tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"): self.out.append("\n")
    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip: self.skip -= 1
    def handle_data(self, d):
        if not self.skip: self.out.append(d)


def html_to_text(raw: str) -> str:
    p = _Strip(); p.feed(raw)
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", "".join(p.out))).strip()


def _zip(data: bytes) -> zipfile.ZipFile:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise UnsupportedDocument("file is not a valid Office/zip document")
    infos = zf.infolist()
    if len(infos) > 5000 or sum(i.file_size for i in infos) > 80 * 1024 * 1024:
        raise UnsupportedDocument("archive too large or too many files (zip-bomb protection)")
    return zf


def _xml(zf, name):
    try:
        raw = zf.read(name)
    except KeyError:
        raise UnsupportedDocument(f"missing part '{name}': not a valid document")
    reject_dangerous_xml(raw)
    return ET.fromstring(raw)


def _docx(data):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = _xml(_zip(data), "word/document.xml")
    paras = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
    return "\n\n".join(x for x in paras if x.strip())


def _pptx(data):
    zf = _zip(data); a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    names = sorted((n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
    if not names:
        raise UnsupportedDocument("no slides found")
    out = []
    for i, n in enumerate(names, 1):
        paras = ["".join(t.text or "" for t in p.iter(a + "t")) for p in _xml(zf, n).iter(a + "p")]
        out.append(f"Slide {i}\n" + "\n".join(x for x in paras if x.strip()))
    return "\n\n".join(out)


def _xlsx(data):
    zf = _zip(data); m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    shared = []
    if "xl/sharedStrings.xml" in zf.namelist():
        shared = ["".join(t.text or "" for t in si.iter(m + "t")) for si in _xml(zf, "xl/sharedStrings.xml").iter(m + "si")]
    sheets = sorted((n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
    if not sheets:
        raise UnsupportedDocument("no worksheets found")
    out, budget = [], 200_000
    for i, n in enumerate(sheets, 1):
        rows = []
        for row in _xml(zf, n).iter(m + "row"):
            cells = []
            for c in row.iter(m + "c"):
                v = c.find(m + "v"); t = c.get("t")
                if t == "s" and v is not None and v.text and v.text.isdigit() and int(v.text) < len(shared):
                    cells.append(shared[int(v.text)])
                elif t == "inlineStr":
                    cells.append("".join(x.text or "" for x in c.iter(m + "t")))
                else:
                    cells.append(v.text if v is not None and v.text else "")
            budget -= len(cells)
            if any(x.strip() for x in cells):
                rows.append("\t".join(cells))
            if budget <= 0:
                break
        out.append(f"Sheet {i}\n" + "\n".join(rows))
    return "\n\n".join(out)


def _odt(data):
    t = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    root = _xml(_zip(data), "content.xml")
    paras = ["".join(p.itertext()) for p in root.iter() if p.tag in (t + "p", t + "h")]
    return "\n\n".join(x for x in paras if x.strip())


def _epub(data):
    zf = _zip(data)
    names = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
    if not names:
        raise UnsupportedDocument("no readable chapters found in epub")
    return "\n\n".join(html_to_text(zf.read(n).decode("utf-8", "replace")) for n in names)


def _rtf(data):
    s = data.decode("latin-1", "replace")
    s = re.sub(r"\{\\\*[^{}]*\}", "", s)
    s = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp1252", "replace"), s)
    s = re.sub(r"\\(par|line)\b", "\n", s)
    s = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", s)
    return re.sub(r"[{}]", "", s)


def ocr_image_file(path: Path) -> str:
    if not have("tesseract"):
        raise UnsupportedDocument(OCR_HELP)
    r = _run(["tesseract", str(path), "stdout"], timeout=90)
    if r is None or r.returncode != 0:
        hint = (r.stderr.decode("utf-8", "replace").strip().splitlines() or [""])[-1][:120] if r else "timed out"
        raise UnsupportedDocument("OCR failed on this image" + (f" ({hint})" if hint else ""))
    return r.stdout.decode("utf-8", "replace").strip()


def _image(filename, data, vision=None):
    ext = PurePath(filename).suffix.lower()
    parts, ocr_err = [], None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / ("image" + ext); f.write_bytes(data)
        try:
            t = ocr_image_file(f)
            if t: parts.append("[Text read from image by OCR]\n" + t)
        except UnsupportedDocument as e:
            ocr_err = e
    if vision:
        try:
            desc = vision(data, MIME.get(ext, "image/png"))
            if desc and desc.strip():
                parts.append("[Image description written by an AI model; may contain errors]\n" + desc.strip())
        except Exception as e:
            if not parts:
                raise UnsupportedDocument(f"vision model failed: {str(e)[:80]}")
    if not parts:
        raise ocr_err or UnsupportedDocument("no text found in this image. For photos or diagrams, connect a vision-capable model (see docs/MODELS.md)")
    return "\n\n".join(parts)


def _pdf(data):
    text, pypdf_missing = "", False
    try:
        from pypdf import PdfReader
        try:
            text = "\n\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(data)).pages).strip()
        except Exception:
            text = ""
    except ImportError:
        pypdf_missing = True
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "in.pdf"; f.write_bytes(data)
        if len(text) < 5 and have("pdftotext"):
            r = _run(["pdftotext", "-layout", str(f), "-"], timeout=90)
            if r and r.returncode == 0:
                text = r.stdout.decode("utf-8", "replace").strip()
        if len(text) < 5 and have("pdftoppm") and have("tesseract"):     # scanned PDF -> OCR first pages
            if _run(["pdftoppm", "-r", "150", "-png", "-l", str(MAX_PDF_OCR_PAGES), str(f), str(Path(d) / "pg")], timeout=180) is not None:
                pages = sorted(Path(d).glob("pg*.png"))
                body = "\n\n".join(x for x in (ocr_image_file(p) for p in pages) if x).strip()
                if len(body) >= 5:
                    text = "[Scanned PDF read by OCR, first %d pages]\n\n" % len(pages) + body

    if len(text) < 5:
        if pypdf_missing and not have("pdftotext"):
            raise UnsupportedDocument("PDF reading needs a helper. Run:  pip install pypdf   (and for scanned PDFs: pkg install poppler tesseract)")
        raise UnsupportedDocument("no readable text found in this PDF. If it is scanned, install OCR:  pkg install poppler tesseract")
    return text


def extract_text(filename: str, data: bytes, vision=None) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext in TEXT_EXT:
        text = data.decode("utf-8", errors="replace")
    elif ext in (".html", ".htm"):
        text = html_to_text(data.decode("utf-8", errors="replace"))
    elif ext in IMAGE_EXT:
        text = _image(filename, data, vision)
    else:
        fn = {".docx": _docx, ".pptx": _pptx, ".xlsx": _xlsx, ".odt": _odt, ".epub": _epub, ".rtf": _rtf, ".pdf": _pdf}.get(ext)
        if not fn:
            raise UnsupportedDocument(f"unsupported file type '{ext or 'none'}'. Supported: {SUPPORTED}")
        text = fn(data)
    text = text.replace("\x00", "").strip()
    if not text:
        raise UnsupportedDocument("no readable text found in this file")
    return text
