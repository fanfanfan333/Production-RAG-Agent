"""Reconstruct ruled scan tables without guessing a column from text."""
from __future__ import annotations

from itertools import groupby

from app.services.review_evidence import SCAN_REVIEW_NOTICE as REVIEW_NOTICE
from app.services.table_numbers import numeric_tokens as _numeric_tokens


def is_scanned_table(page, node) -> bool:
    """A native page number or nearby paragraph does not verify a raster table."""
    import fitz

    images = page.get_image_info()
    if not images:
        return False
    if not page.get_text().strip():
        return True
    if not node.prov:
        return False
    bbox = node.prov[0].bbox.to_top_left_origin(page.rect.height)
    region = fitz.Rect(bbox.as_tuple())
    return (any(region.intersects(image["bbox"]) for image in images)
            and not page.get_text(clip=region).strip())


def _rules(dark):
    """Require straight rules spanning most of the table bounding box."""
    def centers(counts, extent):
        selected = [i for i, count in enumerate(counts) if count >= extent * .78]
        return [
            (points[0] + points[-1]) // 2
            for _, group in groupby(enumerate(selected), lambda x: x[1] - x[0])
            if (points := [i for _, i in group])
        ]

    height, width = dark.shape
    ys = centers(dark.sum(axis=1), width)
    xs = centers(dark.sum(axis=0), height)
    if not (3 <= len(ys) <= 15 and 3 <= len(xs) <= 12):
        return None
    if (len(ys) - 1) * (len(xs) - 1) > 64:
        return None
    if any(b - a < 18 for rules in (xs, ys) for a, b in zip(rules, rules[1:])):
        return None
    if xs[-1] - xs[0] < .8 * width or ys[-1] - ys[0] < .8 * height:
        return None
    if not all(dark[max(0,y-2):y+3, max(0,x-2):x+3].any() for y in ys for x in xs):
        return None
    return ys, xs


def recover_scanned_table(page, node, reader) -> str | None:
    """Accept only bounded rectangular geometry with complete, matching numeric evidence."""
    import fitz
    import numpy as np
    from PIL import Image
    from app.services.image_understanding.table_recognizer import to_markdown

    recognize = getattr(reader, "recognize_txt", None)
    if not callable(recognize) or page.rotation or len(node.prov) != 1:
        return None
    data = node.data
    # This recovery does not guess intended spans for a truly merged table.
    if any(c.row_span != 1 or c.col_span != 1 for c in data.table_cells):
        return None
    l, t, r, b = node.prov[0].bbox.to_top_left_origin(page.rect.height).as_tuple()
    clip = fitz.Rect(l - 8, t - 8, r + 8, b + 8) & page.rect
    if clip.is_empty or clip.width * clip.height > 500_000:
        return None
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    rules = _rules(np.asarray(img.convert("L")) < 120)
    if rules is None:
        return None
    ys, xs = rules
    if len(ys) != data.num_rows + 1 or len(xs) - 1 < data.num_cols:
        return None
    # The full-page OCR supplies a second reading of each row; only geometry
    # supplies column membership. Do not accept an OCR correction that invents
    # or changes a number, sign or unit.
    original: dict[int, list] = {}
    for cell in data.table_cells:
        original.setdefault(cell.start_row_offset_idx, []).append(cell)
    grid = []
    numeric_count = 0
    for row, (y, bottom) in enumerate(zip(ys, ys[1:])):
        texts = []
        for x, right in zip(xs, xs[1:]):
            crop = img.crop((x + 5, y + 5, right - 5, bottom - 5))
            bounds = crop.convert("L").point(lambda value: 255 if value < 120 else 0).getbbox()
            if bounds is None:
                return None
            # Do not call RapidOCR.__call__(use_det=False): those options
            # mutate the shared reader and break subsequent Docling PDFs.
            result = recognize([np.asarray(crop.crop(bounds))])
            entries, scores = getattr(result, "txts", None), getattr(result, "scores", None)
            if not entries or not scores or len(entries) != 1 or len(scores) != 1 or scores[0] < .90:
                return None
            text = " ".join(entries[0].split())
            if not text:
                return None
            texts.append(text)
        observed = [value for text in texts for value in _numeric_tokens(text)]
        source = sorted(original.get(row, []), key=lambda c: c.start_col_offset_idx)
        expected = [value for cell in source for value in _numeric_tokens(cell.text)]
        if observed != expected:
            return None
        numeric_count += len(observed)
        grid.append(texts)
    return to_markdown(grid) if numeric_count else None


def mark_scanned_table_images(images, pages: set[int]) -> None:
    """Keep independent full-page OCR/VLM candidate text out of answer evidence."""
    for image in images:
        if image.page_number in pages:
            image.manual_review = True
            image.analyze_fusion = {**image.analyze_fusion, "numeric_conflict": True}
