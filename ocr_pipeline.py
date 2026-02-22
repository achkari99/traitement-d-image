import re
from calendar import monthrange
from datetime import date, datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np


DATE_DMY_REGEX = re.compile(r"\b(\d{1,2})[\/\-. ](\d{1,2})[\/\-. ](\d{2,4})\b")
DATE_YMD_REGEX = re.compile(r"\b(\d{4})[\/\-. ](\d{1,2})[\/\-. ](\d{1,2})\b")
DATE_COMPACT_DMY_REGEX = re.compile(r"\b(\d{2})(\d{2})(\d{4})\b")
DATE_STRICT_4Y_DMY_REGEX = re.compile(r"\b(\d{2})[\/\-. ](\d{2})[\/\-. ](\d{4})\b")
KEYWORD_REGEX = re.compile(r"(dlc|exp|expiry|best\s*before|use\s*by)", re.IGNORECASE)
EXPIRY_HINT_REGEX = re.compile(
    r"(exp|expiry|expire|best\s*before|use\s*by|bb|dlc)",
    re.IGNORECASE,
)
MFG_HINT_REGEX = re.compile(
    r"(mfg|mfd|manufact|packed|packaging|prod(\.|uct)?)",
    re.IGNORECASE,
)
_EASYOCR_READERS = {}


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 20, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    binary = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return binary


def preprocess_dot_matrix(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 7, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    # Unsharp-style kernel for tiny dot text.
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(contrast, -1, sharpen_kernel)
    _, otsu = cv2.threshold(
        sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    inv = cv2.bitwise_not(otsu)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=1)
    return [otsu, inv, closed]


def build_image_variants(image):
    binary = preprocess_image(image)
    inv = cv2.bitwise_not(binary)
    upscaled = cv2.resize(
        binary, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
    )
    dot_variants = preprocess_dot_matrix(image)
    upscaled_original = cv2.resize(
        image, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC
    )
    return [image, upscaled_original, binary, inv, upscaled] + dot_variants


def build_regions(image):
    h, w = image.shape[:2]
    top_35 = image[0 : max(1, int(h * 0.35)), 0:w]
    top_50 = image[0 : max(1, int(h * 0.50)), 0:w]
    center_box = image[
        int(h * 0.25) : max(int(h * 0.75), int(h * 0.25) + 1),
        int(w * 0.20) : max(int(w * 0.80), int(w * 0.20) + 1),
    ]
    stamp_roi = detect_circular_stamp_roi(image)
    regions = [top_35, top_50, center_box]
    if stamp_roi is not None:
        regions.insert(0, stamp_roi)
    regions.append(image)
    return regions


def detect_circular_stamp_roi(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)
    h, w = gray.shape[:2]
    min_r = max(18, int(min(h, w) * 0.08))
    max_r = max(min_r + 2, int(min(h, w) * 0.45))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min(h, w) // 4),
        param1=110,
        param2=26,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None

    circles = np.round(circles[0, :]).astype(int)
    cx0, cy0 = w // 2, h // 2

    def score(c):
        x, y, r = c
        dist = abs(x - cx0) + abs(y - cy0)
        return r * 2 - dist * 0.02

    x, y, r = max(circles, key=score)
    pad = int(r * 0.35)
    x1 = max(0, x - r - pad)
    y1 = max(0, y - r - pad)
    x2 = min(w, x + r + pad)
    y2 = min(h, y + r + pad)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return image[y1:y2, x1:x2]


def _normalize_year(year_value: int) -> int:
    # Thai Buddhist Era year (BE) -> Gregorian year (AD).
    # Example: 2563 BE == 2020 AD.
    if 2400 <= year_value <= 2700:
        return year_value - 543
    if year_value < 100:
        return 2000 + year_value if year_value <= 69 else 1900 + year_value
    return year_value


def _ocr_digit_normalize(text: str) -> str:
    table = str.maketrans(
        {
            "O": "0",
            "o": "0",
            "I": "1",
            "l": "1",
            "S": "5",
            ",": ".",
            "_": "-",
        }
    )
    return text.translate(table)


def parse_date_candidate(
    day: str, month: str, year: str, allow_correction: bool = False
) -> Optional[date]:
    try:
        d = int(day)
        m = int(month)
        y = _normalize_year(int(year))
        parsed = date(y, m, d)
        return parsed
    except ValueError:
        if not allow_correction:
            return None

        try:
            d = int(day)
            m = int(month)
            y = _normalize_year(int(year))
        except ValueError:
            return None

        # OCR sometimes swaps day/month.
        if 1 <= d <= 12 and 1 <= m <= 31:
            try:
                return date(y, d, m)
            except ValueError:
                pass

        # OCR often creates impossible dates like 31/06/yyyy. Clamp day to month max.
        if 1 <= m <= 12 and 1 <= d <= 31:
            max_day = monthrange(y, m)[1]
            d = min(d, max_day)
            try:
                return date(y, m, d)
            except ValueError:
                return None

        return None


def _extract_from_patterns(text: str) -> Optional[date]:
    normalized = _ocr_digit_normalize(text)

    for match in DATE_DMY_REGEX.finditer(normalized):
        parsed = parse_date_candidate(match.group(1), match.group(2), match.group(3))
        if parsed:
            return parsed

    for match in DATE_YMD_REGEX.finditer(normalized):
        parsed = parse_date_candidate(match.group(3), match.group(2), match.group(1))
        if parsed:
            return parsed

    for match in DATE_COMPACT_DMY_REGEX.finditer(normalized):
        parsed = parse_date_candidate(match.group(1), match.group(2), match.group(3))
        if parsed:
            return parsed

    return None


def _extract_all_dates(text: str, allow_correction: bool = False) -> List[Tuple[date, int, int]]:
    normalized = _ocr_digit_normalize(text)
    candidates: List[Tuple[date, int, int]] = []

    for match in DATE_DMY_REGEX.finditer(normalized):
        parsed = parse_date_candidate(
            match.group(1), match.group(2), match.group(3), allow_correction=allow_correction
        )
        if parsed:
            candidates.append((parsed, match.start(), match.end()))

    for match in DATE_YMD_REGEX.finditer(normalized):
        parsed = parse_date_candidate(
            match.group(3), match.group(2), match.group(1), allow_correction=allow_correction
        )
        if parsed:
            candidates.append((parsed, match.start(), match.end()))

    for match in DATE_COMPACT_DMY_REGEX.finditer(normalized):
        parsed = parse_date_candidate(
            match.group(1), match.group(2), match.group(3), allow_correction=allow_correction
        )
        if parsed:
            candidates.append((parsed, match.start(), match.end()))

    return candidates


def _score_candidate_context(text: str, start: int, end: int) -> int:
    lower = _ocr_digit_normalize(text).lower()
    window_start = max(0, start - 24)
    window_end = min(len(lower), end + 24)
    ctx = lower[window_start:window_end]

    score = 0
    if EXPIRY_HINT_REGEX.search(ctx):
        score += 10
    if MFG_HINT_REGEX.search(ctx):
        score -= 10
    return score


def _score_date_plausibility(candidate: date) -> int:
    today = date.today()
    if candidate.year > today.year + 8:
        return -30
    if candidate.year < today.year - 20:
        return -12

    delta_days = abs((candidate - today).days)
    if delta_days <= 365:
        return 6
    if delta_days <= 365 * 3:
        return 3
    if delta_days <= 365 * 6:
        return 1
    return -5


def _pick_best_date_from_text(text: str, allow_correction: bool = False) -> Optional[date]:
    candidates = _extract_all_dates(text, allow_correction=allow_correction)
    if not candidates:
        return None

    # User rule: when multiple dates exist, DLC should be the bigger (latest) one.
    return max(parsed for parsed, _, _ in candidates)


def extract_date_from_text(text: str, lines: Optional[List[str]] = None) -> Optional[date]:
    if lines:
        all_line_dates: List[date] = []

        # Keep neighboring expiry blocks first, but still collect all dates.
        for i, line in enumerate(lines):
            if EXPIRY_HINT_REGEX.search(line):
                block_parts = [line]
                if i + 1 < len(lines):
                    block_parts.append(lines[i + 1])
                if i - 1 >= 0:
                    block_parts.append(lines[i - 1])
                block = " ".join(block_parts)
                for parsed, _, _ in _extract_all_dates(block, allow_correction=True):
                    all_line_dates.append(parsed)

            for parsed, _, _ in _extract_all_dates(line, allow_correction=True):
                all_line_dates.append(parsed)

        if all_line_dates:
            return max(all_line_dates)

    parsed_merged = _pick_best_date_from_text(text, allow_correction=True)
    if parsed_merged:
        return parsed_merged

    # Final fallback for dot-matrix stamps: strict DD.MM.YYYY style.
    normalized = _ocr_digit_normalize(text)
    best_strict = None
    for m in DATE_STRICT_4Y_DMY_REGEX.finditer(normalized):
        parsed = parse_date_candidate(
            m.group(1), m.group(2), m.group(3), allow_correction=True
        )
        if not parsed:
            continue
        if best_strict is None or parsed > best_strict:
            best_strict = parsed
    if best_strict:
        return best_strict

    return None


def _resolve_easyocr_gpu(prefer_gpu: bool) -> bool:
    if not prefer_gpu:
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def run_easyocr(image, prefer_gpu: bool = True) -> Tuple[List[str], str]:
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError(
            "EasyOCR is not installed. Install with: pip install easyocr"
        ) from exc

    use_gpu = _resolve_easyocr_gpu(prefer_gpu)
    if prefer_gpu and not use_gpu:
        print("CUDA indisponible: EasyOCR bascule sur CPU.")
    reader = _EASYOCR_READERS.get(use_gpu)
    if reader is None:
        reader = easyocr.Reader(["en"], gpu=use_gpu)
        _EASYOCR_READERS[use_gpu] = reader
    raw = reader.readtext(image, detail=0, paragraph=False)
    lines = [line.strip() for line in raw if line and line.strip()]
    merged = "\n".join(lines)
    return lines, merged


def run_tesseract(image) -> Tuple[List[str], str]:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract is not installed. Install with: pip install pytesseract"
        ) from exc

    text = pytesseract.image_to_string(image)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    merged = "\n".join(lines)
    return lines, merged


def run_tesseract_numeric(image) -> Tuple[List[str], str]:
    try:
        import pytesseract
    except ImportError:
        return [], ""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    enlarged = cv2.resize(gray, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(enlarged, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(binary)

    configs = [
        "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789./-",
        "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789./-",
        "--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789./-",
    ]

    lines: List[str] = []
    for img in (binary, inv):
        for cfg in configs:
            try:
                txt = pytesseract.image_to_string(img, config=cfg)
            except Exception:
                continue
            for line in txt.splitlines():
                s = line.strip()
                if s and s not in lines:
                    lines.append(s)

    merged = "\n".join(lines)
    return lines, merged


def extract_text_and_expiry(image, engine: str = "easyocr", prefer_gpu: bool = True):
    if engine not in {"easyocr", "tesseract"}:
        raise ValueError("Unsupported OCR engine. Use 'easyocr' or 'tesseract'.")

    all_lines: List[str] = []
    regions = build_regions(image)

    # Priority pass: try top crop regions first because expiry dates are often printed near the lid/top edge.
    for region in regions:
        region_lines: List[str] = []
        variants = build_image_variants(region)
        for variant in variants:
            if engine == "easyocr":
                lines, _ = run_easyocr(variant, prefer_gpu=prefer_gpu)
                t_lines, _ = run_tesseract_numeric(variant)
                for t_line in t_lines:
                    if t_line not in lines:
                        lines.append(t_line)
            else:
                lines, _ = run_tesseract(variant)

            for line in lines:
                if line not in region_lines:
                    region_lines.append(line)
                if line not in all_lines:
                    all_lines.append(line)

        region_text = "\n".join(region_lines)
        expiry_date = extract_date_from_text(region_text, region_lines)
        if expiry_date:
            return {
                "text_lines": all_lines,
                "full_text": "\n".join(all_lines),
                "expiry_date": expiry_date.isoformat(),
                "processed_at": datetime.now().isoformat(timespec="seconds"),
            }

    merged = "\n".join(all_lines)
    expiry_date = extract_date_from_text(merged, all_lines)
    return {
        "text_lines": all_lines,
        "full_text": merged,
        "expiry_date": expiry_date.isoformat() if expiry_date else None,
        "processed_at": datetime.now().isoformat(timespec="seconds"),
    }
