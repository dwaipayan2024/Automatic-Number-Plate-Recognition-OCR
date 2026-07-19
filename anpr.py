"""Automatic number-plate detection and OCR for still images.

The detector follows the classic ANPR contour workflow: grayscale image,
bilateral filtering, Canny edges, and the largest four-corner contour.  The
cropped plate is then read with Tesseract OCR.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import pytesseract


def find_plate_contour(edges: cv2.typing.MatLike) -> cv2.typing.MatLike | None:
    """Return the first large rectangular contour that can be a plate."""
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
        if len(approximation) == 4:
            return approximation
    return None


def normalize_plate_text(text: str) -> str:
    """Keep uppercase letters and digits, removing OCR whitespace/noise."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def detect_plate(image: cv2.typing.MatLike) -> tuple[cv2.typing.MatLike, cv2.typing.MatLike, cv2.typing.MatLike]:
    """Find the plate, returning its contour, grayscale crop, and edge image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)
    contour = find_plate_contour(edges)
    if contour is None:
        raise ValueError("No rectangular number plate was found in this image.")

    x, y, width, height = cv2.boundingRect(contour)
    plate = gray[y : y + height, x : x + width]
    return contour, plate, edges


def read_plate(plate: cv2.typing.MatLike) -> str:
    """Read a single-line plate with Tesseract and return cleaned text."""
    enlarged = cv2.resize(plate, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresholded = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw_text = pytesseract.image_to_string(
        thresholded,
        config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    )
    return normalize_plate_text(raw_text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and OCR a vehicle number plate.")
    parser.add_argument("image", type=Path, help="Path to the vehicle image.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for result images.")
    parser.add_argument("--tesseract-cmd", type=Path, help="Optional path to tesseract.exe.")
    parser.add_argument("--show", action="store_true", help="Display original, edges, and detected plate windows.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = str(args.tesseract_cmd)

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 2

    # Match the 500-pixel working width used by the reference workflow.
    scale = 500 / image.shape[1]
    image = cv2.resize(image, (500, round(image.shape[0] * scale)))

    try:
        contour, plate, edges = detect_plate(image)
        number = read_plate(plate)
    except (ValueError, pytesseract.TesseractNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1

    annotated = image.copy()
    cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / f"detected_{args.image.stem}.jpg"), annotated)
    cv2.imwrite(str(args.output_dir / f"plate_{args.image.stem}.jpg"), plate)

    print(f"Detected number: {number or 'unreadable'}")
    print(f"Annotated image: {args.output_dir / f'detected_{args.image.stem}.jpg'}")
    print(f"Plate crop: {args.output_dir / f'plate_{args.image.stem}.jpg'}")

    if args.show:
        cv2.imshow("Original", image)
        cv2.imshow("Edges", edges)
        cv2.imshow("Detected Plate", annotated)
        cv2.imshow("Plate", plate)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
