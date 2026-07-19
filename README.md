# Automatic Number Plate Recognition (OCR)

A Python still-image ANPR project that detects a vehicle's rectangular number plate with OpenCV and reads it with Tesseract OCR. It follows the contour-detection flow demonstrated by [paimagham/Automatic-Number-Plate-Recognition-OCR](https://github.com/paimagham/Automatic-Number-Plate-Recognition-OCR), expanded into a reusable command-line project with documented setup and saved results.

## How it works

1. Resize the input image to a 500-pixel working width.
2. Convert to grayscale, reduce noise with a bilateral filter, and run Canny edge detection.
3. Inspect the 30 largest contours for a four-corner plate candidate.
4. Crop the detected plate and use Tesseract with an Indian plate-friendly character whitelist.
5. Save the green-bounded vehicle image and its plate crop.

## Setup

Install Python 3.10+ and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract). On Windows, Tesseract is commonly installed at `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`.

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run

The repository includes the supplied sample vehicle photos.

```bash
python anpr.py images/car1.jpg --show
python anpr.py images/car.jpg --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

The program prints the OCR result and saves these files in `results/`:

- `detected_<image>.jpg` — original image with a green plate boundary
- `plate_<image>.jpg` — cropped grayscale number plate

## Project structure

```text
.
├── anpr.py
├── images/
│   ├── car.jpg
│   └── car1.jpg
├── results/
├── requirements.txt
└── README.md
```

## Notes

This contour approach works best for clear, front-facing plates with a visible rectangular outline. Images with glare, unusual plate proportions, strong rotation, or occlusion may need a modern object detector (such as YOLO) before OCR.
