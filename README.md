# poker_ocr

A side project I built to learn computer vision with Python. The idea was simple: mirror an Android screen to my PC with `scrcpy`, grab the frames, and see how much of a poker table I could "read" from pixels alone — seats, stacks, bets, the dealer button, who is still in the hand.

It turned out to be a great playground for a lot of things I wanted to practise: screen capture, OCR, template matching, colour spaces, motion detection, and later an async pipeline so the heavy parts don't block the capture loop.

> **This is a learning project, not a product.** It is not built or meant for use in real-money games. Most poker apps don't allow third-party tools during play, so please respect their rules. I'm sharing the code only so others can learn from it (or from my mistakes).

## What I learned / what's inside

- **Capturing frames** from the `scrcpy` window with `mss`, with region coordinates scaled to the window size so the window can be moved around.
- **Calibration tools** — a small OpenCV workflow and a Tkinter GUI for drawing boxes over a live frame and saving them as a JSON layout per device/table.
- **OCR** with `pytesseract` and `easyocr`, plus some preprocessing to make numbers on coloured backgrounds readable.
- **Template matching** for the dealer button and for "seat occupied / empty", using LAB colour profiles instead of plain RGB.
- **Simple state tracking** — detecting when a new hand starts, which street we're on, and inferring bets from changes in stack size.
- **An async pipeline** (frame grabber → queue → workers → state writer) — my first real attempt at splitting a CV loop into producer/consumer pieces.

## Project layout

```
src/poker_ocr/
    capture.py           # frame capture from the scrcpy window
    regions.py, layouts.py
    calibration.py       # console calibration
    calibration_gui.py   # Tkinter calibration tool
    ocr.py               # OCR wrapper (tesseract / easyocr)
    seat_presence.py     # occupied / empty detection
    live_detector.py     # who is still in the hand
    hand_tracker.py, street_tracker.py, bet_inference.py
    pipeline.py          # original synchronous pipeline
    async_pipeline/      # newer async version
    cli.py               # command-line entry point
config/layouts/          # saved layouts (JSON)
config/templates/        # template images for matching
```

## Trying it out

You'll need Python 3.11+, [scrcpy](https://github.com/Genymobile/scrcpy) and Tesseract installed.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Run the pipeline for a few frames:

```bash
python -m poker_ocr.cli --device-id YOUR_DEVICE_SERIAL --auto-launch --frames 100 --flush
```

Open the calibration GUI to draw your own regions:

```bash
python -m poker_ocr.cli --device-id YOUR_DEVICE_SERIAL --auto-launch --calibrate-gui
```

Layouts are saved under `config/layouts/<device_id>.json`, and output goes to `data/`.

A few notes on how detection works:

- Dealer button templates go in `config/templates/<layout>/button/*.png`. If the best match is weak, the dealer seat is left empty instead of guessing.
- Seat templates go in `config/templates/<layout>/seat/occupied/*.png` (and optionally `seat/empty/`).
- Every time the dealer moves, a short hand summary is appended to `data/hands/<layout>.jsonl`.

## Status

Unfinished and experimental. The layouts and templates in the repo are from my own test devices, so you'll almost certainly need to recalibrate for yours. Things break, thresholds are hand-tuned, and some modules are clearly "version 2 of an idea". That's kind of the point.

## License

Feel free to read, learn from and play with the code for personal and educational purposes.
