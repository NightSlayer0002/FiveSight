# FiveSight

A student computer vision project for analysing motion in CCTV videos using
OpenCV. It divides each frame into four quadrants and an overlapping centre
region, then shows where motion crosses a threshold.

The main script uses MOG2 background subtraction and morphological opening.
It supports CLAHE, image negation, or no enhancement, and saves an annotated
video, motion-event timestamps, and a JSON summary with lighting information.
The region scores and foreground mask make the trigger rule visible.

## Example output

![FiveSight output showing motion in R1 and R5](docs/images/demo-output.png)

Output from the generated demo. Red regions are above the motion threshold;
the percentages show how much of each region is foreground.

![Layout of the four quadrants and overlapping centre region](docs/images/five-regions.png)

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python analyze_video.py input_videos/video.mp4
python analyze_video.py input_videos --technique clahe --show
```

Outputs go to `results/<video filename>/`: `annotated.mp4`, `events.csv`, and
`summary.json`. Inputs are left in place. Running again replaces that video's
previous results. `--show` opens the annotated video, foreground mask, and
processed view; press **q** to stop the current video.

To try it without supplying footage:

```bash
python examples/make_demo.py
python analyze_video.py input_videos/demo.mp4
```

Options:

- `--technique none|clahe|negation` (default: `clahe`)
- `--motion-threshold 0.02`: trigger when at least 2% of a region is foreground
- `--warmup-frames 30`: allow the background model to initialise before recording events
- `--hold-frames 15`: merge triggers separated by up to 15 quiet frames
- `--output results`: choose an output folder

## Notes

The fifth region overlaps the quadrants, so one object can trigger several
regions. Scores are foreground pixel fractions, not confidence probabilities.
The event end timestamp is just after its last detected motion frame; short
quiet gaps can be included within an event. Timestamps use frame index / FPS
and assume constant frame rate. Annotated videos have no audio.

This is a classical CV prototype with an adaptive statistical background model,
not a trained object or action classifier. Explanations show the mask, region
scores and threshold rule. It works best with a fixed camera; camera movement,
lighting changes, shadows and noise can cause false triggers. Negation inverts
intensities but does not recover detail missing from a dark video. Thresholds
need tuning for the scene. No labelled accuracy benchmark is included.

`analyze_video.py` is the main entry point. Earlier scripts are in
[`experiments/`](experiments/). Videos and generated results are excluded;
the README includes two example images.

## Checks

```bash
python -m unittest discover -s tests -v
```
