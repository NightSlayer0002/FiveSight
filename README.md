# FiveSight

A computer vision project I made to classify videos by lighting conditions
and detect motion in CCTV footage using OpenCV.

I originally called it **LightClass** because it classifies videos as **bright**
or **dim**. I also worked on motion detection and five-region monitoring, with
foreground masks and contrast views to inspect what triggered each region.

The project has two parts:

- **Lighting classification:** measure brightness in detected moving regions
  and sort copies of the videos into bright and dim folders.
- **Motion analysis:** use MOG2 background subtraction and morphological opening
  to monitor four quadrants and an overlapping centre region. Save an annotated
  video, event timestamps, and a JSON summary with lighting information.

I experimented with CLAHE and image negation for dark footage. The motion
analyser also supports running without either preprocessing method.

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

### Classify videos by lighting

Put the videos in `input_videos/`, then run from the project root:

```bash
python -m experiments.classify_videos
```

Bright videos are copied to `output_bright/` and dim videos to `output_dim/`.
The classifier uses the average grayscale brightness of detected moving regions,
with a default cutoff of 55 on the 0-255 scale. Videos with no detected regions
are skipped. Input files stay in place.

The frame-sampling version processes every 15th frame:

```bash
python -m experiments.classifyskipframe
```

### Analyse motion

```bash
python analyze_video.py input_videos/video.mp4
python analyze_video.py input_videos --technique clahe --show
```

Outputs go to `results/<video filename>/`: `annotated.mp4`, `events.csv`, and
`summary.json`. Inputs are left in place. Running again replaces that video's
previous results. `--show` opens the annotated video, foreground mask, and
processed view; press **q** to stop the current video.

This script reports a bright/dim label using whole-frame brightness in the JSON
summary. Use the lighting classifier above for folder sorting.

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

R5 overlaps the quadrants, so the same movement can trigger several regions.
The displayed percentage is the foreground area in a region. Event timestamps
use frame index / FPS and assume constant frame rate. Annotated videos have no audio.

The motion analysis works best with a fixed camera. Camera movement, lighting
changes, shadows and noise can cause false triggers, so thresholds need tuning
for the footage. I haven't benchmarked detection accuracy on labelled CCTV data.

The lighting classifiers, webcam tests, brightness masks and earlier motion
scripts are in [`experiments/`](experiments/). `analyze_video.py` is the current
motion analyser. Videos and generated results are excluded from the repository.

## Checks

```bash
python -m unittest discover -s tests -v
```
