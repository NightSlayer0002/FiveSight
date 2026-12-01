# Experiments

I used these scripts to try lighting classification, brightness masks, motion
detection and five-region monitoring. The bright/dim folder classifiers are
`classify_videos.py` and `classifyskipframe.py`; the current motion analyser is
`analyze_video.py` in the project root. Some experiments open a webcam or video
windows, and their input/output folders are set at the top of each script.

| File | Experiment |
| --- | --- |
| `import cv2.py` | Live webcam brightness classification |
| `classify_videos.py` | Bright/dim sorting using moving-region brightness |
| `classifyskipframe.py` | Same idea with frame sampling |
| `fivesegment/code.py` | Background subtraction, contours and motion boxes |
| `fivesegment/code2.py` | Five-region brightness mask on a webcam |
| `fivesegment/forvideos.py` | Five-region brightness mask on a video |
| `fivesegment/withxai.py` | Five-region motion monitor with foreground and processed views |

Run these from the project root using module syntax, for example:

```bash
python -m experiments.classifyskipframe
python -m experiments.fivesegment.withxai
```
