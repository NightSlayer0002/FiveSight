# Earlier experiments

`analyze_video.py` in the project root is the main program. These scripts are
earlier steps from the project and are kept for reference. Some open a webcam
or video windows, and folder names are set at the top of each script.

| File | Experiment |
| --- | --- |
| `import cv2.py` | Live webcam brightness classification |
| `classify_videos.py` | Bright/dim sorting using moving-region brightness |
| `classifyskipframe.py` | Same idea with frame sampling |
| `fivesegment/code.py` | Background subtraction, contours and motion boxes |
| `fivesegment/code2.py` | Five-region brightness mask on a webcam |
| `fivesegment/forvideos.py` | Five-region brightness mask on a video |
| `fivesegment/withxai.py` | Original five-region motion monitor and debug views |

Run these from the project root using module syntax, for example:

```bash
python -m experiments.classifyskipframe
python -m experiments.fivesegment.withxai
```
