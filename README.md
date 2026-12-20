# DriveDetect
 
Automatic target tracking and motion analytics for UAV video.

DriveDetect watches a drone video and automatically finds the car you are looking for, using a few photos of it as a reference. It then follows that car through the video, marks every other vehicle, and shows you where the car went and how fast it was moving.

<img width="384" height="216" alt="result" src="https://github.com/user-attachments/assets/4413bfca-ee6e-418a-9cec-4f4b26b06d14" />
<img width="1366" height="639" alt="image" src="https://github.com/user-attachments/assets/5c2d5023-7652-4581-87dd-f1e4138daff7" />
<img width="802" height="430" alt="speed" src="https://github.com/user-attachments/assets/00b18963-8f36-436c-86be-259548b168f6" />
<img width="787" height="537" alt="heatmap" src="https://github.com/user-attachments/assets/8352f5e4-0217-4753-a158-d93f032224d5" />

Put photos of a target car in `target/`, drop your videos in `input/`, and run one command. DriveDetect finds that car
in the video, outlines it in **red**, outlines every other vehicle in **green**,
follows the target while cancelling the drone's own motion, and writes an annotated video plus speed and heatmap plots.

## What it does
 
- **Automatic target finding.** Target = red box. Every other detected vehicle = green box.
- <...>
    
## Folder layout
 
```
DriveDetect/
├── input/            your videos (.mp4 .avi .mov .mkv ...)
├── target/           photos of the target car (.jpg .png ...)
├── outputs/          results, one sub-folder per video (created automatically)
├── configs/          optional JSON settings (see "Settings")
├── src/drivedetect/  the code
├── run.py            starts the program
├── run.bat           Windows shortcut
└── requirements.txt
```
 
## Install
 
Needs Python 3.10-3.12. The first run downloads the YOLO weights
(`yolo11n.pt`), so an internet connection is needed once. 
 
### Windows (PowerShell)
 
```cmd
cd C:\path\to\DriveDetect
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass     # only if activation is blocked
.venv\Scripts\activate
pip install -r requirements.txt
```
 
### Linux / macOS
 
```bash
cd ~/DriveDetect
python3 -m venv .venv        # Debian/Ubuntu: sudo apt install python3-venv
source .venv/bin/activate
pip install -r requirements.txt
```
 
Do the install steps **once**. Activation (`.venv\Scripts\activate` / `source .venv/bin/activate`) is needed in every
new terminal; the prompt shows `(.venv)` when it is active. Always install with the venv active, otherwise packages
go into the system Python.
 
### OpenCV note
 
`ultralytics` installs `opencv-python`, while DriveDetect needs `opencv-contrib-python` (the CSRT tracker lives in the
contrib build). If you see `CSRT tracker not available`, run:
 
```bash
pip uninstall -y opencv-python opencv-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python
```
 
## Run
 
1. Put videos in `input/` and several photos of the target car in `target/` (different angles help; a tight crop or a
   normal photo both work, YOLO crops the largest vehicle it finds).
2. Run from the project folder:
 
**Windows / Linux**
 
```bash
python run.py run --show
```
 
**Windows shortcut:** double-click `run.bat` (creates the venv and installs on the first run).
 
`--show` opens a live window (`q` or ESC stops, space pauses). Without it the video is processed in the background.
Results are written to `outputs/<video name>/`:
 
| File | Content |
|---|---|
| `annotated.mp4` | video with red target box, green boxes for other vehicles, vehicles's names and speed |
| `speed.png` | speed over time (km/h when a ground model is given, otherwise px/s in the reference plane) |
| `heatmap.png` | where the target spent time |
| `stats.json` | only with `--data-files`: summary statistics |
  
### Common commands
 
```bash
python run.py run --show                                   # all videos in input/
python run.py track drone.mp4 -o outputs/test              # one video
python run.py run --no-video                               # skip writing the annotated video
python run.py run --data-files                             # also write stats.json
python run.py run --max-frames 300                         # only the first 300 frames
 
# km/h, camera looking straight down (you must know altitude and field of view)
python run.py run --altitude-m 80 --hfov-deg 82 --show
 
# km/h, oblique camera: --pitch-deg is the tilt from straight down (0 = nadir, 45 = diagonal view)
python run.py run --altitude-m 100 --hfov-deg 70 --pitch-deg 45 --show
 
# you already know the scale (metres per pixel) of a nadir camera
python run.py run --mpp 0.08
```
## Settings
 
Every tunable value lives in `PipelineConfig` (`src/drivedetect/pipeline.py`) with a comment. To change values without
editing code, put the ones you want in a JSON file and pass it with `--config`:
 
```json
{ "overlay_min_conf": 0.2, "color_threshold": 0.35 }
```
 
```bash
python run.py run --config configs/default.json --show
```

Useful ones: `overlay_min_conf` / `overlay_min_conf_large` (green-box sensitivity), `color_threshold`, `detect_min_similarity` / `detect_min_margin`, `trail_length`.
 
| Module (`src/DriveDetect/`) | Role |
|---|---|
| `cli.py` | command line, target search, output writing |
| `detection.py` | YOLO wrapper, target gallery from `target/`, colour matching |
| `stabilization.py` | camera-motion estimation |
| `tracking.py` | CSRT tracker, template and colour identity checks |
| `pipeline.py` | ties everything together, `PipelineConfig` |
| `analytics.py` | speed, statistics, heatmap |
| `units.py` | ground-plane homography (pixels to metres) |
| `color.py` | colour naming and HSV colour signatures |
| `visualization.py` | red / green boxes, labels, trail |
| `reporting.py` | `speed.png`, `heatmap.png`, optional `stats.json` |
| `video.py`, `geometry.py` | video I/O and small geometry helpers |
 
## Troubleshooting
 
| Message / symptom | Fix |
|---|---|
| `drivedetect` / `python` not found | activate the venv; run with `python run.py ...` from the project folder |
| `error: no target images in target/` | put photos of the target car in `target/` |
| `no videos in input/` | put videos in `input/` |
| `YOLO support needs the optional 'ultralytics' package` | `pip install -r requirements.txt` inside the venv |
| `skipped: target not found automatically` | add more / clearer target photos; try `--min-similarity 0.35` and `--search-frames 150` |
| `CSRT tracker not available` | see "OpenCV note" |
| PyTorch fails to install | use Python 3.12 (`py -3.12 -m venv .venv`) |
| activation blocked in PowerShell | `Set-ExecutionPolicy -Scope Process Bypass` |

## Author

Created by [oguzhan_00](https://github.com/oguzhan-00).
