# Driver Drowsiness Detection

**English** | [Français](README.fr.md)

A small computer vision project that watches a driver's eyes and raises an alarm when they stay closed for about 1.5 seconds. MediaPipe finds the eyes, and **a CNN I built and trained myself** (PyTorch) decides on every frame whether each eye is open or closed. I compare it with the classic Eye Aspect Ratio (EAR) method on 303 frames from 19 drivers that I labeled by hand.

![Demo: the driver closes his eyes and the alarm goes off](outputs/demo_preview.gif)

Full demo with sound: [outputs/demo.mp4](outputs/demo.mp4) (42 s)

## Results

These are frames the model never saw during training: 303 frames from 19 drivers of the [NITYMED](#datasets-and-credits) dataset, each labeled open or closed by hand. "Closed" is the class we want to catch.

| Method | Closed eyes found (recall) | Precision | F1 | Accuracy |
|---|---|---|---|---|
| **My CNN (v2)** | **99.2%** (121 of 122) | 75.6% | **85.8%** | **86.8%** |
| EAR baseline (threshold 0.20) | 94.3% (115 of 122) | 77.2% | 84.9% | 86.5% |
| My CNN (v1) | 95.9% (117 of 122) | 72.2% | 82.4% | 83.5% |

![Bar chart comparing CNN v1, CNN v2 and EAR](outputs/comparaison_cnn_ear.png)

In short, the CNN misses almost no closed eyes. Its errors are mostly false "closed" calls on eyes that are half closed, squinting from a smile, or looking down. The alarm rule filters most of them out: it needs 80% of the frames in the last 1.5 s to be "closed", so a few wrong frames do not trigger anything.

Accuracy on the held-out test sets (people never seen in training):

| Test set | v1 | v2 |
|---|---|---|
| MRL Eye Dataset (8 people, 13,248 eyes) | 95.8% | 95.5% |
| CEW (363 people, 726 eyes) | 92.3% | **97.5%** |
| Awake taxi driver video (65 s): time with a false alarm | 11.8 s | **6.0 s** |

## How it works

```
video frame ──► MediaPipe Face Landmarker ──► crop each eye ──► my CNN ──► open / closed
                (478 face points)             (square, 1.6×      (32×32        │
                                               eye width)         grayscale)    ▼
                                                              alarm rule: ≥80% "closed"
                                                              over the last 1.5 s
```

1. **Find the eyes.** [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) gives 478 points on the face. I use the 6 points around each eye.
2. **Crop each eye.** A square centered on the eye, 1.6 times the eye's width, resized to 32×32 grayscale. Contrast is evened out with CLAHE, which works on small tiles of the image.
3. **Classify it.** A small CNN with 3 convolution blocks (Conv, BatchNorm, ReLU, MaxPool; 32, 64 and 128 filters), dropout, and 2 fully connected layers. About 355,000 parameters. It runs in real time on a laptop CPU.
4. **Decide.** One frame is not enough, because a normal blink lasts 0.1 to 0.4 s. The alarm goes off only if at least 80% of the frames in the last 1.5 seconds say "closed". In practice it fires about 1.2 s after the eyes close.

The EAR baseline uses the same 6 points: EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|), with "closed" when EAR < 0.20.

## From v1 to v2: what went wrong and how I fixed it

**v1** was trained on the MRL Eye Dataset (37 people, infrared images) plus about 1,400 crops of my own eyes. It scored 95.8% on MRL test people. But on a real color video of an awake taxi driver, it called his open eyes "closed" on about half of the frames. I looked at what the CNN actually received and found two causes:

- **The training data did not look like this video.** MRL is infrared close-ups, where skin looks light gray. The taxi video is in color, in dim light, with low contrast around the eyes. The model had never seen anything like it.
- **The preprocessing made it worse.** Global histogram equalization turned the dark eye crops into noisy black-and-white patches.

**v2** changes:

| Change | Why |
|---|---|
| Added [CEW](#datasets-and-credits): 2,423 different people, color photos, varied ethnicities, with and without glasses | More diverse faces and lighting |
| Showed CEW eyes ~25% of the time during training (weighted sampler) | Otherwise 3,400 CEW eyes would be drowned out by 59,000 MRL eyes |
| Replaced global equalization with CLAHE | No more noisy patches on dark crops |
| "Real-life" augmentation applied *before* contrast: darker or brighter (gamma), lower contrast, blur, low resolution, sensor noise, JPEG artifacts | Teaches the model to recognize an eye in a dark car, from a cheap camera |
| BatchNorm, label smoothing, weight decay, cosine learning-rate schedule, 20 epochs | Steadier training, better generalization |
| Picked the best epoch on the **average** of MRL, CEW and webcam validation accuracy | So that MRL, by far the largest source, does not decide alone |

**Two ideas I tested and dropped**, because the numbers showed they made things worse:

- **Skip the eyes when the head is tilted down or turned away.** It looked great on the taxi video. But on the hand-labeled NITYMED frames, 18 of the 24 "head down" frames were drivers really falling asleep, with their head dropping. The rule missed real microsleeps (recall fell from 99% to 84%) and removed no false alarms. Details: [outputs/experience_tete_baissee.json](outputs/experience_tete_baissee.json).
- **Track the largest face, so the system ignores passengers.** Asking MediaPipe for several faces made it lose the driver's face 2.7 times more often when he turned his head.

## Limitations

- **Single-frame decisions.** A smile (squinting eyes) or looking down can look like closed eyes on one frame. In the awake taxi video, about 10% of frames are still wrongly called "closed" when the driver looks ahead, and more when he laughs or looks down. No alarm fires in the demo, but this is the main weakness.
- **Eyes only.** No yawning, head nodding, gaze or steering signals, which real driver monitoring systems combine.
- **Test videos are acted.** NITYMED drivers act drowsiness in a parked car at night. Footage of people really falling asleep while driving is rare, for obvious safety reasons.
- **Limited diversity in driving footage.** The 19 NITYMED drivers all appear light-skinned, and only one driving video (the taxi driver) shows a darker-skinned driver. CEW improved results on diverse faces, but more varied driving footage is needed to measure this properly.
- **Labels by one person.** The 303 frames were labeled by me alone. To get enough closed eyes, half of them were picked where the v1 CNN or the EAR said "closed". This makes the comparison fair between methods, but real driving would show fewer false alarms than these numbers suggest.
- **One face at a time.** With several people in the frame, the system may follow the wrong person.

## Next steps

- Look at several seconds instead of one frame, to tell a smile (fast) from falling asleep (slow).
- Add yawning detection (mouth opening, from the same MediaPipe points) and PERCLOS (share of time with eyes closed over a minute).
- Fine-tune on real driving footage with more diverse drivers, labeled by several people.
- Compare with a pretrained backbone such as MobileNet.

## Quick start

Requires Python 3.12. Tested on Windows, CPU only.

```bash
git clone https://github.com/mifolotech/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

# MediaPipe face model from Google (Apache 2.0), about 3.6 MB
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

Run it (from the project folder; press Q to quit):

```bash
python src/alert_cnn.py                   # webcam
python src/alert_cnn.py path/to/video.mp4 # video file
```

The trained model is included: `models/eye_model.pth` (v2) and `models/eye_model_v1.pth` (v1).

### Retraining from scratch

The MRL and CEW images are not in this repository (see [Datasets and credits](#datasets-and-credits)). Download them first, then:

| Step | Script | What it does |
|---|---|---|
| 1 | `src/prepare_cew.py` | Crops the eyes from the CEW faces, the same way as in the video |
| 2 | `src/prepare_data.py` | Builds `data/processed/dataset.npz` from MRL, CEW and `data/webcam/` |
| 3 | `src/split_data.py` | Train / validation / test split **by person** |
| 4 | `src/train.py` | Trains the CNN (about 1.5 h on a laptop CPU) |
| 5 | `src/evaluate.py`, `src/compare_v1_v2.py` | Scores on the test sets |
| 6 | `src/compare.py` | CNN vs EAR on the 303 hand-labeled NITYMED frames (needs the NITYMED videos and `src/choisir_images.py`) |
| 7 | `src/demo.py` | Renders the demo video |

## Project structure

```
src/                  all the code (comments are in French: this started as a learning project)
models/               trained CNN weights (v1 and v2)
data/webcam/          ~1,400 crops of my own eyes (open / closed), part of the training data
data/annotation/      the 303 hand labels (corrige.csv) and the list of frames (images.csv)
data/videos/SOURCES.md  where the test videos come from
outputs/              results (JSON), charts and the demo video
```

## Datasets and credits

The datasets are **not** redistributed here. Please get them from their authors and respect their terms.

- **MRL Eye Dataset**, VSB Technical University of Ostrava: [mrl.cs.vsb.cz/eyedataset](http://mrl.cs.vsb.cz/eyedataset). R. Fusek, "Pupil localization using geodesic distance", ISVC 2018.
- **CEW, Closed Eyes in the Wild**, NUAA: [project page](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html). F. Song, X. Tan, X. Liu and S. Chen, "Eyes closeness detection from still images with multi-scale histograms of principal oriented gradients", *Pattern Recognition*, 2014. Research use only, no redistribution.
- **NITYMED**, University of Patras, CC BY 4.0: [Kaggle](https://www.kaggle.com/datasets/nikospetrellis/nitymed). N. Petrellis et al., NITYMED (Night-Time Yawning-Microsleep-Eyeblink-driver Distraction), 2022. DOI [10.34740/KAGGLE/DSV/3921886](https://doi.org/10.34740/KAGGLE/DSV/3921886). Used in the demo and for testing.
- **Taxi driver video** by cottonbro studio on [Pexels](https://www.pexels.com/video/a-man-sitting-in-the-driver-s-seat-of-a-car-4607375/) (Pexels license).
- **MediaPipe Face Landmarker**, Google (Apache 2.0).

**About the trained weights:** the v2 model was trained partly on CEW, which is for research use only. The weights are shared for non-commercial, educational use. For commercial use, retrain without CEW or ask the CEW authors.

## License

The code is released under the [MIT License](LICENSE). The trained weights are for non-commercial use (see above), and each dataset keeps its own license.
