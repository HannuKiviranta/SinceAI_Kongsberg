<p align="center"><img src="docs/images/banner.svg" alt="COLREG Sound Signal Classifier" width="100%"></p>

<p align="center">
  <a href="https://github.com/Sairanyx/colreg_classifier/actions/workflows/ci.yml"><img src="https://github.com/Sairanyx/colreg_classifier/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <img src="https://img.shields.io/badge/Kongsberg%20Challenge-1st%20place-f5c041?labelColor=041326" alt="1st place, Kongsberg Challenge">
  <img src="https://img.shields.io/badge/Since%20AI%20Hackathon%202025-2nd%20overall-f5c041?labelColor=041326" alt="2nd overall, Since AI Hackathon 2025">
  <img src="https://img.shields.io/badge/PyTorch-CNN%20%2B%20GRU-4ea0c8?labelColor=041326" alt="PyTorch, CNN and GRU">
  <img src="https://img.shields.io/badge/python-3.12-4ea0c8?labelColor=041326" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-4ea0c8?labelColor=041326" alt="MIT license"></a>
</p>

Ships use horn blasts to say what they are about to do: one short blast means "I am turning to starboard", five or more mean "I do not understand you". This project listens to a recording and names the signal, even with wind and waves in the background.

**Winner of the Kongsberg Challenge and 2nd overall at the Since AI Hackathon 2025** in Turku, Finland. Built by a team of three.

![Demo: two horn recordings are uploaded and classified in the web interface](docs/images/demo.gif)

## Try it

You need Python 3.12 and Git. A trained model and six sample sounds are ready to use, so there is nothing to train.

**1. Install** (Linux or macOS)

```bash
git clone https://github.com/Sairanyx/colreg_classifier.git
cd colreg_classifier
python3.12 -m venv venv
source venv/bin/activate
pip install torch "setuptools<81" -r Deployment/requirements.txt
```

On Windows, use `py -3.12 -m venv venv` and `venv\Scripts\Activate.ps1` for the two `venv` lines.

**2. Download the trained model** (3 MB)

```bash
curl -L --create-dirs -o models/colreg_classifier_best.pth https://github.com/Sairanyx/colreg_classifier/releases/download/v1.0/colreg_classifier_best.pth
```

In Windows PowerShell, type `curl.exe` instead of `curl`.

**3. Start the app** in two terminals, both with the virtual environment active

```bash
python web/api_server.py
```

```bash
python -m http.server 8000 --directory web
```

**4. Classify a sound**

1. Open http://localhost:8000 and wait for **SYSTEM READY**.
2. Drop in a file from [`input_to_predict_COLREG/`](input_to_predict_COLREG), or record with your microphone.
3. Press **CLASSIFY SIGNAL**.

| Sample | What you should see |
|---|---|
| `01_starboard_turn.wav` | Alter Starboard |
| `03_astern.wav` | Astern Propulsion |
| `04_doubt.wav` | Danger Signal (Doubt) |
| `08_nuc.wav` | Not Under Command |
| `10_overtake_port.wav` | Overtake Port |
| `12_no_signal.wav` | Noise Only |

No browser? `python src/predictor.py` classifies every sample in the terminal, and `--file your.wav` classifies your own.

The app is a local demo. Its server runs in debug mode, so do not expose it to the internet.

## How it works

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'monospace','primaryColor':'#041326','primaryTextColor':'#7dd0ff','primaryBorderColor':'#f5c041','lineColor':'#4ea0c8'}}}%%
flowchart LR
  A["Recording<br/>up to 20 s"] --> B["Mel spectrogram<br/>sound as an image"]
  B --> C["CNN<br/>finds the blasts"]
  C --> D["GRU<br/>reads their order<br/>and length"]
  D --> E["Signal and<br/>confidence"]
  E ~~~ X["........"]
  classDef hidden fill:none,stroke:none,color:transparent
  class X hidden
  classDef step fill:#041326,stroke:#f5c041,color:#7dd0ff
  classDef out fill:#010711,stroke:#55ff55,color:#55ff55
  class A,B,C,D step
  class E out
```

The order of the blasts carries the meaning, so the CNN alone is not enough. The GRU reads the spectrogram from both directions in time. The whole model has about 830,000 parameters and takes a fraction of a second on a laptop CPU.

![A classified recording: one long and two short blasts are visible in the spectrogram](docs/images/result.png)

### Training

There was no labelled dataset, so we made one. A generator builds each signal from a real horn recording, varies the pitch, speed and timing, and mixes in real background noise. Training goes from easy to hard:

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'monospace','primaryColor':'#041326','primaryTextColor':'#7dd0ff','primaryBorderColor':'#f5c041','lineColor':'#4ea0c8'}}}%%
flowchart LR
  H["Horn recording"] --> G["Data generator<br/>1,000 clips per class<br/>per phase"]
  N["Wind, waves,<br/>seagulls"] --> G
  G --> P1["Phase 1<br/>clean signals"]
  P1 --> P2["Phase 2<br/>wind and waves"]
  P2 --> P3["Phase 3, optional<br/>seagulls"]
  P2 --> M["Released model"]
  P3 ~~~ X["........"]
  M ~~~ X
  classDef hidden fill:none,stroke:none,color:transparent
  class X hidden
  classDef data fill:#010711,stroke:#4ea0c8,color:#7dd0ff
  classDef phase fill:#041326,stroke:#f5c041,color:#f5c041
  classDef out fill:#010711,stroke:#55ff55,color:#55ff55
  class H,N,G data
  class P1,P2,P3 phase
  class M out
```

To train it yourself, see the [Docker guide](Deployment/docker_instruction.md). The **TRAINING** tab also needs the Docker image, because the training code uses PyTorch 2.1.

## Results

Accuracy on 900 newly generated clips, 300 for each condition:

| Model | Clean | Wind and waves | Seagulls | All |
|---|---|---|---|---|
| **Phases 1 and 2 (released)** | **99.0%** | **100%** | 91.3% | **96.8%** |
| Phases 1, 2 and 3 | 60.7% | 75.7% | **98.7%** | 78.3% |

Training on seagulls last made the model better with seagulls but worse at everything else. It forgot what it had learned before, so we release the model without that phase.

**Limits.** The test clips are new, but they are built from the same horn and noise recordings as the training data. Real ships with other horns will be harder, and we have not measured that.

## The signals

A short blast (`•`) lasts about one second and a long blast (`━━`) four to six seconds.

| Signal | Class | Meaning |
|---|---|---|
| `•` | Alter Starboard | I am turning to starboard |
| `• •` | Alter Port | I am turning to port |
| `• • •` | Astern Propulsion | My engines are running astern |
| `• • • • •` | Danger Signal (Doubt) | I do not understand your intentions |
| `━━ ━━ •` | Overtake Starboard | I want to overtake on your starboard side |
| `━━ ━━ • •` | Overtake Port | I want to overtake on your port side |
| `━━ • ━━ •` | Agreement to Overtake | You may overtake me |
| `━━` | Blind Bend / Making Way | I am near a blind bend, or moving in fog |
| `━━ • •` | Not Under Command | I cannot manoeuvre normally |
| `• • • •   •` | Round Starboard | I am turning round to starboard (used in some ports) |
| `• • • •   • •` | Round Port | I am turning round to port (used in some ports) |
| none | Noise Only | No signal |

## What is in the repo

```
src/                      data generator, preprocessing, training, prediction
web/                      web interface and Flask API
Deployment/               Docker image, training pipeline and guide
input_to_predict_COLREG/  sample sounds for the demo
audio/horns/              the horn recording used to build the signals
```

The trained models and the background noise are in [Releases](https://github.com/Sairanyx/colreg_classifier/releases), which keeps the repo small.

## Team Newbies

| | GitHub | LinkedIn |
|---|---|---|
| **Eduard Rednic** | [@Sairanyx](https://github.com/Sairanyx) | [eduardrednic](https://www.linkedin.com/in/eduardrednic/) |
| **Hannu Kiviranta** | [@HannuKiviranta](https://github.com/HannuKiviranta) | [hannu-kiviranta](https://www.linkedin.com/in/hannu-kiviranta-12865739a/) |
| **Oleksandr Yakovlev** | [@yasashagit](https://github.com/yasashagit) | [oleksandr-yakovlev-student](https://www.linkedin.com/in/oleksandr-yakovlev-student/) |

The original team repo is [HannuKiviranta/SinceAI_Kongsberg](https://github.com/HannuKiviranta/SinceAI_Kongsberg).

## License and credits

The code is under the [MIT License](LICENSE). Some of the seagull recordings used in phase 3 come from [xeno-canto](https://xeno-canto.org) and have their own licences, so they are [linked in the Docker guide](Deployment/docker_instruction.md#seagull-recordings) and not included.

This is a student hackathon project for a challenge set by Kongsberg. It is not a Kongsberg product and is not approved for navigation. The version and approval texts in the interface are part of its retro terminal look.
