# Docker guide

Run every command from the project root. In Windows PowerShell, put each command on one line without the `\`, and use `${PWD}` instead of `$(pwd)`.

## Build the image

```bash
docker build -t colreg-classifier -f Deployment/Dockerfile .
```

The image is based on PyTorch with CUDA, so expect a download of several GB.

## Run the web app

Download the trained model first, as shown in the [README](../README.md#try-it). Then:

```bash
docker run --rm -p 5000:5000 -p 8000:8000 \
  -v "$(pwd)/models:/app/models" \
  colreg-classifier ./start_web.sh
```

Open http://localhost:8000. The page calls the API on port 5000, so keep that port as it is.

## Classify files in the terminal

```bash
docker run --rm \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/input_to_predict_COLREG:/app/input" \
  colreg-classifier python src/predictor.py
```

This classifies every `.wav` file in `input_to_predict_COLREG/`.

## Train the model

1. Download `training-audio.zip` from [Releases](https://github.com/Sairanyx/colreg_classifier/releases) and unzip it in the project root. It adds the wind and wave recordings to `audio/noise/background_noise/`.
2. For the optional seagull phase, put seagull recordings as `.wav` files in `audio/noise/seagulls/`. Without them the phase is skipped.
3. Start the training:

```bash
docker run --rm --gpus all \
  -v "$(pwd)/audio:/app/audio" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/dataset:/app/dataset" \
  colreg-classifier
```

Leave out `--gpus all` to train on the CPU, which is slower. The result replaces `models/colreg_classifier_best.pth`, so copy the released model somewhere else first if you want to keep it.

The number of clips is set in `src/data_gen.py`, and the epochs and learning rates in `src/train_colreg_classifier.py`.

### Seagull recordings

We used these recordings from xeno-canto:

| Species | Recordings | Licence |
|---|---|---|
| Great Black-backed Gull | [XC1042560](https://xeno-canto.org/1042560), [XC1042673](https://xeno-canto.org/1042673) | CC BY-NC-SA 4.0 |
| European Herring Gull | [XC1042747](https://xeno-canto.org/1042747), [XC1042748](https://xeno-canto.org/1042748), [XC1042750](https://xeno-canto.org/1042750) | CC BY-NC-SA 4.0 |
| Lesser Black-backed Gull | [XC734575](https://xeno-canto.org/734575), [XC802720](https://xeno-canto.org/802720) | CC BY-NC-SA 4.0 |
| Lesser Black-backed Gull | [XC410680](https://xeno-canto.org/410680) | CC BY-NC-ND 4.0 |

## Problems

| Message | What to do |
|---|---|
| `No horn files found` | Run the command from the project root, so that `audio/horns/master_blast.wav` is found. |
| The page cannot reach the API | Check that the command has `-p 5000:5000` and that nothing else uses port 5000. |
| `Model not found` | Put `colreg_classifier_best.pth` in `models/`. |
