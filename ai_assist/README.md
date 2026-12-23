# AI-assisted annotation

Label Studio with AI models already wired in: zero-shot detectors, vision-language models (VLMs), click-to-segment,
and your own models. Local or cloud, any mix, switchable per project.

## Start

You need Git, Python 3.9 or newer, and [Docker](https://docs.docker.com/get-docker/). Without Docker, or on a Mac
whose GPU you want to use, choose *native* when asked. On Windows, type `py` instead of `python3`.

```bash
git clone https://github.com/hep1998630/label-studio.git
```

```bash
cd label-studio/ai_assist
```

```bash
python3 lsai.py setup
```

Asks how to run, which models to install, and for API keys. All optional; press Enter for the defaults.

```bash
python3 lsai.py up
```

Installs, starts, and prints the address and your login. The first time downloads several GB. In native mode it keeps
running, so use a second terminal from here on.

```bash
python3 lsai.py demo
```

Creates a project with sample images, already labeled by AI. Open the link it prints.

If anything fails: `python3 lsai.py doctor`.

## Use it on your data

**1. Pick a model.** `python3 lsai.py models` lists them and says what each still needs.

| You want | Use |
|---|---|
| Boxes around things you can name, free, on your machine | `grounding-dino`, `llmdet`, `owlv2`, `omdet-turbo`, `yoloe` |
| Outlines instead of boxes | any of those with `--type polygons` or `masks`; or `sam3` |
| Outline what you click on | `sam2` |
| Classes, captions, OCR, ratings, entities in text | `claude`, `gemini`, `openai`, `ollama` or another VLM |
| Boxes that need reasoning ("the person not wearing a helmet") | `gemini`, `claude`, `ollama` with Qwen3-VL |

**2. Try it on one image.** This also writes a page showing the result on the image.

```bash
python3 lsai.py test grounding-dino photo.jpg --labels "car,person,traffic light"
```

**3. Create a project.** This one is pre-labeled by a detector and has SAM 2 for corrections.

```bash
python3 lsai.py new "Street scenes" --type masks --labels "car,person" --data ~/photos --model grounding-dino --model sam2 --predict
```

`--type` is `boxes`, `polygons`, `masks`, `classes`, `caption` or `entities` (text). To use your own labeling config,
pass `--config file.xml` instead. `--data` takes image folders and files, `.txt` (one text per line), `.csv` and `.json`.

More examples:

```bash
python3 lsai.py new "Weather" --type classes --labels "sunny,rain,snow" --data ~/photos --model claude --predict
```

```bash
python3 lsai.py new "Receipts" --type caption --ask "Transcribe all text" --data ~/receipts --model gemini --predict
```

**4. Review in Label Studio.** Open a task and the predictions are there; correct and submit.

### Projects you already have

```bash
python3 lsai.py connect 12 grounding-dino
```

```bash
python3 lsai.py predict 12 grounding-dino
```

12 is the number in the project's address. `predict` skips tasks this model has done, so it is safe to repeat after a
failure or after adding data. To compare models, run it once per model: Label Studio keeps the predictions apart.
In the interface you can do the same with **Settings > Model** (address: `http://ai-backend:9090/m/grounding-dino`, or
`http://localhost:9090/m/...` in native mode) and, in the Data Manager, **Actions > Retrieve Predictions**. In native mode
that page reports "reserved network address" but saves the model all the same: reload to see it.

### Click to segment

`new ... --model sam2` sets this up. In a task:

1. Turn on **Auto-Annotation** at the bottom.
2. Pick a label in the row under *AI*.
3. Press **M**, which selects the pink smart tool.
4. Click the object. Its outline appears; accept it with the check mark.

To click on top of an existing region, hold Ctrl (Cmd on a Mac); otherwise that region is selected. The first click on an
image is slow, later ones are quick. Label Studio uses one interactive model per project.

In a project you already have, `connect 12 sam2` needs a `<KeyPointLabels ... smart="true">` with the same labels in the
labeling config. Do not add `smartOnly`: Label Studio then hides the tool.

A detector or VLM connected with `connect 12 grounding-dino --interactive` works from *boxes* instead. In a boxes
project, pick a label, press M and draw around a group: it finds each instance inside.

## Tell the model what you mean

Label names are the prompt, so plain descriptive names work best. If a name is not descriptive, add a hint in the
labeling config (Settings > Labeling Interface > Code):

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image" ai_threshold="0.35" ai_prompt="Ignore reflections.">
    <Label value="Vehicle" ai_prompt="car, truck, bus"/>
    <Label value="PPE-1" ai_prompt="yellow hard hat" ai_threshold="0.5"/>
  </RectangleLabels>
  <Choices name="light" toName="image" ai_prompt="Judge by the shadows."><Choice value="Day"/><Choice value="Night"/></Choices>
</View>
```

- On a label, `ai_prompt` replaces its name; commas separate synonyms, all saved as that label.
- On a control, `ai_prompt` gives instructions. VLMs follow them; detectors ignore them.
- `ai_threshold` sets the minimum confidence. Lower it when objects are missed, raise it when there are false ones.
- `ai="off"` keeps the AI out of a control.

After such an edit, predictions count as outdated and `predict` makes new ones.

## Add models

Everything is in [`models.yaml`](models.yaml), with comments. Edits apply immediately, without a restart.

| To add | Do this |
|---|---|
| Another size or a fine-tuned checkpoint from Hugging Face | Copy an entry and change `model` |
| Any cloud with an OpenAI-compatible API | Copy `my-cloud`; put the key in `.env`, then run `up` again |
| Any [Ollama](https://ollama.com/search?c=vision) model | `ollama pull NAME`, and set `OLLAMA_MODEL=NAME` in `.env` |
| A vLLM, LM Studio or llama.cpp server | Set `LOCAL_VLM_BASE_URL` and `LOCAL_VLM_MODEL` in `.env` |
| Your own YOLO weights | Put the file in `weights/` and copy `my-yolo` |
| Anything else | Write a small Python class: [`plugins/example_plugin.py`](plugins/example_plugin.py) |

If a VLM's boxes are misplaced but the labels are right, its `box_format` is wrong; the comments in `models.yaml` list
the options. Check with `test`.

**Ollama in Docker mode.** `setup --ollama` runs it in Docker for you. If you already run it on the same computer, that
works as is on Mac and Windows. On Linux, it has to accept connections from containers: start it with
`OLLAMA_HOST=0.0.0.0`, and keep port 11434 closed to outsiders.

## Other setups

**Models on a GPU server, Label Studio elsewhere.** On the server, in `.env` set `AI_BACKEND_USER`,
`AI_BACKEND_PASSWORD`, `BIND_ADDRESS=0.0.0.0`, `LABEL_STUDIO_URL` and that instance's `LABEL_STUDIO_API_KEY`. Then
`up` starts only the models. On the other computer set the same user and password, and
`AI_BACKEND_URL=http://SERVER:9090`. The connection is not encrypted, so use a private network, VPN or HTTPS proxy.

**A Label Studio you already have.** Set `LABEL_STUDIO_URL` and `LABEL_STUDIO_API_KEY` in `.env`, and `AI_BACKEND_URL`
to the address at which it can reach the models. Start that Label Studio with `LABEL_STUDIO_ML_BLOCK_LOCAL_IP=false` if
the address is private, and with `LABEL_STUDIO_ML_TIMEOUT_PREDICT=900`: otherwise it refuses, or gives up on, local models.

**Another computer.** Clone and run `setup` again. `.env` is not in Git, so bring your keys. Projects live in the Docker
volume `label-studio-ai_label-studio-data`, or in `data/` in native mode.

**This repository's own code.** By default the released Label Studio image is used, which starts much faster than building
one. To run changes you made to Label Studio itself: `docker build -t my-label-studio ..`, set
`LABEL_STUDIO_IMAGE=my-label-studio` in `.env`, and run `up`.

## Good to know

- **Privacy.** Cloud models receive your images. Local ones do not send anything out, except to download weights.
  Separately, Label Studio itself sends usage statistics and crash reports to its makers; `.env` shows how to stop that.
- **Cost.** Every prediction by a cloud model is a paid request. Start with `predict 12 claude --limit 20`. Label Studio
  also asks every connected model when you open a task that has no predictions yet.
- **Speed.** Without a GPU, detectors take seconds per image. Large models and `sam3` need one.
- **Confidence.** Detectors report a score, so you can sort tasks by *Prediction score*. VLMs have no reliable one, so none
  is shown.
- **Network.** Only your own computer can connect, unless you change `BIND_ADDRESS`. To make local models work, `up` turns
  off Label Studio's block on model servers at private addresses, and turns on API tokens. Keep that in mind before
  opening it to people you do not trust.
- **Licenses.** Ultralytics YOLO is AGPL-3.0, so it is only in the *full* install. Check the terms of each model you use.
- **Claude.** The default, Claude Opus 5.6, requires 30-day data retention. Set `CLAUDE_MODEL` in `.env` to change it.

## How it works

`lsai.py` starts two services: Label Studio, and one backend that serves every model in `models.yaml` at its own address,
`/m/<name>`, using Label Studio's ML backend protocol. The backend reads the labeling config, asks the model, and turns
the answer into regions. Local models load on first use, and at most `AI_MAX_LOADED_MODELS` stay in memory.

Tests need no models or keys:

```bash
pip install pytest opencv-python-headless -r backend/requirements-cloud.txt && python3 -m pytest -c pytest.ini
```
