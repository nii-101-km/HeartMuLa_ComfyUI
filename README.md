# HeartMuLa for ComfyUI

This extension provides music generation and lyrics transcription in ComfyUI. The instructions below describe how to run this version of the project. Original project information and additional links follow in the section below.

## Changes in this version

This version extends the original HeartMuLa ComfyUI nodes with latent and embedding tools:

- **HeartMuLa Music Generator** accepts an optional embedding, a strength value and an optional latent as generation history. It returns the generated audio and latent, and adds the `3B-happy-new-year` model choice.
- **HeartMuLa Latent Trim (Extension)** selects a time window from a latent. Its start and end values specify positions in seconds, rounded down to 0.64-second blocks.
- **HeartMuLa Latent Save** and **HeartMuLa Latent Load** save and load latent `.pt` files in the ComfyUI output directory.
- **HeartMuLa Embedding Extractor** extracts an embedding from an audio input and can save it under `models/HeartMuLa/personas/`.
- **HeartMuLa Embedding Blender** mixes two embeddings using a weight.
- **HeartMuLa Embedding Save** and **HeartMuLa Embedding Load** save and load embeddings in `models/HeartMuLa/personas/`.
- **HeartMuLa Persona Soul Builder (Folder)** extracts and averages embeddings from audio files in a folder and returns the result as an embedding. Use Embedding Save if you want to save it.

The generator's latent output can be connected to the trim or save nodes, or supplied to the optional latent input for a subsequent generation. The embedding output of the extractor, folder builder, blender or loader can be connected to the generator's optional embedding input. The standalone `extract_persona.py` script offers another way to create an embedding from a folder.

## Installation

1. Install and start ComfyUI at least once. Place this project folder inside `ComfyUI/custom_nodes/`, for example as `ComfyUI/custom_nodes/HeartMuLa_ComfyUI/`.
2. Open a terminal in the extension folder and install dependencies into the same Python environment that ComfyUI uses:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install librosa
   ```

   For ComfyUI portable on Windows, replace `python` with the path to its bundled Python, for example `..\..\..\python_embeded\python.exe` when running from the extension folder. PyTorch and torchaudio must match the ComfyUI environment.
3. Download the model files as described below, then restart ComfyUI.

## Models

Place the files in `ComfyUI/models/HeartMuLa/`:

```text
HeartMuLa/
├── gen_config.json
├── tokenizer.json
├── HeartMuLa-oss-3B-happy-new-year/
├── HeartCodec-oss/
└── HeartTranscriptor-oss/       # for transcription
```

Get `gen_config.json` and `tokenizer.json` from the HeartMuLaGen model repository. Each model folder must contain its downloaded configuration and weights. Download commands using `hf` are provided in the Download model files section below. For the RL variant, use the `HeartMuLa-RL-oss-3B-20260123` and `HeartCodec-oss-20260123` folders and select the corresponding values in the node. Downloading models requires access to Hugging Face and the `hf` command.

## Running in ComfyUI

Start ComfyUI as usual. Load `example_workflows/Generate Music.json` for music generation or `example_workflows/Lyrics Transcriber.json` for transcription through the interface. In the generator, select the model and codec versions that match the downloaded folders. For the default model, select `3B-happy-new-year` and `oss`. The provided generation workflow may have a different model version selected, so check these values after loading it. Use the Queue button to run the workflow.

## Generator outputs and existing workflows

The generator returns audio as its first output and a HeartMuLa latent as its second output. Older versions returned the WAV file path as the second output. Existing workflows that use that output as a string need to be updated. The bundled Generate Music workflow leaves the latent output unconnected.

## Known issue under investigation

When generating without an input latent, the code appears to add the first audio frame twice. This may cause a brief repetition or artifact at the start of the output. This observation is based on a code review and has not yet been verified by listening to generated audio.

## Creating an embedding from a folder of audio

The `extract_persona.py` script processes `.mp3`, `.wav`, and `.flac` files directly inside the specified folder and saves an averaged embedding as `persona_embedding.pt` in the current working directory. Provide the path to the folder containing the HeartCodec configuration and weights:

```bash
python extract_persona.py "/path/to/audio" "/path/to/ComfyUI/models/HeartMuLa/HeartCodec-oss-20260123"
```

Run the command from the extension folder using the Python environment used by ComfyUI. To load the resulting embedding with the HeartMuLa Embedding Load node, move the file to `ComfyUI/models/HeartMuLa/personas/`. The script uses the CPU when CUDA is unavailable.

## Benchmarking

`benchmark_heartmula.py` generates 20 seconds of audio and measures CUDA memory usage. It uses `HeartMuLa-oss-3B` and `HeartCodec-oss`, so those model files and an available CUDA GPU are required. Run it from the extension folder in the ComfyUI environment:

```bash
python benchmark_heartmula.py --mode no_quant
# or with 4-bit quantization
python benchmark_heartmula.py --mode fp4
```

The script saves WAV and CSV files in the current directory and reports generation errors in the terminal.

---

# Original project information

**HeartMuLa** official GITHUB
https://github.com/HeartMuLa/heartlib

How To Use this In Basic: https://youtu.be/F9LFAeUbBIs


Features - Music Generation

<img width="1826" height="1016" alt="Screenshot 2026-01-22 214655" src="https://github.com/user-attachments/assets/cbdce761-8952-4ce1-b667-17e8e59db96c" />

Lyrics Transcript

<img width="1418" height="595" alt="image" src="https://github.com/user-attachments/assets/44f4b065-bfe0-405d-8324-e10f5c60b320" />


------------------------------------------------------------
**Message**
------------------------------------------------------------

Let's make this project the true open source, anyone who is interested in making improvements feel free to let us know in Discussions : the https://github.com/benjiyaya/HeartMuLa_ComfyUI/discussions

We are not providing service here, we are group of hobbiests, developers who want to make something here.  So don't take it for granted.

------------------------------------------------------------
**Update:**

------------------------------------------------------------
2026-01-23 :
Support new model from HeartMuLa

HeartMuLa-RL-oss-3B-20260123

https://huggingface.co/HeartMuLa/HeartMuLa-RL-oss-3B-20260123

HeartCodec-oss-20260123

https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123


2026-01-22 (2) :
thank you [@zboyles](https://github.com/zboyles) for making this custom node support Apple M-series!

2026-01-22 :
Feature: 4-bit Quantization (FP4/NF4) with Native Blackwell Detection
Thank you <a href="https://github.com/IuraHD">IuraHD</a> update!

- some information about FP4 Computing here : [FP4 Compute](https://github.com/benjiyaya/HeartMuLa_ComfyUI/blob/main/README_FP4.md)

<img width="1144" height="639" alt="image" src="https://github.com/user-attachments/assets/0bc79126-c37b-4ad0-8e70-947172e49d5d" />



2026-01-21 (3)
- Integrates native progress bars, making it easy to implement real-time progress tracking in the user interface.
- Precise Temperature: Refined temperature step to 0.01 for more granular control over generation.
- Intuitive Audio Length: Renamed parameter to max_audio_length_seconds (Default: 240s) for better usability.
- Keep Model Loaded(Memory Settings):
True: Keep model in VRAM for instant subsequent generations.
False: Unload model after each task to free up memory.
- Offload Mode:
Auto: Standard memory release for balanced performance.
Aggressive: Full VRAM wipe + Garbage Collection. 

2026-01-21 (2) 
- Lazy Load Optimization , now able to load with 12GB VRAM.  
- Path Configuration ,support custom model folder path in in the "extra_model_paths.yaml", Not limited by default ComfyUI/Models/  folder path only.

2026-01-21 
- MEMORY CLEANUP and Pipeline changed for BF16 - Optimized for 16GB. dtype I don't recommand under bf16 for this model, audio quality will degrade too much.


------------------------------------------------------------

# Installation

------------------------------------------------------------

**Step 1**

Go to ComfyUI\custom_nodes
Command prompt:

git clone https://github.com/benjiyaya/HeartMuLa_ComfyUI

**Step 2**

cd /HeartMuLa_ComfyUI

**Step 3**

pip install -r requirements.txt

If no module name error pop up.
some libraries might need to install Individually (For Windows users you need use Command Prompt as Administrator)

do this :

pip install soundfile

pip install torchtune

pip install torchao

For Windows User, Download a "full-shared" build of FFmpeg. Ensure you extract it and add the bin folder (containing the .dll files) to your system Path. 
https://github.com/GyanD/codexffmpeg/releases/tag/8.0.1

------------------------------------------------------------

# For File structure

------------------------------------------------------------

<img width="1179" height="345" alt="image" src="https://github.com/user-attachments/assets/5087e10e-9815-48ff-bbb4-3a21dc1e54d1" />


------------------------------------------------------------

# Download model files

------------------------------------------------------------
Go to ComfyUI/models 

Use HuggingFace Cli download model weights.

type :

1
hf download HeartMuLa/HeartMuLaGen --local-dir ./HeartMuLa


2
hf download HeartMuLa/HeartMuLa-oss-3B-happy-new-year --local-dir ./HeartMuLa/HeartMuLa-oss-3B-happy-new-year

or

hf download HeartMuLa/HeartMuLa-oss-3B --local-dir ./HeartMuLa/HeartMuLa-oss-3B

or 

hf download HeartMuLa/HeartMuLa-RL-oss-3B-20260123 --local-dir ./HeartMuLa/HeartMuLa-RL-oss-3B-20260123


3
hf download HeartMuLa/HeartCodec-oss --local-dir ./HeartMuLa/HeartCodec-oss

or

hf download HeartMuLa/HeartCodec-oss-20260123 --local-dir ./HeartMuLa/HeartCodec-oss-20260123


4
hf download HeartMuLa/HeartTranscriptor-oss --local-dir ./HeartMuLa/HeartTranscriptor-oss




***If you download oss-20260123 for HeartMuLa-3B,  you must need to use HeartCodec-oss-20260123


------------------------------------------------------------

# For Model File structure

------------------------------------------------------------


<img width="1391" height="320" alt="image" src="https://github.com/user-attachments/assets/3b48ff70-2a4f-4f8d-aed2-d0fbc76bb31f" />



------------------------------------------------------------


Model Sources
------------------------------------------------------------

Github Repo: https://github.com/HeartMuLa/heartlib

Paper: https://arxiv.org/abs/2601.10547

Demo: https://heartmula.github.io/

HeartMuLa-oss-3B: https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B

HeartCodec-oss: https://huggingface.co/HeartMuLa/HeartCodec-oss

HeartTranscriptor-oss: https://huggingface.co/HeartMuLa/HeartTranscriptor-oss







Credits
------------------------------------------------------------
HeartMuLa: https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B






