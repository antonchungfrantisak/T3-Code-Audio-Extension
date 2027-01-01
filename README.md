# T3 Code Audio Extension

This extension records long conversations inside T3 Code, a desktop app for coding chats. It transcribes each recording locally with speaker labels and sends the finished transcript into the chat.

## What It Does

- Adds a record button, pause and stop controls, and a recordings library menu to the built T3 Code interface on macOS.
- Uploads audio in 30-second blocks over HTTP to `receiver.py`, which checks a bearer token and origin header before assembling a 16 kHz mono WAV file.
- Starts `live.py` and `live_decode.mjs` during recording so that speech recognition and speaker diarization keep up before you press stop.
- Falls back to `pipeline/transcribe_with_speakers.py` for the full WAV file if the live pass fails or arrives late.
- Watches T3 Code messages with `shared_files.py` and sends attached sound files through the same transcription queue.
- Delivers the finished transcript to the selected chat through `worker.py` and the T3 command line tool.

## What You Need

- A T3 Code installation with a built macOS frontend folder that has `index.html`, an `assets` folder, and a `pcmWorklet-*.js` bundle.
- Python 3 with `numpy`, `psutil`, `onnxruntime`, `sherpa-onnx`, `soundfile`, `scipy`, `scikit-learn`, `pyannote.core`, and `pyannote.metrics`. Install `av` (PyAV) as well if you want `shared_files.py` to decode attached audio files.
- Node.js 22 or newer with the `transcribe-cpp` package installed.
- Speech and speaker models stored outside this repository: `cohere-transcribe-2.0-Q8_0.gguf` (or `cohere-transcribe-2.0-nano-Q8_0.gguf`), `silero-vad-v6.2-F32.gguf`, `silero_vad.onnx`, an exported `sortformer-v2` ONNX folder (`sortformer-v2.onnx`, `mel_fb.npy`, `mel_window.npy`), `3dspeaker_campplus_zh_en.onnx`, and `sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx`.
- An HTTPS reverse proxy in front of `receiver.py` when the macOS app connects to a remote server.

## Installation

1. Clone the repository on the machine that runs transcription.
2. Copy the environment variables from `env.example` into your shell or service manager. Set `T3_HOME`, `T3_AUDIO_PIPELINE_PYTHON`, `T3_AUDIO_MODELS_DIR`, `T3_AUDIO_COHERE_MODEL`, `T3_AUDIO_SILERO_VAD_GGUF`, `T3_AUDIO_SORTFORMER_MODEL_DIR`, and `T3_AUDIO_TRANSCRIBE_CPP` as needed.
3. On macOS, copy `mac/config.example.json` to a private location outside the T3 Code frontend folder and restrict its permissions with `chmod 600`. Fill in `baseUrl`, `token`, and `environmentId`. You can set `allowedHost` and `environmentName` to restrict the HTTPS host name and label the tooltip.
4. Check and patch a clean copy of the built T3 Code frontend:

```sh
python3 mac/patch.py check /path/to/dist
python3 mac/verify.py /path/to/dist
python3 mac/patch.py install /path/to/dist --config /path/to/private-config.json
```

5. Start the receiver and worker on the transcription machine, pointing both at the same queue directory:

```sh
python receiver.py --host 127.0.0.1 --port 8447 --root /path/to/queue --token-file /path/to/token --origin t3code://app
python worker.py --root /path/to/queue --deliver
```

## Use

Click the record button in the T3 Code composer to start a conversation recording bound to the current chat or project. Open the recordings icon beside it to check upload progress, retry a failed recording, or remove saved audio.

To run the unit tests that need no models, microphone, network, or running T3 Code server:

```sh
python -m unittest test_worker test_receiver test_status test_removal
```

## Limits

- The macOS patch targets specific anchors inside the built T3 Code frontend and was checked against version 0.1.18. If a later T3 Code build changes those anchors, `mac/patch.py` refuses to install and you must update the patterns before applying it to an unchanged release.
- `mac/patch.py install` and `remove` run on macOS. `worker.py` uses Windows `msvcrt` file locking, and `recording_removal.py` uses Windows PowerShell to move files to the Recycle Bin.
- Model weights are excluded from this repository, so you must download and place them yourself.
- The installed `index.html` holds the bearer token in plain text so that the browser context can upload chunks. Keep the patched frontend folder and config file private.

## Credits

`third_party/t3-code/audio.ts` is copied unchanged from [T3 Code](https://github.com/pingdotgg/t3code) under the MIT License (`third_party/t3-code/LICENSE`). External models and libraries listed in `LICENSE-THIRD-PARTY.md` come from [silero-vad](https://github.com/snakers4/silero-vad), [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), and [pyannote-audio](https://github.com/pyannote/pyannote-audio).
