# Third-Party Code and Model Notices

## Bundled Third-Party Code

- `third_party/t3-code/audio.ts` is copied unchanged from [T3 Code](https://github.com/pingdotgg/t3code) (`apps/server/src/speech/audio.ts`), licensed under the MIT License (Copyright (c) 2026 T3 Tools Inc.). The full license text is in `third_party/t3-code/LICENSE`.

## External Packages and Models (Not Bundled)

Install these separately under their own licenses:

- **transcribe-cpp** (`transcribe-cpp`): Node bindings used by `live_decode.mjs` and `pipeline/transcribe_chunks.mjs`.
- **Cohere Transcribe 2.0 GGUF** (`cohere-transcribe-2.0-Q8_0.gguf` or `cohere-transcribe-2.0-nano-Q8_0.gguf`): speech recognition model loaded by `transcribe-cpp`.
- **Silero VAD** (`silero-vad-v6.2-F32.gguf` and `silero_vad.onnx`): voice activity detection from [snakers4/silero-vad](https://github.com/snakers4/silero-vad).
- **NVIDIA Sortformer v2** (exported ONNX model with `mel_fb.npy` and `mel_window.npy`): streaming speaker diarization from [NVIDIA NeMo](https://github.com/NVIDIA/NeMo).
- **3D-Speaker Cam++** (`3dspeaker_campplus_zh_en.onnx`): speaker embedding model via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- **pyannote segmentation 3.0** (`sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx`): segmentation model via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and [pyannote-audio](https://github.com/pyannote/pyannote-audio).
- **Python packages**: `numpy`, `psutil`, `onnxruntime`, `sherpa-onnx`, `soundfile`, `scipy`, `scikit-learn`, `pyannote.core`, `pyannote.metrics`, and `av` (PyAV, required only for `shared_files.py`).
