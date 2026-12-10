# Fast-DPDFNet Noise Cancellation

Clean Mic includes a native Rust ONNX runtime for [`suyash-singh101/fast-dpdfnet`](https://github.com/suyash-singh101/fast-dpdfnet) and upstream [`Ceva-IP/DPDFNet`](https://github.com/ceva-ip/DPDFNet) speech enhancement models.

## RNNoise vs. Fast-DPDFNet

| | **RNNoise** (default) | **Fast-DPDFNet** |
| --- | --- | --- |
| Best for | Fans, AC, keyboard/mouse clicks, steady room noise | Competing background voices, street traffic, horns, cafes |
| Download required | None (built in) | Baseline 16 kHz & DPDFNet-2 HR 48 kHz bundled in installer; optional presets ~10–12 MB |
| Sample rate | 48 kHz native | 16 kHz (wideband) or 48 kHz HR (fullband) |
| Chunk latency | 10 ms | 10 ms (`t1`) or 40 ms (`seq_bt_v1`) |
| CPU usage | Very low | Low (runs 100% locally on CPU via ONNX Runtime) |

## Using Fast-DPDFNet in Clean Mic

1. Open the **Cleaning** tab.
2. Under **Noise canceller**, choose **Fast-DPDFNet**.
3. **Baseline (16 kHz QInt8)** and **DPDFNet-2 HR (48 kHz QInt8)** are pre-bundled directly in the Windows installer and work offline immediately.
4. To try additional presets (`DPDFNet-2`, `DPDFNet-4`), pick one from the **Model** dropdown and click **Download model** (saved to `%LOCALAPPDATA%\com.simplecleanmic.app\models\`).

### Built-in downloadable presets

| Preset ID | Sample rate | Size | Notes |
| --- | :---: | :---: | --- |
| `baseline` | 16 kHz | ~8.7 MB (~2.8 MB QInt8) | Fastest; supports `fast-dpdfnet` `seq_bt_v1` and `QInt8` exports |
| `dpdfnet2_48khz_hr` | 48 kHz | ~10.5 MB | Fullband 48 kHz voice quality with zero resampling |
| `dpdfnet2` | 16 kHz | ~10.2 MB | Balanced DPRNN quality and CPU usage |
| `dpdfnet4` | 16 kHz | ~11.6 MB | Higher quality in very noisy environments |

## Using `fast-dpdfnet` Optimized Models (`seq_bt_v1` & `QInt8`)

For maximum CPU savings (up to 68–84% lower CPU and 67% smaller model files via `seq_bt_v1` and per-channel `QInt8`), you can export optimized `.onnx` models with `scripts/prepare-fast-dpdfnet.py`:

```powershell
pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet.git"
npm run prepare:dpdfnet -- --model baseline --mode bt --chunk-frames 4
```

You can also optimize DPRNN or 48 kHz HR models in drop-in `t1` mode:

```powershell
npm run prepare:dpdfnet -- --model dpdfnet2_48khz_hr --mode t1
```

Clean Mic automatically prefers optimized files (`*_bt_t4_qint8.onnx`, `*_bt_fp32.onnx`, `*_t1_qint8.onnx`, `*_t1_fp32.onnx`) whenever they are present in:
- `%LOCALAPPDATA%\com.simplecleanmic.app\models\`
- `<app-install-dir>\models\` (populated from `src-tauri/models/` at build time)

You can also point directly to any `.onnx` file on disk using the **Custom .onnx model** field (paste a path or click **Browse…**) in the Cleaning tab, or by setting the `CLEAN_MIC_DPDFNET_MODEL` environment variable before launching Clean Mic.

## How the Rust Runtime Works

Implemented in [`src-tauri/src/dpdfnet.rs`](../src-tauri/src/dpdfnet.rs) and [`src-tauri/src/audio.rs`](../src-tauri/src/audio.rs):

- **Metadata-driven backend selection:** Inspects ONNX custom metadata at load time to choose between:
  - **`seq_bt_v1` backend** (12 inputs / 10 outputs, embedded base64 ERB filterbank, EMA normalization, dynamic or fixed chunk size `T`, exact port of `fast-dpdfnet`'s `streamer.py`).
  - **`t1` backend** (2 inputs / 2 outputs, infers `win_len`, `hop`, and sample rate dynamically from the spec tensor shape).
- **Load-time validation & warmup:** Runs a silent dry-run pass off the audio thread when loading a model, catching mismatched tensor shapes immediately and warming up ONNX Runtime before audio starts.
- **Off-callback DSP thread:** The WASAPI capture callback only downmixes, resamples, and pushes into a lock-free ring buffer; ONNX inference and DSP run on a dedicated `audio-dsp` worker thread with hot-swappable denoisers (no stream teardown on model switches).
- **Zero-allocation DSP:** Uses `realfft` for Vorbis-windowed causal STFT/ISTFT and a Kaiser-windowed sinc rational FIR resampler for 48 kHz ↔ 16 kHz / 8 kHz conversion (passthrough at 48 kHz). Note that prebuilt ONNX Runtime CPU binaries require an x86-64 CPU with AVX2.
- **Denoised VAD:** Derives speech probability from the denoised output energy against an adaptive floor so Clean Mic's voice gate, AGC, and live status indicator work seamlessly—including for quiet microphones and sustained speech.
