# 🎬 PySub: Auto-Transcribe and Translate Subtitles from Video

**PySub** is a command-line utility that transcribes audio from video files and optionally translates the text into another language using either [OpenAI](https://platform.openai.com/) or [Ollama](https://ollama.com/) as the language model provider. Subtitles are exported in `.srt` format and are fully timestamped.

![Image](https://github.com/user-attachments/assets/deead36e-4be1-47a4-badf-8735264d24e9)

---

## ✨ Features

- 🎧 Audio extraction from `.mp4` videos to `.mp3`
- 📝 Automatic English transcription using OpenAI Whisper
- 🌐 Optional translation into other languages (e.g. Thai, Isan, etc.)
- 🔄 Switch between OpenAI or Ollama (local LLM) via config file
- 📄 Outputs clean `.srt` subtitle files (auto-organized in `subs/` folder) in the same directory as the input video.
- 🧹 Auto-cleaning temporary workspace (`temp_workspace/chunks`)
- 📦 JSON-based configuration with schema validation
- 📋 Logging with translation line tracking and error handling

---

## 📂 Example Usage

```bash
python main.py input_video.mp4 output_subtitles.srt --config config.json
```

---

##  Example Output (.srt)

```srt
1
00:00:00,000 --> 00:00:03,000
ขอบคุณที่อยู่กับฉัน

2
00:00:03,001 --> 00:00:06,000
ฉันรักคุณมาก
```

---

## ⚡ Quick Start

Follow these steps to set up and run the project:

### 1. 🐍 Environment Setup
Create and activate a virtual environment to keep dependencies clean.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt
```

### 2. 🛠️ Install FFmpeg
This project requires FFmpeg. You can install it automatically into your virtual environment using the provided script:

```powershell
# Downloads and installs ffmpeg/ffprobe directly into .venv\Scripts
powershell -ExecutionPolicy Bypass -File install_ffmpeg_venv.ps1
```

### 3. ⚙️ Configuration
Create a `config.json` file in the root directory. You can base it on `config.sample.json`.

**Example `config.json`:**
```json
{
  "translate": true,
  "target_language": "English",
  "api_key": "sk-...",                 // Only needed for OpenAI
  "provider": "ollama",               // "openai" or "ollama"
  "ollama_model": "qwen3:14b",        // Your specific model
  "ollama_model_context_length": 8192 // Adjust based on your VRAM (e.g. 4096, 8192, 16384)
}
```

### 4. 🚀 Run
Execute the script pointing to your video file:

```powershell
python main.py "C:\path\to\video.mp4" "output_filename.srt" --config config.json
```

---

## 📦 Dependencies

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```
jsonschema==4.24.0
moviepy==2.2.1
openai==1.86.0
openai_whisper==20240930
Requests==2.32.4
srt==3.5.3
```

### ⚡ Optional: Enable GPU Acceleration (CUDA)
To make Whisper run much faster on your NVIDIA GPU, uninstall the default torch and install the CUDA-enabled version:

```powershell
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
*(Note: Use `cu118` or `cu124` depending on your drivers if `cu121` doesn't work)*

---

## 🔧 Local Ollama Setup

If using `provider: "ollama"` in your config:

1. Install [Ollama](https://ollama.com/)
2. Pull a supported model (e.g. `gemma:7b` or `llama3`):
   ```bash
   ollama pull gemma:7b
   ollama run gemma:7b
   ```
3. Ensure it's running at `http://localhost:11434`

---

## 🛡️ API Key Safety

Never commit API keys to your repo. Use `.gitignore`, environment variables, or secured config files.  
If a key has leaked in Git history, refer to [Removing sensitive data from Git](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).

---
## 🛠️ Troubleshooting & Logs

**Logs:**  
Detailed logs, including CUDA/GPU errors and processing details, are saved to: `logs/pysub.log`

**Common Issues:**
- **CUDA Warning:** If you see "CUDA not available", the script will automatically fallback to CPU. Check logs for details.
- **FFmpeg Error:** Ensure you ran the `install_ffmpeg_venv.ps1` script.

---

## 📁 Folder Structure

```
├── main.py
├── config.json
├── requirements.txt
├── schemas/
│   └── pysub.schema.json
├── temp_workspace/    (Created automatically)
│   ├── temp_audio.mp3
│   └── chunks/
├── logs/
│   └── pysub.log
├── output.srt
```

---

## 🚀 Roadmap

- [ ] Batch processing of multiple video files
- [ ] GUI wrapper
- [ ] Translation memory / caching
- [ ] `.vtt` subtitle support

---

## 📄 License

MIT License © 2025 Christopher M. Horlick  
This project is not affiliated with OpenAI or Ollama.

---
