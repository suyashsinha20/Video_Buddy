# VideoBuddy - AI Video Assistant

VideoBuddy is a local Streamlit app for turning meeting recordings into transcripts, summaries, action items, decisions, and open questions. You can ask follow-up questions about a meeting using retrieval-augmented generation (RAG).

The interface is served by Streamlit; there is no separate frontend build step.

## Features

- Analyze an uploaded audio/video file or a YouTube video URL.
- Transcribe English audio locally with Whisper.
- Transcribe Hinglish audio and translate it to English with Sarvam AI.
- Generate a meeting title, summary, action items, key decisions, and open questions with Groq `openai/gpt-oss-120b`.
- Ask questions grounded in the meeting transcript.
- Export notes as Markdown and optionally save analyses to a local history database.

Uploads are limited to 200 MB. Supported extensions are AAC, FLAC, M4A, MKV, MOV, MP3, MP4, OGG, WAV, and WEBM. YouTube URLs must use HTTPS and a supported YouTube host.

## Project workflow

1. **Provide a source.** Paste a YouTube URL or upload an audio/video file in the sidebar.
2. **Prepare the audio.** The app downloads audio from YouTube when needed, converts input audio to mono 16 kHz WAV, and splits it into 10-minute chunks.
3. **Transcribe.** English uses the local Whisper model. Hinglish uses Sarvam's speech-to-text translation API, sending audio in 25-second pieces and returning an English transcript.
4. **Analyze the transcript.** Groq generates a short title, a summary, action items, key decisions, and open questions.
5. **Build the meeting search index.** The transcript is split into smaller passages, embedded with `all-MiniLM-L6-v2`, and stored in Chroma. The assistant retrieves relevant passages to answer questions using the transcript as its source.
6. **Review and save.** Read the results, add notes, export notes, and optionally save the analysis to local history.

## Requirements

- Python 3.10 or later.
- FFmpeg available on your `PATH` for audio/video conversion.
- Node.js for yt-dlp's JavaScript runtime when processing YouTube URLs.
- A Groq API key for title generation, summaries, insights, and chat.
- A Sarvam API key only when using the Hinglish transcription option.

The first English analysis may take longer because Whisper downloads its selected model (default: `small`) if it is not already cached. The embedding model is also downloaded the first time the RAG index is built.

## Installation

### 1. Install system dependencies

On macOS with Homebrew:

```bash
brew install ffmpeg node
```

On other operating systems, install FFmpeg and Node.js using the package manager or installers for your platform, and make sure `ffmpeg` and `node` are available in the terminal.

Check the commands are available:

```bash
ffmpeg -version
node --version
```

### 2. Create and activate a virtual environment

Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell, activate the environment with:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API keys

Copy the example environment file and edit it:

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Set `SARVAM_API_KEY` as well if you plan to use Hinglish transcription. Keep `.env` private and never commit real API keys.

Available settings:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | Not set | Calls Groq `openai/gpt-oss-120b` for meeting analysis and chat. |
| `SARVAM_API_KEY` | Hinglish only | Not set | Authenticates Hinglish transcription and translation requests. |
| `WHISPER_MODEL` | No | `small` | Selects the local Whisper model for English transcription. |
| `SARVAM_STT_MODEL` | No | `saaras:v2.5` | Selects the Sarvam model for Hinglish transcription. |

## Run the Streamlit app

Activate the virtual environment, then run:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>). To stop the app, press `Ctrl+C` in the terminal running it.

In the app:

1. Enter a YouTube URL **or** upload a media file (choose one source).
2. Select English or Hinglish.
3. Click **Analyze Video & Meet Your Assistant** and wait for the pipeline to finish.
4. Review the summary, insights, transcript, and assistant responses.
5. Optionally select **Save to History**. Saved entries can be reopened from the sidebar.

## Optional command-line workflow

`main.py` provides a terminal-based alternative:

```bash
python main.py
```

When prompted, enter a YouTube URL or local media path, then choose `english` or `hinglish`. The CLI runs the same analysis stages and provides a text chat loop; type `exit`, `quit`, or `q` to leave the chat.

## Tests

Run the unit tests from the project root with:

```bash
python -m unittest discover -s tests -v
```

## Local data and current limitations

- Saved meeting text and notes are stored in `video_assistant_history.sqlite3` in the project root.
- The Chroma transcript index is stored in `vector_db/`.
- YouTube downloads and converted audio are stored in `downloads/`. Uploaded source files are handled in a temporary directory that is cleaned up after analysis.
- Saving a meeting does not save the original media or the RAG chat index. Reopened history is available for review, but chat is not available until a meeting is analyzed again.
- The **Share** and **Deploy** controls are not configured. The chapter labels shown in the player are examples; timestamped chapter generation and seeking are not currently implemented.
