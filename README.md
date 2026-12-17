# Interruption Call Assistant (Qwen3 Voice Agent)

A voice-first AI question-answering assistant powered by **Groq Cloud API** (`qwen/qwen3-32b` and other Groq models) and browser-native **Web Speech API** (STT & TTS), featuring **automatic voice interruption (barge-in)** with self-voice echo filtering.

## Features
- **Auto-Interrupt While Speaking**: Interrupt the assistant anytime by speaking a new question—built-in echo filtering (`isSelfVoiceEcho`) ignores the assistant's own speaker output.
- **No Reasoning Leakage**: Blocks `<think>` / reasoning blocks at both the Groq API level (`reasoning_effort: "none"`, `reasoning_format: "hidden"`) and stream filter level so only direct answers are displayed and spoken.
- **Zero External Python Dependencies**: Uses Python standard library (`http.server`, `urllib.request`) for the local web server and Groq API proxy.

## Setup & Run
1. Copy `.env.example` to `.env` and set your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
2. Start the app on Windows using `start.bat`, or run manually:
   ```powershell
   python server.py --open
   ```
3. Open `http://127.0.0.1:8765` in Microsoft Edge or Google Chrome and allow microphone access.
