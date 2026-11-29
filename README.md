# AURA

AURA is a real-time, voice-first assistant built with LiveKit Agents. It can listen and reply in Hindi, Punjabi, or English, search the web, answer weather questions, and optionally wait for a wake word before sending audio to speech recognition.

## What it includes

- Streaming speech recognition with Sarvam, Soniox, or ElevenLabs.
- Groq-hosted language models and speech synthesis through Sarvam Bulbul or Bakbak.
- Language-aware replies and voices for Hindi, Punjabi, and English.
- Web search through Tavily, with optional Exa search, plus weather from Open-Meteo.
- Optional wake word detection, interruption controls, and a terminal dashboard.
- Usage and cost tracking with configurable provider pricing.

## Requirements

- Python 3.12 or 3.13 is recommended. `openwakeword` depends on ONNX Runtime and SciPy, which may not yet support every Python release.
- A microphone and audio output device.
- Linux: PortAudio runtime (`libportaudio2`).
- API keys for the providers you plan to use. At minimum, configure a Groq key and credentials for the selected speech providers.

## Setup

```bash
git clone https://github.com/iamlakshit69/AURA.git
cd AURA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-livekit.txt
```

On Ubuntu, install the PortAudio runtime if needed:

```bash
sudo apt install libportaudio2
```

Create a local `.env` file for API credentials (never commit this file):

```dotenv
GROQ_API_KEY=your_groq_key
SARVAM_API_KEY=your_sarvam_key
# Add keys for the selected providers and features:
SONIOX_API_KEY=
ELEVEN_API_KEY=
TAVILY_API_KEY=
EXA_API_KEY=
BAKBAK_API_KEY=
```

Provider choices, model names, voices, wake-word settings, and other tuning options can be set in a local `settings.env` file. The application has defaults; see `settings.py` and the configuration comments in `Structure-II.py` for supported options. Keep your personal `settings.env` out of Git.

Prices are configured in `prices.ini`. Update entries when changing models so cost estimates match your provider plans. The application can prompt for missing model prices at startup, or you can run `python price_check.py`.

## Run

Start the assistant in LiveKit's console mode:

```bash
python Structure-II.py console
```

Use headphones when possible to reduce microphone feedback. The dashboard displays assistant state, language, usage, and estimated cost. See the keyboard hints shown by the dashboard for controls.

## Utilities

```bash
python cost_report.py       # summarize recorded usage and costs
python price_check.py       # review or update model pricing
python test_wakeword.py     # tune wake-word detection with a microphone
```

`bench_search.py` can compare configured search providers. The tests for the standalone Bakbak client and wake-word gate can be run with `python -m unittest` when their dependencies are installed.

## Configuration and data

API credentials belong in `.env`. Local settings belong in `settings.env`. Runtime logs and usage/cost CSV files are generated locally and may contain private or identifying information; they are excluded from Git.

The main entry point is `Structure-II.py`. Provider setup lives in `stt_factory.py`, `tts_factory.py`, and `search_providers.py`; configuration and pricing are handled by `settings.py` and `pricing.py`.
