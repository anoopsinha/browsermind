# BrowserMind

Voice-controlled browser agent powered by **Gemini 3.1 Flash Live API** + **Google ADK** + **browser-harness**.

## Architecture

```
User Voice → FastAPI WebSocket → ADK LiveRequestQueue → Gemini Live 3.1
                                                              ↕
Browser Screenshots ← browser-harness daemon ← CDP ← Chrome (port 9222)
```

- **Frontend**: Vite + React + TypeScript — three-panel UI (transcript | browser viewport | action log)
- **Backend**: FastAPI with bidi WebSocket streaming via ADK `run_live()`
- **Browser**: browser-harness daemon connects to Chrome via CDP

## Prerequisites

1. **Chrome** running with remote debugging enabled:
   ```bash
   /Applications/Google\ Chrome.app/Contents/MacOS/Google\ Chrome --remote-debugging-port=9222
   ```

2. **browser-harness** installed and on `$PATH` (must be in `../browser-harness/` relative to this project)

3. **Gemini API key** in `backend/.env`

## Setup

### Backend

```bash
cd backend
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

pip install -r requirements.txt
python main.py
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` and click **Start Session**.

## How It Works

1. You speak into the mic — audio streams to Gemini Live via WebSocket
2. Gemini sees browser screenshots (injected periodically) and decides actions
3. Actions execute via browser-harness CDP tools (navigate, click, type, scroll)
4. After each action, a fresh screenshot is captured and streamed to both the UI and the agent
5. The agent narrates what it's doing via voice
