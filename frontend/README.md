# 🌐 MindPulse AI — Frontend (React + TypeScript + Vite)

This is the interactive web client for the Final Year Project **Multimodal Mental Health Detection System (Text, Face, Voice)**.

---

## 🎨 Features & Multi-Screen Workflow

Built strictly in accordance with **Section 11 (Mockups)** of the FYP proposal:

1. **Screen 1 (Input Workflow):**
   - ✍️ **Text Reflection:** Text area with live word counter and guided reflection chips (*Academic Pressure, Fatigue & Low Mood, Restlessness, Routine Check-In*).
   - 👁️ **Facial Affect (Camera):** Live webcam feed, photo snapshot to canvas, validated JPEG/PNG/WebP upload fallback, explicit inference consent, and truthful unavailable/no-face states.
   - 🎙️ **Speech Transcript:** Microphone audio recorder with a 30-second countdown, playback, and file-upload fallback. The real audio type is preserved and sent to Groq Whisper; RoBERTa analyzes the transcript, not vocal tone.
   - ⚖️ **Graceful Skip Toggles:** Checkboxes to skip camera or voice if desired (the backend automatically re-weights remaining modalities).
2. **Screen 2 (Processing State):**
   - Multi-stage neural network progress tracker animating: *Text RoBERTa -> Face FERPlus -> Voice Whisper -> Multimodal Fusion -> Clinical RAG + LLaMA 3*.
3. **Screen 3 (4-Panel Results View):**
   - **Panel 1:** Individual modality breakdown (Text, Face, Voice cards with scores and progress meters).
   - **Panel 2:** Unified multimodal assessment badge, color-coded severity circle, and full probability distribution bars.
   - **Panel 3:** Sanitized Markdown rendering of knowledge-grounded supportive guidance. Raw model HTML is disabled.
   - **Panel 4:** Current Pakistan resources: Rescue 1122, Umang (`0311-7786264`), Rozan (`0304-111-1741` / `0800-22-444`), and Taskeen (`0316-8275336`), plus the mandatory disclaimer.
4. **Emergency Crisis Overlay:**
   - Full emergency protocol overlay that activates for crisis-language patterns or a high `Highly Depressed` score. It provides contacts; it is not an emergency-response service.

---

## 🚀 Step-by-Step Setup Guide

### Step 1: Open Terminal in Frontend Directory
```powershell
cd "d:\RAW DATA\Nomi Fyp\frontend"
```

### Step 2: Install Node Dependencies
*(Ensure Node.js is installed on your computer)*
```powershell
npm install
```

### Step 3: Run the Development Server
```powershell
npm run dev
```

### Step 4: Open in Your Browser
Once started, the terminal will show your local link:
```
👉 Local: http://localhost:5173/
```
Open this URL in Google Chrome, Edge, or Firefox.

> **Note on Backend Connection:**
> The frontend automatically forwards all `/api/*` requests to your FastAPI server running at `http://127.0.0.1:8000` via the Vite proxy configuration (`vite.config.ts`).
> Make sure your FastAPI backend is running first!

---

## 🏗️ Building for Production
To generate a production-ready static build:
```powershell
npm run build
```
This will compile TypeScript and bundle assets into `frontend/dist/`.

## Privacy and interpretation

- Text and images are sent to the configured FastAPI backend. Audio is sent through that backend to Groq Whisper for transcription; this external processing is disclosed beside the consent control.
- The client limits images to 5 MB and audio to 25 MB; the backend repeats validation.
- Object URLs used for local previews are revoked when replaced or unmounted.
- Face and speech results are supporting signals only. Fusion scores and severity bands are experimental and are not clinically calibrated.
- The UI reports unavailable, invalid, and no-face states explicitly instead of substituting a successful-looking result.

---

## 📁 Directory Structure

```
frontend/
├── package.json               # Dependencies & scripts
├── tsconfig.json              # TypeScript configuration
├── vite.config.ts             # Vite configuration with API proxy
├── index.html                 # Main HTML mounting point
├── README.md                  # This setup guide
└── src/
    ├── main.tsx               # React application entry point
    ├── App.tsx                # Main state controller & screen manager
    ├── index.css              # Calming, medical-grade styling
    ├── types/
    │   └── index.ts           # Complete TypeScript interfaces
    ├── services/
    │   └── api.ts             # FastAPI client
    └── components/
        ├── Navbar.tsx             # Brand header & connection badge
        ├── DisclaimerBanner.tsx   # Top mandatory medical disclaimer
        ├── InputScreen.tsx        # Screen 1 (Text, Camera, Voice)
        ├── ProcessingScreen.tsx   # Screen 2 (5-stage neural animation)
        ├── ResultsScreen.tsx      # Screen 3 (4-panel results container)
        ├── ModalityCards.tsx      # Panel 1 (Text, Face, Voice signals)
        ├── UnifiedAssessment.tsx  # Panel 2 (Fused condition & bars)
        ├── AIAdvicePanel.tsx      # Panel 3 (LLaMA-3 conversational advice)
        ├── ResourcesPanel.tsx     # Panel 4 (Pakistan Helplines & disclaimer)
        └── CrisisModal.tsx        # Emergency crisis escalation overlay
```
