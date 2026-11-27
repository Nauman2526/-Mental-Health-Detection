import React, { useState, useRef, useEffect } from 'react';
import { PenLine, Camera, Mic, Upload, RefreshCw, Square, Sparkles, CheckCircle2, LockKeyhole } from 'lucide-react';
import { AssessmentSubmission } from '../services/api';

interface InputScreenProps {
  onSubmit: (payload: AssessmentSubmission) => void;
}

export const InputScreen: React.FC<InputScreenProps> = ({ onSubmit }) => {
  const [text, setText] = useState('');
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;

  const [isCameraActive, setIsCameraActive] = useState(false);
  const [capturedImage, setCapturedImage] = useState<string | null>(null);
  const [skipFace, setSkipFace] = useState(false);
  const [faceConsent, setFaceConsent] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [recordedAudioBlob, setRecordedAudioBlob] = useState<Blob | null>(null);
  const [audioFilename, setAudioFilename] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [skipVoice, setSkipVoice] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const timerIntervalRef = useRef<any>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  const hasText = Boolean(text.trim());
  const hasFace = Boolean(capturedImage && !skipFace && faceConsent);
  const hasVoice = Boolean(recordedAudioBlob && !skipVoice);
  const readySignals = [hasText, hasFace, hasVoice].filter(Boolean).length;

  useEffect(() => {
    return () => {
      stopCameraTracks();
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const stopCameraTracks = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setIsCameraActive(false);
  };

  const handleStartCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsCameraActive(true);
      setCapturedImage(null);
    } catch (err) {
      alert('Camera access denied or unavailable. Please use the "Upload Photo" option.');
    }
  };

  const handleCapturePhoto = () => {
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
      setCapturedImage(dataUrl);
      setFaceConsent(false);
      stopCameraTracks();
    }
  };

  const handleRetakePhoto = () => {
    setCapturedImage(null);
    setFaceConsent(false);
    handleStartCamera();
  };

  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      alert('Please upload a JPEG, PNG, or WebP image.');
      e.target.value = '';
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      alert('Please upload an image smaller than 5 MB.');
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      setCapturedImage(event.target?.result as string);
      setFaceConsent(false);
      stopCameraTracks();
    };
    reader.readAsDataURL(file);
  };

  const handleStartVoice = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const preferredMimeTypes = [
        'audio/webm;codecs=opus',
        'audio/ogg;codecs=opus',
        'audio/mp4',
      ];
      const selectedMimeType = preferredMimeTypes.find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, selectedMimeType ? { mimeType: selectedMimeType } : undefined);
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };

      recorder.onstop = () => {
        const actualMimeType = recorder.mimeType || audioChunksRef.current[0]?.type || 'audio/webm';
        const blob = new Blob(audioChunksRef.current, { type: actualMimeType });
        const extension = actualMimeType.includes('ogg')
          ? 'ogg'
          : actualMimeType.includes('mp4')
          ? 'm4a'
          : 'webm';
        setRecordedAudioBlob(blob);
        setAudioFilename(`recording.${extension}`);
        setAudioUrl(URL.createObjectURL(blob));
        stream.getTracks().forEach((track) => track.stop());
      };

      recorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);

      timerIntervalRef.current = setInterval(() => {
        setRecordingSeconds((prev) => {
          if (prev >= 29) {
            handleStopVoice();
            return 30;
          }
          return prev + 1;
        });
      }, 1000);
    } catch (err) {
      alert('Microphone access denied or unavailable. Please use "Upload Audio".');
    }
  };

  const handleStopVoice = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
    }
    setIsRecording(false);
  };

  const handleAudioUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 25 * 1024 * 1024) {
      alert('Please upload an audio file smaller than 25 MB.');
      e.target.value = '';
      return;
    }
    setRecordedAudioBlob(file);
    setAudioFilename(file.name);
    setAudioUrl(URL.createObjectURL(file));
  };

  const applyPrompt = (promptText: string) => {
    setText(promptText);
  };

  const handleSubmit = () => {
    const hasActiveText = Boolean(text.trim());
    const hasActiveImage = Boolean(capturedImage && !skipFace);
    const hasActiveVoice = Boolean(recordedAudioBlob && !skipVoice);

    if (!hasActiveText && !hasActiveImage && !hasActiveVoice) {
      alert('Please provide at least one input (written reflection, camera snapshot, or voice recording) to begin.');
      return;
    }

    if (hasActiveImage && !faceConsent) {
      alert('Please consent to sending the selected image to the backend for facial-expression analysis.');
      return;
    }

    onSubmit({
      text: text.trim(),
      imageBase64: capturedImage,
      audioBlob: recordedAudioBlob,
      audioFilename,
      skipFace,
      skipVoice
    });
  };

  return (
    <div className="input-screen">
      <div className="section-header">
        <span className="eyebrow">A private moment to reflect</span>
        <h2>How are you feeling today?</h2>
        <p>
          Share one signal or combine several. Camera and speech are always optional, and every result remains an experimental screening signal.
        </p>
      </div>

      <div className="readiness-bar" aria-live="polite">
        <div>
          <span className="readiness-label">Check-in readiness</span>
          <strong>{readySignals === 0 ? 'Choose at least one input' : `${readySignals} of 3 signals ready`}</strong>
        </div>
        <div className="readiness-dots" aria-hidden="true">
          <span className={hasText ? 'ready' : ''} />
          <span className={hasFace ? 'ready' : ''} />
          <span className={hasVoice ? 'ready' : ''} />
        </div>
        <span className="readiness-privacy"><LockKeyhole size={15} /> You control what is shared</span>
      </div>

      <div className="inputs-grid">
        <section className={`input-card ${hasText ? 'is-ready' : ''}`}>
          <div className="card-header">
            <div className="card-icon text-teal-600">
              <PenLine size={24} />
            </div>
            <div>
              <span className="step-kicker">Step 01 · Recommended</span>
              <h3>Written reflection</h3>
              <p className="card-desc">Put today’s thoughts, mood, or recent pressure into your own words.</p>
            </div>
            {hasText && <CheckCircle2 className="ready-check" size={20} aria-label="Text ready" />}
          </div>

          <div className="guided-prompts">
            <button type="button"
              className="prompt-chip"
              onClick={() =>
                applyPrompt(
                  'I have been feeling deeply stressed and anxious about my upcoming exams and project deadlines. I can barely sleep and constantly feel like I am falling behind.'
                )
              }
            >Academic pressure</button>
            <button type="button"
              className="prompt-chip"
              onClick={() =>
                applyPrompt(
                  'For the past few weeks, I have had trouble falling asleep and wake up feeling exhausted. I have very low motivation and feel emotionally flat.'
                )
              }
            >Fatigue & low mood</button>
            <button type="button"
              className="prompt-chip"
              onClick={() =>
                applyPrompt(
                  'My heart beats fast whenever I think about the future. I feel constant restlessness, tension in my chest, and easily get overwhelmed.'
                )
              }
            >Restlessness</button>
            <button type="button"
              className="prompt-chip"
              onClick={() =>
                applyPrompt(
                  'Overall I am feeling balanced and calm this week. Getting decent sleep, eating well, and handling my daily routine steadily.'
                )
              }
            >Routine check-in</button>
          </div>

          <label htmlFor="reflection" className="sr-only">Written reflection</label>
          <textarea
            id="reflection"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="How have you been feeling lately? Share your thoughts, feelings, or stressors freely..."
            rows={6}
            maxLength={5000}
          />

          <div className="card-footer">
            <span className={`counter ${wordCount >= 20 ? 'counter-ready' : ''}`}>
              {wordCount} words {wordCount < 20 ? '(20+ recommended)' : '✓ Sufficient context'}
            </span>
            <span className="model-tag">RoBERTa (6-Class)</span>
          </div>
        </section>

        <section className={`input-card ${skipFace ? 'is-skipped' : ''} ${hasFace ? 'is-ready' : ''}`}>
          <div className="card-header">
            <div className="card-icon text-indigo-600">
              <Camera size={24} />
            </div>
            <div>
              <span className="step-kicker">Step 02 · Optional</span>
              <h3>Facial affect</h3>
              <p className="card-desc">Capture or upload one clear, front-facing portrait.</p>
            </div>
            {hasFace && <CheckCircle2 className="ready-check" size={20} aria-label="Image ready" />}
          </div>

          <div className="camera-container">
            <video
              ref={videoRef}
              style={{ display: isCameraActive ? 'block' : 'none' }}
              playsInline
              muted
            />
            <canvas ref={canvasRef} style={{ display: 'none' }} />
            {capturedImage && (
              <img src={capturedImage} alt="Captured portrait" className="preview-image" />
            )}
            {!isCameraActive && !capturedImage && (
              <div className="placeholder-box">
                <Camera size={36} className="mx-auto mb-2 text-slate-400" />
                <p>Webcam is currently idle</p>
              </div>
            )}
          </div>

          <div className="camera-controls">
            {!isCameraActive && !capturedImage && (
              <button type="button" onClick={handleStartCamera} className="btn btn-secondary">
                <Camera size={16} /> Open Camera
              </button>
            )}

            {isCameraActive && (
              <button type="button" onClick={handleCapturePhoto} className="btn btn-primary">
                <Sparkles size={16} /> Capture Photo
              </button>
            )}

            {capturedImage && (
              <button type="button" onClick={handleRetakePhoto} className="btn btn-outline">
                <RefreshCw size={16} /> Retake
              </button>
            )}

            <label className="btn btn-upload cursor-pointer">
              <Upload size={16} /> Upload Photo
              <input type="file" accept="image/*" onChange={handlePhotoUpload} style={{ display: 'none' }} />
            </label>
          </div>

          <div className="skip-toggle">
            <label>
              <input
                type="checkbox"
                checked={skipFace}
                onChange={(e) => setSkipFace(e.target.checked)}
              />{' '}
              Skip facial analysis
            </label>
          </div>

          {!skipFace && capturedImage && (
            <div className="skip-toggle">
              <label>
                <input
                  type="checkbox"
                  checked={faceConsent}
                  onChange={(e) => setFaceConsent(e.target.checked)}
                />{' '}
                I consent to one-time backend facial-affect inference for this image.
              </label>
            </div>
          )}

          <div className="card-footer">
            <span className="privacy-note">Image is sent to the backend for inference and is not intentionally stored</span>
            <span className="model-tag">FERPlus (8 Emotions)</span>
          </div>
        </section>

        <section className={`input-card ${skipVoice ? 'is-skipped' : ''} ${hasVoice ? 'is-ready' : ''}`}>
          <div className="card-header">
            <div className="card-icon text-rose-600">
              <Mic size={24} />
            </div>
            <div>
              <span className="step-kicker">Step 03 · Optional</span>
              <h3>Speech transcript</h3>
              <p className="card-desc">Record up to 30 seconds or upload an audio file for transcription.</p>
            </div>
            {hasVoice && <CheckCircle2 className="ready-check" size={20} aria-label="Audio ready" />}
          </div>

          <div className="voice-box">
            <div className="mic-visualizer">
              <div className={`mic-circle ${isRecording ? 'recording' : ''}`}>
                <Mic size={26} className={isRecording ? 'text-red-500' : 'text-slate-600'} />
              </div>
            </div>

            <div className="timer">
              {String(Math.floor(recordingSeconds / 60)).padStart(2, '0')}:
              {String(recordingSeconds % 60).padStart(2, '0')} / 00:30
            </div>

            <p className="voice-prompt">
              Speak naturally: Describe your day, sleep quality, or what thoughts have been prominent.
            </p>

            {audioUrl && (
              <audio controls src={audioUrl} className="w-full mt-3" />
            )}
          </div>

          <div className="voice-controls">
            {!isRecording ? (
              <button type="button" onClick={handleStartVoice} className="btn btn-secondary">
                <Mic size={16} /> {audioUrl ? 'Record Again' : 'Start Recording'}
              </button>
            ) : (
              <button type="button" onClick={handleStopVoice} className="btn btn-danger">
                <Square size={16} /> Stop Recording
              </button>
            )}

            <label className="btn btn-upload cursor-pointer">
              <Upload size={16} /> Upload Audio
              <input type="file" accept="audio/*" onChange={handleAudioUpload} style={{ display: 'none' }} />
            </label>
          </div>

          <div className="skip-toggle">
            <label>
              <input
                type="checkbox"
                checked={skipVoice}
                onChange={(e) => setSkipVoice(e.target.checked)}
              />{' '}
              Skip speech transcription
            </label>
          </div>

          <div className="card-footer">
            <span className="privacy-note">Audio is sent to Groq Whisper for transcription and is not intentionally stored by this app</span>
            <span className="model-tag">Groq Whisper + RoBERTa</span>
          </div>
        </section>
      </div>

      <div className="submit-action-container">
        <button
          type="button"
          onClick={handleSubmit}
          className="btn btn-large btn-gradient"
          disabled={readySignals === 0}
        >
          <Sparkles size={20} /> Review my check-in
        </button>
        <p className="subtext">
          Available signals are combined using experimental weights; results are screening support, not a diagnosis.
        </p>
      </div>
    </div>
  );
};
