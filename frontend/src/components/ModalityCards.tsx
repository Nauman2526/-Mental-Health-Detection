import React from 'react';
import { PenLine, Camera, Mic, Layers3 } from 'lucide-react';
import { MultimodalApiResponse } from '../types';

interface ModalityCardsProps {
  modalities: MultimodalApiResponse['modalities'];
}

export const ModalityCards: React.FC<ModalityCardsProps> = ({ modalities }) => {
  const textData = modalities.text;
  const faceData = modalities.face;
  const voiceData = modalities.voice;
  const faceLabel =
    faceData?.status === 'unavailable'
      ? 'Model unavailable'
      : faceData?.status === 'no_face_detected'
      ? 'No face detected'
      : faceData?.status === 'inference_error'
      ? 'Inference failed'
      : faceData?.prediction || 'Skipped / N/A';
  const voiceLabel =
    voiceData?.status === 'unavailable'
      ? 'Transcription unavailable'
      : voiceData?.status === 'transcription_error'
      ? 'Transcription failed'
      : voiceData?.status === 'no_speech'
      ? 'No speech detected'
      : voiceData?.prediction || 'Skipped / N/A';

  return (
    <div className="panel-card panel-signals">
      <div className="panel-header">
        <h4><Layers3 size={18} /> Signal summary</h4>
        <span className="panel-badge">By input</span>
      </div>

      <div className="signals-container">
        <div className="signal-card">
          <div className="signal-title">
            <span className="flex items-center gap-2">
              <PenLine size={16} className="text-teal-600" /> Written Text
            </span>
            <strong className="signal-value signal-value-text">{textData?.prediction || 'Skipped / N/A'}</strong>
          </div>
          <div className="progress-bar-bg">
            <div
              className="progress-bar-fill progress-text"
              style={{ width: `${Math.round((textData?.confidence || 0) * 100)}%` }}
            />
          </div>
          <span className="signal-conf">
            {textData?.confidence
              ? `Confidence: ${Math.round(textData.confidence * 100)}%`
              : 'Not evaluated'}
          </span>
        </div>

        <div className="signal-card">
          <div className="signal-title">
            <span className="flex items-center gap-2">
              <Camera size={16} className="text-indigo-600" /> Facial Expression
            </span>
            <strong className="signal-value signal-value-face">{faceLabel}</strong>
          </div>
          <div className="progress-bar-bg">
            <div
              className="progress-bar-fill progress-face"
              style={{ width: `${Math.round((faceData?.confidence || 0) * 100)}%` }}
            />
          </div>
          <span className="signal-conf">
            {typeof faceData?.confidence === 'number'
              ? `Confidence: ${Math.round(faceData.confidence * 100)}% (${faceData.prediction})`
              : faceData?.error || faceData?.warnings?.[0] || 'Not evaluated'}
          </span>
          {faceData?.warnings && faceData.warnings.length > 0 && typeof faceData.confidence === 'number' && (
            <p className="signal-conf">{faceData.warnings.join(' ')}</p>
          )}
        </div>

        <div className="signal-card">
          <div className="signal-title">
            <span className="flex items-center gap-2">
              <Mic size={16} className="text-rose-600" /> Speech Transcript
            </span>
            <strong className="signal-value signal-value-voice">{voiceLabel}</strong>
          </div>
          <div className="progress-bar-bg">
            <div
              className="progress-bar-fill progress-voice"
              style={{ width: `${Math.round((voiceData?.confidence || 0) * 100)}%` }}
            />
          </div>
          <span className="signal-conf">
            {typeof voiceData?.confidence === 'number'
              ? `Confidence: ${Math.round(voiceData.confidence * 100)}%`
              : voiceData?.transcript
              ? 'Transcribed'
              : voiceData?.warning || voiceData?.error || 'Not evaluated'}
          </span>
          {voiceData?.transcript && (
            <p className="transcript-preview">
              “{voiceData.transcript.slice(0, 100)}{voiceData.transcript.length > 100 ? '…' : ''}”
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
