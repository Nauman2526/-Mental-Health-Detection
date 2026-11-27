import { MultimodalApiResponse } from '../types';

const API_BASE = '/api';

export async function checkBackendHealth(): Promise<{
  status: string;
  groq_api_configured: boolean;
  active_models: Record<string, string>;
  components?: Record<string, { ready: boolean; [key: string]: unknown }>;
}> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    return {
      status: 'offline',
      groq_api_configured: false,
      active_models: {}
    };
  }
}

export interface AssessmentSubmission {
  text: string;
  imageFile?: File | null;
  imageBase64?: string | null;
  audioBlob?: Blob | null;
  audioFilename?: string | null;
  skipFace: boolean;
  skipVoice: boolean;
}

export async function submitMultimodalAssessment(
  payload: AssessmentSubmission
): Promise<MultimodalApiResponse> {
  const formData = new FormData();

  formData.append('text', payload.text || '');
  formData.append('skip_face', payload.skipFace ? 'true' : 'false');
  formData.append('skip_voice', payload.skipVoice ? 'true' : 'false');

  if (payload.imageFile && !payload.skipFace) {
    formData.append('image', payload.imageFile);
  } else if (payload.imageBase64 && !payload.skipFace) {
    formData.append('image_base64', payload.imageBase64);
  }

  if (payload.audioBlob && !payload.skipVoice) {
    formData.append('audio', payload.audioBlob, payload.audioFilename || 'recording.webm');
  }

  const response = await fetch(`${API_BASE}/analyze/multimodal`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(`Server returned HTTP ${response.status}: ${errorBody}`);
  }

  return await response.json();
}
