export type MentalHealthCondition =
  | 'Normal'
  | 'Anxiety'
  | 'Stress'
  | 'Bipolar'
  | 'Personality Disorder'
  | 'Highly Depressed';

export type SeverityLevel = 'normal' | 'mild' | 'moderate' | 'high';

export interface ModalityProbabilities {
  [key: string]: number;
}

export interface TextModalityResult {
  status?: 'success' | 'unavailable' | 'invalid_input';
  available?: boolean;
  evaluated?: boolean;
  prediction: MentalHealthCondition | null;
  confidence: number;
  probabilities: ModalityProbabilities;
  error?: string;
  warning?: string;
}

export interface FaceModalityResult {
  status?: 'success' | 'unavailable' | 'no_face_detected' | 'inference_error';
  available?: boolean;
  evaluated?: boolean;
  prediction?: string | null;
  confidence?: number | null;
  probabilities: ModalityProbabilities;
  face_detected?: boolean;
  faces_detected?: number;
  fusion_eligible?: boolean;
  warnings?: string[];
  error?: string;
  warning?: string;
}

export interface VoiceModalityResult {
  status?: 'success' | 'unavailable' | 'transcription_error' | 'no_speech';
  available?: boolean;
  evaluated?: boolean;
  transcript: string;
  prediction?: MentalHealthCondition | null;
  confidence?: number;
  probabilities?: ModalityProbabilities;
  error?: string;
  warning?: string;
}

export interface FusionAssessment {
  prediction: MentalHealthCondition | null;
  confidence: number;
  severity: string;
  severity_level: SeverityLevel | 'unknown';
  probabilities: ModalityProbabilities;
  modalities_used: string[];
  fusion_weights: { [modality: string]: number };
  interpretation_notice?: string;
}

export interface HelplineContact {
  name: string;
  phone: string;
  toll_free?: string;
  details: string;
  website: string;
}

export interface CrisisSafetyCheck {
  crisis_triggered: boolean;
  reasons: string[];
  depression_risk_probability: number;
  helplines: HelplineContact[];
  mandatory_disclaimer: string;
}

export interface GuidanceSource {
  id: string;
  source: string;
  title: string;
  section: string;
  url: string | null;
  organization?: string;
  excerpt: string;
}

export interface GuidanceRetrieval {
  mode: 'generated' | 'local' | 'crisis' | 'unavailable';
  retrieval_mode: string;
  generation_reason?: string | null;
  citations_validated: boolean;
  context_matched?: boolean | null;
  sources: GuidanceSource[];
}

export interface MultimodalApiResponse {
  status: string;
  assessment: FusionAssessment;
  modalities: {
    text?: TextModalityResult | null;
    face?: FaceModalityResult | null;
    voice?: VoiceModalityResult | null;
  };
  crisis_safety: CrisisSafetyCheck;
  ai_response: string;
  rag?: GuidanceRetrieval;
}
