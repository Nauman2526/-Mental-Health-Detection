import React from 'react';
import { RotateCcw, CheckCircle2 } from 'lucide-react';
import { MultimodalApiResponse } from '../types';
import { ModalityCards } from './ModalityCards';
import { UnifiedAssessment } from './UnifiedAssessment';
import { AIAdvicePanel } from './AIAdvicePanel';
import { ResourcesPanel } from './ResourcesPanel';
import { CrisisModal } from './CrisisModal';

interface ResultsScreenProps {
  data: MultimodalApiResponse;
  onReset: () => void;
}

export const ResultsScreen: React.FC<ResultsScreenProps> = ({ data, onReset }) => {
  return (
    <div className="space-y-6">
      <div className="results-header">
        <div>
          <span className="eyebrow"><CheckCircle2 size={15} /> Check-in complete</span>
          <h2>Your screening summary</h2>
          <p>A transparent view of each available signal and the combined experimental result.</p>
        </div>
        <button type="button" onClick={onReset} className="btn btn-outline flex items-center gap-1.5">
          <RotateCcw size={16} /> Start New Check-In
        </button>
      </div>

      <CrisisModal crisis={data.crisis_safety} />

      <div className="panels-grid">
        <ModalityCards modalities={data.modalities} />
        <UnifiedAssessment assessment={data.assessment} />
        <AIAdvicePanel advice={data.ai_response} rag={data.rag} />
        <ResourcesPanel />
      </div>
    </div>
  );
};
