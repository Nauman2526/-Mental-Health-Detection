import React from 'react';
import { FusionAssessment } from '../types';
import { Scale, Info } from 'lucide-react';

interface UnifiedAssessmentProps {
  assessment: FusionAssessment;
}

export const UnifiedAssessment: React.FC<UnifiedAssessmentProps> = ({ assessment }) => {
  const confPct = Math.round(assessment.confidence * 100);
  const modalitiesStr = assessment.modalities_used
    .map((m) => m.charAt(0).toUpperCase() + m.slice(1))
    .join(', ');

  return (
    <div className="panel-card panel-assessment">
      <div className="panel-header">
        <h4><Scale size={18} /> Combined screening signal</h4>
        <span className="panel-badge">Experimental fusion</span>
      </div>

      <div className="overall-badge-box">
        <div className={`confidence-ring ${assessment.severity_level}`}>
          <strong>{confPct}%</strong><span>score</span>
        </div>
        <div>
          <div className="fused-condition">{assessment.prediction || 'No conclusion generated'}</div>
          <div className="fused-severity">{assessment.severity}</div>
        </div>
      </div>

      {assessment.interpretation_notice && (
        <p className="interpretation-notice"><Info size={15} /> {assessment.interpretation_notice}</p>
      )}

      <div className="fused-metrics">
        <div className="metric-item">
          <span className="metric-label">Highest fused score</span>
          <span className="metric-val">{confPct}%</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">Signals included</span>
          <span className="metric-val">{modalitiesStr || 'None'}</span>
        </div>
      </div>

      <div className="distribution-breakdown">
        <h5>Model-label distribution</h5>
        <div>
          {Object.entries(assessment.probabilities || {}).map(([condition, prob]) => {
            const pct = Math.round(prob * 100);
            return (
              <div key={condition} className="dist-bar-row">
                <span className="dist-label">{condition}</span>
                <div className="dist-fill-box">
                  <div
                    className="dist-fill"
                    style={{
                      width: `${pct}%`,
                      backgroundColor:
                        condition === assessment.prediction ? 'var(--primary)' : '#6366f1'
                    }}
                  />
                </div>
                <span className="dist-pct">{pct}%</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
