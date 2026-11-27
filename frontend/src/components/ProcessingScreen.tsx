import React, { useEffect, useState } from 'react';
import { PenLine, Camera, Mic, Scale, BookOpen } from 'lucide-react';

export const ProcessingScreen: React.FC = () => {
  const [activeStep, setActiveStep] = useState(0);

  const steps = [
    {
      icon: <PenLine size={20} className="text-teal-600" />,
      title: 'Reading your reflection',
      subtitle: 'RoBERTa is evaluating the language you shared',
    },
    {
      icon: <Camera size={20} className="text-indigo-600" />,
      title: 'Facial Affect Recognition',
      subtitle: 'FERPlus is estimating visible facial-affect probabilities',
    },
    {
      icon: <Mic size={20} className="text-rose-600" />,
      title: 'Speech Transcript Analysis',
      subtitle: 'Groq Whisper Large-v3 transcribing, then RoBERTa classifying transcript semantics',
    },
    {
      icon: <Scale size={20} className="text-amber-600" />,
      title: 'Combining available signals',
      subtitle: 'Only successful inputs are included in the weighted summary',
    },
    {
      icon: <BookOpen size={20} className="text-sky-600" />,
      title: 'Preparing supportive guidance',
      subtitle: 'Retrieving curated resources and preparing a readable response',
    },
  ];

  useEffect(() => {
    const intervals = [
      setTimeout(() => setActiveStep(1), 700),
      setTimeout(() => setActiveStep(2), 1500),
      setTimeout(() => setActiveStep(3), 2300),
      setTimeout(() => setActiveStep(4), 3100),
    ];

    return () => intervals.forEach((id) => clearTimeout(id));
  }, []);

  return (
    <div className="processing-card" aria-live="polite" aria-busy="true">
      <div className="processing-orbit" aria-hidden="true"><span /></div>
      <span className="eyebrow">Your check-in is being prepared</span>
      <h2>Reviewing the signals you shared</h2>
      <p className="processing-subtext">
        This can take a moment when speech transcription or guidance generation is enabled. Please keep this tab open.
      </p>

      <div className="steps-tracker">
        {steps.map((step, idx) => {
          let statusClass = 'pending';
          let statusText = 'Waiting...';

          if (idx < activeStep) {
            statusClass = 'complete';
            statusText = 'Completed ✓';
          } else if (idx === activeStep) {
            statusClass = 'active';
            statusText = 'Processing...';
          }

          return (
            <div key={idx} className={`step-item ${statusClass}`}>
              <div className="step-icon">{step.icon}</div>
              <div className="step-details">
                <strong>{step.title}</strong>
                <span>{step.subtitle}</span>
              </div>
              <span className="step-status">{statusText}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
