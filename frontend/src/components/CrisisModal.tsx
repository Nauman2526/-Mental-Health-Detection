import React from 'react';
import { AlertTriangle, PhoneCall } from 'lucide-react';
import { CrisisSafetyCheck } from '../types';

interface CrisisModalProps {
  crisis: CrisisSafetyCheck;
}

export const CrisisModal: React.FC<CrisisModalProps> = ({ crisis }) => {
  if (!crisis.crisis_triggered) return null;

  return (
    <div className="crisis-card">
      <div className="crisis-header">
        <div className="crisis-icon text-red-600">
          <AlertTriangle size={36} />
        </div>
        <div>
          <h3>Emergency Crisis Support Protocol Activated</h3>
          <p>
            {crisis.reasons.length > 0
              ? crisis.reasons.join(' • ')
              : 'Our system detected severe emotional distress patterns.'}
          </p>
        </div>
      </div>

      <p className="text-sm text-red-800 mb-4 font-medium">
        Standard AI-generated advice has been automatically paused. Please contact one of the verified crisis helplines below or reach out to someone you trust immediately:
      </p>

      <div className="helpline-list">
        {crisis.helplines.map((item, idx) => (
          <div key={idx} className="helpline-item">
            <strong>{item.name}</strong>
            <p className="text-xs text-slate-600 mb-2">{item.details}</p>
            <a
              href={`tel:${item.phone.replace(/[^0-9]/g, '')}`}
              className="flex items-center gap-1.5 text-red-700 font-bold hover:underline"
            >
              <PhoneCall size={16} /> {item.phone}
            </a>
            {item.toll_free && <p className="text-xs text-red-700">Toll-free: {item.toll_free}</p>}
          </div>
        ))}
      </div>
    </div>
  );
};
