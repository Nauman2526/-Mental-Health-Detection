import React from 'react';
import { Phone, HeartHandshake, ShieldAlert, Siren, LifeBuoy } from 'lucide-react';

export const ResourcesPanel: React.FC = () => {
  return (
    <div className="panel-card panel-resources">
      <div className="panel-header">
        <h4><LifeBuoy size={18} /> Support in Pakistan</h4>
        <span className="panel-badge">Call when needed</span>
      </div>

      <div className="resources-list">
        <div className="resource-item emergency-resource">
          <div className="resource-icon"><Siren size={22} /></div>
          <div>
            <strong>Immediate emergency — Rescue 1122</strong>
            <p>For immediate danger or a life-threatening emergency</p>
            <a href="tel:1122" className="phone-link">Call 1122</a>
          </div>
        </div>

        <div className="resource-item">
          <div className="resource-icon resource-teal"><Phone size={22} /></div>
          <div>
            <strong>Umang Pakistan</strong>
            <p>Mental-health counseling and suicide-prevention support</p>
            <a href="tel:03117786264" className="phone-link">0311-7786264</a>
          </div>
        </div>

        <div className="resource-item">
          <div className="resource-icon resource-indigo"><HeartHandshake size={22} /></div>
          <div>
            <strong>Rozan Counseling Helpline</strong>
            <p>Mon–Fri, 9:30 AM–5:00 PM; Ramadan hours may differ</p>
            <a href="tel:03041111741" className="phone-link">0304-111-1741 / 0800-22-444</a>
          </div>
        </div>

        <div className="resource-item">
          <div className="resource-icon resource-emerald"><HeartHandshake size={22} /></div>
          <div>
            <strong>Taskeen Health Initiative</strong>
            <p>Free telephone support, Mon–Sat, 11:00 AM–11:00 PM</p>
            <a href="tel:03168275336" className="phone-link">0316-8275336</a>
          </div>
        </div>
      </div>

      <div className="mandatory-disclaimer-card">
        <h5><ShieldAlert size={16} /> Important limitation</h5>
        <p>
          This university research prototype supports initial self-reflection. Its AI labels and scores are not a clinical diagnosis and must not replace evaluation by a licensed healthcare professional.
        </p>
      </div>
    </div>
  );
};
