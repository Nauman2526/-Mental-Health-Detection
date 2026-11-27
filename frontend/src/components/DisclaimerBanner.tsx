import React from 'react';
import { ShieldCheck } from 'lucide-react';

export const DisclaimerBanner: React.FC = () => {
  return (
    <div className="alert-banner disclaimer-banner">
      <ShieldCheck className="alert-icon" size={20} aria-hidden="true" />
      <div>
        <strong>Before you begin</strong>
        <span>This research prototype supports reflection—it does not diagnose a condition. In an immediate emergency in Pakistan, call Rescue 1122 or your local emergency service.</span>
      </div>
    </div>
  );
};
