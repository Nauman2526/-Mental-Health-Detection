import React from 'react';
import { ShieldCheck, GraduationCap, Activity } from 'lucide-react';

interface NavbarProps {
  backendOnline: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({ backendOnline }) => {
  return (
    <header className="navbar">
      <div className="nav-container">
        <div className="brand">
          <div className="brand-logo">
            <Activity className="brand-icon text-teal-600" size={28} />
          </div>
          <div className="brand-info">
            <h1>MindPulse AI</h1>
            <p className="subtitle">A calmer space for a private check-in</p>
          </div>
        </div>

        <div className="nav-badges">
          <span className={`badge ${backendOnline ? 'online-badge' : 'offline-badge'}`}>
            <span className="status-dot"></span>
            {backendOnline ? 'System ready' : 'Backend unavailable'}
          </span>
          <span className="badge privacy-badge">
            <ShieldCheck size={14} /> Privacy-aware
          </span>
          <span className="badge fyp-badge">
            <GraduationCap size={14} /> Research prototype
          </span>
        </div>
      </div>
    </header>
  );
};
