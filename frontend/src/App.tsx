import React, { useState, useEffect } from 'react';
import { Navbar } from './components/Navbar';
import { DisclaimerBanner } from './components/DisclaimerBanner';
import { InputScreen } from './components/InputScreen';
import { ProcessingScreen } from './components/ProcessingScreen';
import { ResultsScreen } from './components/ResultsScreen';
import { checkBackendHealth, submitMultimodalAssessment, AssessmentSubmission } from './services/api';
import { MultimodalApiResponse } from './types';
import { AlertCircle, BrainCircuit, ShieldCheck } from 'lucide-react';

export const App: React.FC = () => {
  const [currentScreen, setCurrentScreen] = useState<'input' | 'processing' | 'results'>('input');
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [resultsData, setResultsData] = useState<MultimodalApiResponse | null>(null);
  const [requestError, setRequestError] = useState<string | null>(null);

  useEffect(() => {
    checkBackendHealth().then((health) => {
      setBackendOnline(health.status === 'healthy' || health.status === 'degraded');
    });

    const timer = setInterval(() => {
      checkBackendHealth().then((health) => {
        setBackendOnline(health.status === 'healthy' || health.status === 'degraded');
      });
    }, 10000);

    return () => clearInterval(timer);
  }, []);

  const handleAssessmentSubmit = async (payload: AssessmentSubmission) => {
    setRequestError(null);
    setCurrentScreen('processing');
    window.scrollTo({ top: 0, behavior: 'smooth' });

    try {
      const data = await submitMultimodalAssessment(payload);
      setResultsData(data);
      setCurrentScreen('results');
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'The server could not complete this request.';
      setRequestError(`${message} Check that the FastAPI backend is available, then try again.`);
      setCurrentScreen('input');
    }
  };

  const handleReset = () => {
    setResultsData(null);
    setRequestError(null);
    setCurrentScreen('input');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="app-shell">
      <Navbar backendOnline={backendOnline} />

      <main className="main-container flex-grow">
        <DisclaimerBanner />

        {requestError && (
          <div className="request-error" role="alert">
            <AlertCircle size={20} aria-hidden="true" />
            <div>
              <strong>We could not finish the check-in.</strong>
              <p>{requestError}</p>
            </div>
          </div>
        )}

        {currentScreen === 'input' && (
          <InputScreen onSubmit={handleAssessmentSubmit} />
        )}

        {currentScreen === 'processing' && (
          <ProcessingScreen />
        )}

        {currentScreen === 'results' && resultsData && (
          <ResultsScreen data={resultsData} onReset={handleReset} />
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <div className="footer-brand"><BrainCircuit size={18} /> MindPulse AI</div>
          <p>Research prototype for supportive self-reflection. Not a medical device or emergency service.</p>
          <span><ShieldCheck size={15} /> Consent-led inputs</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
