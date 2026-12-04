import { useState, useEffect, useCallback } from 'react';
import { ModelDefinition, ApplianceItem, ApplianceKey, PredictionResult } from './types';
import { REGISTERED_MODELS, INITIAL_APPLIANCES } from './config/models.config';
import { ModelCardsSection } from './components/ModelCardsSection';
import { AppliancesGrid } from './components/AppliancesGrid';
import { CommandInput } from './components/CommandInput';
import { ConnectionBanner } from './components/ConnectionBanner';
import { checkBackendHealth, requestPrediction } from './services/api';

export default function App() {
  const [activeModel, setActiveModel] = useState<ModelDefinition>(REGISTERED_MODELS[0]);
  const [appliances, setAppliances] = useState<ApplianceItem[]>(INITIAL_APPLIANCES);
  const [recentlyTriggeredId, setRecentlyTriggeredId] = useState<string | null>(null);

  const [isBackendOnline, setIsBackendOnline] = useState<boolean | null>(null);
  const [isCheckingBackend, setIsCheckingBackend] = useState<boolean>(false);

  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [lastResult, setLastResult] = useState<PredictionResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const verifyBackend = useCallback(async () => {
    setIsCheckingBackend(true);
    const online = await checkBackendHealth();
    setIsBackendOnline(online);
    setIsCheckingBackend(false);
  }, []);

  useEffect(() => {
    verifyBackend();
  }, [verifyBackend]);

  const handleToggleAppliance = (id: ApplianceKey) => {
    setAppliances((prev) =>
      prev.map((item) => (item.id === id ? { ...item, state: !item.state } : item))
    );
  };

  const handleResetAllAppliances = () => {
    setAppliances((prev) => prev.map((item) => ({ ...item, state: false })));
  };

  const handleRunPrediction = async (prompt: string) => {
    setIsLoading(true);
    setErrorMessage(null);

    try {
      const result = await requestPrediction(activeModel.endpoint, activeModel.id, prompt);
      setLastResult(result);
      setIsBackendOnline(true);

      // If Home Automation returned an action, update appliances state
      if (result.action === 'ON' || result.action === 'OFF') {
        const targetState = result.action === 'ON';
        const targetKey = result.appliance as ApplianceKey;

        setAppliances((prev) =>
          prev.map((app) => (app.id === targetKey ? { ...app, state: targetState } : app))
        );

        setRecentlyTriggeredId(targetKey);
        setTimeout(() => {
          setRecentlyTriggeredId(null);
        }, 2200);
      }
    } catch (err: any) {
      setIsBackendOnline(false);
      setErrorMessage(
        err.message || 'Cannot reach backend server. Please verify python server.py is running on localhost:8000.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-canvas text-neutral-100 flex flex-col justify-start">
      {/* Top Bar */}
      <header className="border-b border-surfaceBorder px-6 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div
            className={`w-3.5 h-3.5 rounded-sm transition-all duration-300 ${
              activeModel.color === 'orange'
                ? 'bg-cardOrange shadow-[0_0_12px_rgba(250,77,40,0.5)]'
                : activeModel.color === 'pink'
                ? 'bg-cardPink shadow-[0_0_12px_rgba(244,164,200,0.5)]'
                : 'bg-cardYellow shadow-[0_0_12px_rgba(245,199,56,0.5)]'
            }`}
          />
          <h1 className="text-base font-bold tracking-tight text-white uppercase">
            Model Deck
          </h1>
        </div>
        <ConnectionBanner
          isOnline={isBackendOnline}
          isChecking={isCheckingBackend}
          onRetry={verifyBackend}
        />
      </header>

      {/* Main Two-Column Workspace */}
      <main className="flex-1 p-4 max-w-7xl w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left Column: Bold Model Cards Carousel */}
        <div className="lg:col-span-4 xl:col-span-4">
          <ModelCardsSection
            models={REGISTERED_MODELS}
            activeModelId={activeModel.id}
            onSelectModel={setActiveModel}
          />
        </div>

        {/* Right Column: Visualizer Deck + Testing Console */}
        {!activeModel.downloadUrl && (
          <div className="lg:col-span-8 xl:col-span-8 space-y-3">
            {/* Active Model Visualizer */}
            {activeModel.visualizer === 'appliances' ? (
              <div className="p-4 rounded-2xl bg-surface border border-surfaceBorder">
                <AppliancesGrid
                  appliances={appliances}
                  recentlyTriggeredId={recentlyTriggeredId}
                  onToggle={handleToggleAppliance}
                  onResetAll={handleResetAllAppliances}
                />
              </div>
            ) : (
              <div className="p-6 rounded-2xl bg-surface border border-surfaceBorder space-y-2">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-cardOrange" />
                  <h2 className="text-xs font-bold uppercase tracking-wider text-neutral-400">
                    {activeModel.title} Visualizer
                  </h2>
                </div>
                <p className="text-xs text-neutral-400 leading-relaxed">
                  Active visualizer slot for <strong>{activeModel.title}</strong>. This model will display sensor/telemetry streams once configured.
                </p>
              </div>
            )}

            {/* Text + Speech Inference Console */}
            <div className="p-4 rounded-2xl bg-surface border border-surfaceBorder">
              <CommandInput
                model={activeModel}
                activeColor={activeModel.color}
                isLoading={isLoading}
                lastResult={lastResult}
                errorMessage={errorMessage}
                onSubmit={handleRunPrediction}
              />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

