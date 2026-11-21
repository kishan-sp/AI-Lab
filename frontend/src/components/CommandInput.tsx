import React, { useState, useEffect } from 'react';
import { ModelDefinition, PredictionResult } from '../types';
import { useSpeechRecognition } from '../hooks/useSpeechRecognition';
import { Mic, MicOff, Send, Globe, Loader2 } from 'lucide-react';

interface CommandInputProps {
  model: ModelDefinition;
  isLoading: boolean;
  lastResult: PredictionResult | null;
  errorMessage: string | null;
  onSubmit: (prompt: string) => void;
}

export const CommandInput: React.FC<CommandInputProps> = ({
  model,
  isLoading,
  lastResult,
  errorMessage,
  onSubmit,
}) => {
  const [locale, setLocale] = useState<'hi-IN' | 'en-US'>(model.defaultLocale);
  const [inputPrompt, setInputPrompt] = useState('');

  const {
    isListening,
    transcript,
    error: speechError,
    isSupported,
    startListening,
    stopListening,
    resetTranscript,
  } = useSpeechRecognition(locale);

  // Sync locale when active model changes
  useEffect(() => {
    setLocale(model.defaultLocale);
  }, [model.defaultLocale]);

  // When speech transcript updates, update input field
  useEffect(() => {
    if (transcript) {
      setInputPrompt(transcript);
    }
  }, [transcript]);

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!inputPrompt.trim() || isLoading) return;
    onSubmit(inputPrompt);
    resetTranscript();
  };

  const toggleMic = () => {
    if (isListening) {
      stopListening();
    } else {
      startListening();
    }
  };

  const toggleLocale = () => {
    setLocale((prev) => (prev === 'hi-IN' ? 'en-US' : 'hi-IN'));
  };

  const formatCommandOnly = (result: PredictionResult): string => {
    if (result.action === 'ON' || result.action === 'OFF') {
      const dev =
        result.appliance && result.appliance !== 'UNKNOWN'
          ? result.appliance.charAt(0).toUpperCase() + result.appliance.slice(1).toLowerCase()
          : '';
      return dev ? `Turn ${result.action} ${dev}` : `Turn ${result.action}`;
    }
    if (result.raw_prediction && result.raw_prediction !== 'NO_ACTION') {
      return result.raw_prediction.replace(/_/g, ' ');
    }
    return 'No Action';
  };

  return (
    <div className="space-y-3 pt-1">
      <div className="flex items-center justify-between pb-1.5 border-b border-surfaceBorder">
        <h2 className="text-xs font-bold uppercase tracking-wider text-neutral-400">
          Chat Here
        </h2>
        <div className="flex items-center gap-2">
          {/* Locale switcher */}
          <button
            type="button"
            onClick={toggleLocale}
            className="flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-surface border border-surfaceBorder hover:border-neutral-600 text-neutral-300 transition-colors"
            title="Toggle speech recognition language"
          >
            <Globe className="w-3 h-3" />
            {locale}
          </button>
        </div>
      </div>

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="flex gap-2">
        <div className="relative flex-1">
          <input
            type="text"
            value={inputPrompt}
            onChange={(e) => setInputPrompt(e.target.value)}
            disabled={isLoading}
            placeholder={
              locale === 'hi-IN'
                ? 'बोलो या लिखो (उदा: पंखा चालू करो)...'
                : 'Type or speak a test prompt...'
            }
            className="w-full bg-surface border border-surfaceBorder focus:border-cardYellow rounded-xl px-4 py-2.5 text-sm text-white placeholder-neutral-500 outline-none transition-colors"
          />
        </div>

        {/* Mic Toggle Button */}
        {isSupported && (
          <button
            type="button"
            onClick={toggleMic}
            className={`p-2.5 rounded-xl border transition-all flex items-center justify-center ${
              isListening
                ? 'bg-cardOrange border-cardOrange text-black animate-pulse'
                : 'bg-surface border-surfaceBorder text-neutral-300 hover:border-neutral-600'
            }`}
            title={isListening ? 'Stop listening' : 'Start voice input'}
          >
            {isListening ? (
              <MicOff className="w-4 h-4 text-black" />
            ) : (
              <Mic className="w-4 h-4" />
            )}
          </button>
        )}

        {/* Submit Button */}
        <button
          type="submit"
          disabled={!inputPrompt.trim() || isLoading}
          className="px-5 py-2.5 rounded-xl bg-white hover:bg-neutral-200 disabled:opacity-40 disabled:cursor-not-allowed text-black font-bold text-sm transition-all flex items-center justify-center gap-1.5"
        >
          {isLoading ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <>
              <span>Run</span>
              <Send className="w-3.5 h-3.5" />
            </>
          )}
        </button>
      </form>

      {/* Speech error notification if microphone is blocked */}
      {speechError && (
        <div className="text-xs text-cardOrange font-medium">
          Microphone note: {speechError}
        </div>
      )}

      {/* Sample Quick Prompts */}
      {model.samplePrompts.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          <span className="text-[11px] font-bold uppercase tracking-wider text-neutral-500 mr-1">
            Prompts:
          </span>
          {model.samplePrompts.map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => {
                setInputPrompt(prompt);
                onSubmit(prompt);
              }}
              className="text-[11px] px-2.5 py-1 rounded-lg bg-surface border border-surfaceBorder hover:border-neutral-600 text-neutral-300 transition-colors"
            >
              {prompt}
            </button>
          ))}
        </div>
      )}

      {/* Result Display / Error Box */}
      {errorMessage && (
        <div className="p-3 rounded-xl bg-cardOrange/10 border border-cardOrange/40 text-neutral-200 text-xs">
          <div className="font-bold text-cardOrange mb-0.5">Inference Offline</div>
          <p className="text-neutral-300">{errorMessage}</p>
        </div>
      )}

      {lastResult && !errorMessage && (
        <div className="p-3 rounded-xl bg-surface border border-surfaceBorder flex items-center gap-3">
          <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-400">
            Output:
          </span>
          <span className="text-base font-bold text-cardYellow tracking-tight">
            {formatCommandOnly(lastResult)}
          </span>
        </div>
      )}
    </div>
  );
};

