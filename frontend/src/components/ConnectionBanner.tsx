import React from 'react';
import { RefreshCw } from 'lucide-react';

interface ConnectionBannerProps {
  isOnline: boolean | null;
  isChecking: boolean;
  onRetry: () => void;
}

export const ConnectionBanner: React.FC<ConnectionBannerProps> = ({
  isOnline,
  isChecking,
  onRetry,
}) => {
  if (isOnline === true) {
    return null;
  }

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-2xl bg-surface border border-cardOrange/30 text-xs text-neutral-300">
      <div className="flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-cardOrange" />
        <span>
          Backend offline. Start with: <code className="font-mono bg-black/40 px-1.5 py-0.5 rounded text-cardYellow">python server.py</code>
        </span>
      </div>
      <button
        type="button"
        onClick={onRetry}
        disabled={isChecking}
        className="flex items-center gap-1.5 font-semibold text-xs px-2.5 py-1 rounded-lg bg-neutral-800 hover:bg-neutral-700 text-white transition-colors"
      >
        <RefreshCw className={`w-3 h-3 ${isChecking ? 'animate-spin' : ''}`} />
        <span>Check Again</span>
      </button>
    </div>
  );
};

