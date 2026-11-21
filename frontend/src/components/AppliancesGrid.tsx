import React from 'react';
import { ApplianceItem } from '../types';
import { ApplianceCard } from './ApplianceCard';
import { RotateCcw } from 'lucide-react';

interface AppliancesGridProps {
  appliances: ApplianceItem[];
  recentlyTriggeredId?: string | null;
  onToggle: (id: ApplianceItem['id']) => void;
  onResetAll: () => void;
}

export const AppliancesGrid: React.FC<AppliancesGridProps> = ({
  appliances,
  recentlyTriggeredId,
  onToggle,
  onResetAll,
}) => {
  const activeCount = appliances.filter((a) => a.state).length;

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between pb-1.5 border-b border-surfaceBorder">
        <div className="flex items-center gap-2">
          <h2 className="text-xs font-bold uppercase tracking-wider text-neutral-400">
            Electrical Appliances
          </h2>
        </div>
        {activeCount > 0 && (
          <button
            type="button"
            onClick={onResetAll}
            className="flex items-center gap-1 text-xs font-semibold text-neutral-400 hover:text-white transition-colors"
          >
            <RotateCcw className="w-3 h-3" />
            Turn All Off
          </button>
        )}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {appliances.map((appliance) => (
          <ApplianceCard
            key={appliance.id}
            appliance={appliance}
            isRecentlyTriggered={appliance.id === recentlyTriggeredId}
            onToggle={onToggle}
          />
        ))}
      </div>
    </div>
  );
};

