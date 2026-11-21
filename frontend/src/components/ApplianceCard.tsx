import React from 'react';
import { ApplianceItem } from '../types';
import {
  Fan,
  Lightbulb,
  Tv,
  Flame,
  Wind,
  Zap,
  Power
} from 'lucide-react';

interface ApplianceCardProps {
  appliance: ApplianceItem;
  isRecentlyTriggered?: boolean;
  onToggle: (id: ApplianceItem['id']) => void;
}

export const ApplianceCard: React.FC<ApplianceCardProps> = ({
  appliance,
  isRecentlyTriggered = false,
  onToggle,
}) => {
  const getIcon = () => {
    const iconClass = `w-5 h-5 transition-transform duration-300 ${
      appliance.state ? 'text-black' : 'text-neutral-400'
    } ${appliance.type === 'fan' && appliance.state ? 'animate-spin' : ''}`;

    switch (appliance.type) {
      case 'fan':
        return <Fan className={iconClass} />;
      case 'light':
      case 'bulb':
        return <Lightbulb className={iconClass} />;
      case 'ac':
        return <Zap className={iconClass} />;
      case 'tv':
        return <Tv className={iconClass} />;
      case 'geyser':
        return <Flame className={iconClass} />;
      case 'cooler':
        return <Wind className={iconClass} />;
      default:
        return <Power className={iconClass} />;
    }
  };

  return (
    <button
      type="button"
      onClick={() => onToggle(appliance.id)}
      className={`group text-left p-3 rounded-xl border transition-all duration-200 select-none flex flex-col justify-between min-h-[92px] ${
        appliance.state
          ? 'bg-cardYellow border-cardYellow text-black shadow-md shadow-cardYellow/10'
          : 'bg-surface border-surfaceBorder text-neutral-300 hover:border-neutral-700'
      } ${isRecentlyTriggered ? 'ring-2 ring-white scale-[1.02]' : ''}`}
    >
      {/* Top Row: Icon + State indicator */}
      <div className="flex items-center justify-between w-full">
        <div
          className={`p-1.5 rounded-lg transition-colors ${
            appliance.state ? 'bg-black/10' : 'bg-neutral-800/80'
          }`}
        >
          {getIcon()}
        </div>
        <div
          className={`text-[10px] font-bold px-1.5 py-0.5 rounded tracking-wider ${
            appliance.state ? 'bg-black text-white' : 'bg-neutral-800 text-neutral-400'
          }`}
        >
          {appliance.state ? 'ON' : 'OFF'}
        </div>
      </div>

      {/* Bottom Row: Appliance Hindi & English labels */}
      <div className="pt-2">
        <div className="text-base font-bold tracking-tight leading-tight">
          {appliance.nameHi}
        </div>
        <div
          className={`text-[11px] font-medium leading-tight ${
            appliance.state ? 'text-black/70' : 'text-neutral-500'
          }`}
        >
          {appliance.nameEn}
        </div>
      </div>
    </button>
  );
};

