import React from 'react';
import { ModelDefinition } from '../types';
import { HandCardIllustration, BalloonIllustration, HandSnapIllustration } from './CardIllustrations';
import { Download } from 'lucide-react';

interface ModelCardProps {
  model: ModelDefinition;
  isActive: boolean;
  onSelect: (model: ModelDefinition) => void;
}

const colorClasses = {
  yellow: 'bg-cardYellow text-black',
  orange: 'bg-cardOrange text-black',
  pink: 'bg-cardPink text-black'
};

export const ModelCard: React.FC<ModelCardProps> = ({ model, onSelect }) => {
  const renderIllustration = () => {
    if (model.imageUrl) {
      return (
        <img
          src={model.imageUrl}
          alt={model.headline}
          className="w-full h-28 object-contain select-none mix-blend-multiply"
        />
      );
    }

    switch (model.illustrationType) {
      case 'hand-card':
        return <HandCardIllustration />;
      case 'balloon':
        return <BalloonIllustration />;
      case 'hand-snap':
        return <HandSnapIllustration />;
      default:
        return null;
    }
  };

  return (
    <div
      onClick={() => onSelect(model)}
      className={`relative rounded-3xl p-5 cursor-pointer transition-all duration-200 select-none flex flex-col justify-between h-[390px] w-full ${colorClasses[model.color]}`}
    >
      {/* Top Header: Just the bold number (Jay Yang style) */}
      <div className="flex items-center justify-between">
        <span className="font-display text-4xl tracking-tight text-black leading-none select-none">
          {model.tag}
        </span>
      </div>

      {/* Hero Illustration */}
      <div className="my-1 py-1 flex items-center justify-center">
        {renderIllustration()}
      </div>

      {/* Content Section */}
      <div className="space-y-2">
        <h3 className="text-2xl font-bold tracking-tight leading-tight text-black">
          {model.headline}
        </h3>

        <div className="border-t border-black/30 pt-2">
          <p className="text-xs font-medium text-black/85 leading-snug line-clamp-2">
            {model.description}
          </p>
        </div>

        {/* Bottom Metadata */}
        <div className="pt-1 flex items-end justify-between">
          <div>
            <div className="text-xl font-bold tracking-tight text-black">
              {model.stat.value}
            </div>
            <div className="text-[10px] font-semibold text-black/70">
              {model.stat.label}
            </div>
          </div>
          {model.downloadUrl ? (
            <a
              href={model.downloadUrl}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) => e.stopPropagation()}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-2xl bg-black text-white text-xs font-bold tracking-wide hover:bg-neutral-800 transition-colors shadow-sm"
            >
              <Download className="w-3.5 h-3.5" />
              Download
            </a>
          ) : (
            /* Punched hole matching card's rounded-3xl radius */
            <div className="w-11 h-11 rounded-3xl bg-canvas border border-black/40 shadow-[inset_0_2px_5px_rgba(0,0,0,0.75)]" />
          )}
        </div>
      </div>
    </div>
  );
};
