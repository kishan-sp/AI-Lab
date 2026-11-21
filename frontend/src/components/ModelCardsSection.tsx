import React, { useState, useEffect } from 'react';
import { ModelDefinition } from '../types';
import { ModelCard } from './ModelCard';
import { ChevronLeft, ChevronRight } from 'lucide-react';

interface ModelCardsSectionProps {
  models: ModelDefinition[];
  activeModelId: string;
  onSelectModel: (model: ModelDefinition) => void;
}

export const ModelCardsSection: React.FC<ModelCardsSectionProps> = ({
  models,
  activeModelId,
  onSelectModel,
}) => {
  const activeIndex = models.findIndex((m) => m.id === activeModelId);
  const [currentIndex, setCurrentIndex] = useState(activeIndex >= 0 ? activeIndex : 0);

  useEffect(() => {
    const idx = models.findIndex((m) => m.id === activeModelId);
    if (idx >= 0 && idx !== currentIndex) {
      setCurrentIndex(idx);
    }
  }, [activeModelId, models, currentIndex]);

  const handlePrev = () => {
    const nextIdx = (currentIndex - 1 + models.length) % models.length;
    setCurrentIndex(nextIdx);
    onSelectModel(models[nextIdx]);
  };

  const handleNext = () => {
    const nextIdx = (currentIndex + 1) % models.length;
    setCurrentIndex(nextIdx);
    onSelectModel(models[nextIdx]);
  };

  const handleSelectIndex = (idx: number) => {
    setCurrentIndex(idx);
    onSelectModel(models[idx]);
  };

  const currentModel = models[currentIndex] || models[0];

  return (
    <section className="space-y-3">
      {/* Carousel Header & Controls */}
      <div className="flex items-center justify-between pb-1.5 border-b border-surfaceBorder">
        <div className="flex items-center gap-2">
          <h2 className="text-xs font-bold uppercase tracking-wider text-neutral-400">
            Models
          </h2>
          <span className="text-[11px] font-mono text-neutral-500">
            {currentIndex + 1} / {models.length}
          </span>
        </div>

        {/* Carousel Arrow Controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handlePrev}
            className="p-1.5 rounded-lg bg-surface border border-surfaceBorder hover:border-neutral-500 text-neutral-300 hover:text-white transition-colors"
            title="Previous Model"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={handleNext}
            className="p-1.5 rounded-lg bg-surface border border-surfaceBorder hover:border-neutral-500 text-neutral-300 hover:text-white transition-colors"
            title="Next Model"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Active Carousel Card */}
      <div className="relative w-full">
        <ModelCard
          model={currentModel}
          isActive={currentModel.id === activeModelId}
          onSelect={onSelectModel}
        />
      </div>

      {/* Pagination Indicator Dots */}
      <div className="flex items-center justify-center gap-2 pt-1">
        {models.map((m, idx) => (
          <button
            key={m.id}
            type="button"
            onClick={() => handleSelectIndex(idx)}
            className={`transition-all duration-200 rounded-full ${
              idx === currentIndex
                ? m.color === 'orange'
                  ? 'w-6 h-1.5 bg-cardOrange'
                  : m.color === 'pink'
                  ? 'w-6 h-1.5 bg-cardPink'
                  : 'w-6 h-1.5 bg-cardYellow'
                : 'w-1.5 h-1.5 bg-neutral-700 hover:bg-neutral-500'
            }`}
            title={`Slide to ${m.title}`}
          />
        ))}
      </div>
    </section>
  );
};
