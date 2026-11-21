import React from 'react';

export const HandCardIllustration: React.FC = () => (
  <svg
    viewBox="0 0 200 140"
    fill="none"
    stroke="currentColor"
    strokeWidth="2.5"
    strokeLinecap="round"
    strokeLinejoin="round"
    className="w-full h-24 text-black select-none"
  >
    {/* Radiating Spark Loops (from Hand Model.png) */}
    <path d="M40 45 C22 30, 14 44, 35 58" strokeWidth="2.5" />
    <path d="M36 70 C12 62, 12 78, 36 72" strokeWidth="2.5" />
    <path d="M40 95 C22 110, 14 96, 35 82" strokeWidth="2.5" />

    {/* Vintage Switch Plate */}
    <rect x="44" y="30" width="18" height="80" rx="4" strokeWidth="2.5" />
    <circle cx="53" cy="38" r="2" fill="currentColor" />
    <circle cx="53" cy="102" r="2" fill="currentColor" />
    <circle cx="53" cy="70" r="9" strokeWidth="2.5" />

    {/* Switch Toggle Lever */}
    <line x1="53" y1="70" x2="70" y2="64" strokeWidth="4" />
    <circle cx="72" cy="63" r="3.5" fill="currentColor" />

    {/* Hand Flipping Switch */}
    {/* Thumb */}
    <path
      d="M75 58 C80 48, 96 46, 112 52"
      strokeWidth="2.5"
    />
    {/* Index Finger */}
    <path
      d="M74 68 C82 76, 96 74, 106 66"
      strokeWidth="2.5"
    />
    {/* Middle & Ring Finger folds */}
    <path
      d="M102 68 C108 78, 122 79, 130 72"
      strokeWidth="2.5"
    />
    <path
      d="M125 74 C130 84, 144 84, 150 77"
      strokeWidth="2.5"
    />
    {/* Hand Back / Wrist */}
    <path
      d="M112 52 C132 52, 150 60, 172 68"
      strokeWidth="3"
    />
    {/* Palm Base */}
    <path
      d="M142 80 C152 86, 164 88, 180 88"
      strokeWidth="3"
    />
    {/* Sleeve / Cuff */}
    <line x1="172" y1="62" x2="182" y2="94" strokeWidth="4" />
  </svg>
);

export const BalloonIllustration: React.FC = () => (
  <svg
    viewBox="0 0 200 160"
    fill="none"
    stroke="currentColor"
    strokeWidth="2.5"
    strokeLinecap="round"
    strokeLinejoin="round"
    className="w-full h-24 text-black select-none"
  >
    {/* Hot Air Balloon */}
    <ellipse cx="100" cy="55" rx="35" ry="42" strokeWidth="3" />
    <path d="M78 88 L90 105 L110 105 L122 88" strokeWidth="2.5" />
    {/* Basket */}
    <rect x="94" y="112" width="12" height="10" rx="2" strokeWidth="2.5" />
    <line x1="95" y1="105" x2="95" y2="112" strokeWidth="2" />
    <line x1="105" y1="105" x2="105" y2="112" strokeWidth="2" />
    
    {/* Inner curves */}
    <path d="M85 30 C95 45, 95 65, 88 85" strokeWidth="2" />
    <path d="M115 30 C105 45, 105 65, 112 85" strokeWidth="2" />

    {/* Clouds */}
    <path d="M40 95 C40 85, 52 82, 60 88 C68 80, 80 85, 80 95 Z" strokeWidth="2" />
    <path d="M120 100 C120 90, 132 88, 140 93 C148 88, 160 92, 160 100 Z" strokeWidth="2" />
  </svg>
);

export const HandSnapIllustration: React.FC = () => (
  <svg
    viewBox="0 0 200 160"
    fill="none"
    stroke="currentColor"
    strokeWidth="2.5"
    strokeLinecap="round"
    strokeLinejoin="round"
    className="w-full h-24 text-black select-none"
  >
    {/* Hand Snap Gesture */}
    <path
      d="M80 135 L80 95 C80 85, 90 85, 90 95 L90 65 C90 55, 100 55, 100 65 L100 50 C100 40, 112 40, 112 50 L112 95 C115 88, 128 88, 130 98 C130 115, 115 135, 95 135 Z"
      strokeWidth="3"
    />
    
    {/* Dollar signs */}
    <text x="65" y="55" fontSize="20" fontWeight="bold" fill="black" stroke="none">$</text>
    <text x="145" y="45" fontSize="20" fontWeight="bold" fill="black" stroke="none">$</text>
    
    {/* Sparkles */}
    <path d="M130 65 L135 70 L130 75 L125 70 Z" fill="black" stroke="none" />
    <path d="M70 85 L73 88 L70 91 L67 88 Z" fill="black" stroke="none" />
    <path d="M150 78 L154 81 L150 84 L146 81 Z" fill="black" stroke="none" />
  </svg>
);

