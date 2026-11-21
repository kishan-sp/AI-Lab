/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        canvas: '#0A0A0A',
        surface: '#141414',
        surfaceBorder: '#262626',
        cardYellow: '#F5C738',
        cardOrange: '#FA4D28',
        cardPink: '#F4A4C8',
      },
      fontFamily: {
        sans: ['Space Grotesk', 'Inter', 'system-ui', 'sans-serif'],
        display: ['Anton', 'Impact', 'sans-serif'],
      }
    },
  },
  plugins: [],
}

