/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        display: ["Outfit", "sans-serif"],
        body: ["Inter", "sans-serif"]
      },
      colors: {
        ink: "#0f172a",
        mist: "#e2e8f0",
        slate: "#1f2937",
        night: "#0b0f1a",
        ocean: "#0f2a44",
        glow: "#7dd3fc"
      }
    }
  },
  plugins: []
};
