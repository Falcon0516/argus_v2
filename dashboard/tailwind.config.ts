import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      keyframes: {
        critFlash: {
          "0%, 100%": {
            boxShadow: "0 0 0 2px rgba(239, 68, 68, 0.95), 0 0 24px rgba(239, 68, 68, 0.55)",
          },
          "50%": {
            boxShadow: "0 0 0 1px rgba(239, 68, 68, 0.25), 0 0 6px rgba(239, 68, 68, 0.15)",
          },
        },
      },
      animation: {
        "crit-flash": "critFlash 1.1s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
