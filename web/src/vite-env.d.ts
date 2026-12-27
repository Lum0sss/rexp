/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Optional API origin when the UI is served separately from the backend (e.g. `https://gpu-hub.example.com`). */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
