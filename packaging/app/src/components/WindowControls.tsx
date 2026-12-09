import { useEffect, useState, type ReactNode } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";

const button =
  "flex h-full w-[46px] items-center justify-center text-ink transition-colors hover:bg-fog-line";

// Drawn, not set in an icon font, so they look the same on every Windows
// version and need no font to be installed. 10px at a 1px stroke matches the
// native caption buttons.
function Icon({ children }: { children: ReactNode }) {
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1" aria-hidden="true">
      {children}
    </svg>
  );
}
const Minimize = () => (
  <Icon>
    <line x1="0" y1="5.5" x2="10" y2="5.5" />
  </Icon>
);
const Maximize = () => (
  <Icon>
    <rect x="0.5" y="0.5" width="9" height="9" />
  </Icon>
);
const Restore = () => (
  <Icon>
    <rect x="0.5" y="2.5" width="7" height="7" />
    <path d="M2.5 2.5V0.5H9.5V7.5H7.5" />
  </Icon>
);
const Close = () => (
  <Icon>
    <path d="M0 0L10 10M10 0L0 10" />
  </Icon>
);

// Outside Tauri (plain `pnpm dev` in a browser) there is no window to drive.
function act(run: (w: ReturnType<typeof getCurrentWindow>) => Promise<unknown>) {
  try {
    void run(getCurrentWindow()).catch(() => {});
  } catch {
    // Not running inside Tauri.
  }
}

/** Minimize, maximize and close, for platforms where the app draws its own frame. */
export function WindowControls() {
  const [maximized, setMaximized] = useState(false);

  useEffect(() => {
    try {
      const w = getCurrentWindow();
      const sync = () => w.isMaximized().then(setMaximized).catch(() => {});
      sync();
      const unlisten = w.onResized(sync);
      return () => {
        unlisten.then((fn) => fn());
      };
    } catch {
      // Not running inside Tauri.
    }
  }, []);

  return (
    <div className="flex h-full shrink-0 items-stretch">
      <button type="button" className={button} aria-label="Minimize" title="Minimize" onClick={() => act((w) => w.minimize())}>
        <Minimize />
      </button>
      <button
        type="button"
        className={button}
        aria-label={maximized ? "Restore" : "Maximize"}
        title={maximized ? "Restore" : "Maximize"}
        onClick={() => act((w) => w.toggleMaximize())}
      >
        {maximized ? <Restore /> : <Maximize />}
      </button>
      <button
        type="button"
        className={`${button} hover:!bg-[#c42b1c] hover:text-white`}
        aria-label="Close"
        title="Close"
        onClick={() => act((w) => w.close())}
      >
        <Close />
      </button>
    </div>
  );
}
