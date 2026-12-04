// Entry point: mount the pages, then connect to the service.

import { displaysPage } from "./pages/displays.js";
import { effectsPage } from "./pages/effects.js";
import { maskPage } from "./pages/mask.js";
import { placementPage } from "./pages/placement.js";
import { presetsPage } from "./pages/presets.js";
import { statusPage } from "./pages/status.js";
import { syncPage } from "./pages/sync.js";
import { initShell } from "./shell.js";
import { start } from "./store.js";

initShell({
  status: statusPage,
  displays: displaysPage,
  placement: placementPage,
  mask: maskPage,
  effects: effectsPage,
  sync: syncPage,
  presets: presetsPage,
});
start();
