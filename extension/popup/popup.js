const enableToggle = document.getElementById("enableToggle");
const toggleLabel  = document.getElementById("toggleLabel");
const statusDot    = document.getElementById("statusDot");
const statusText   = document.getElementById("statusText");
const modeBtns     = document.querySelectorAll(".mode-btn");

const stats = { total: 0, hate: 0, offensive: 0, clean: 0 };

// ── Load saved settings + stats ───────────────────────────────────────────────
chrome.storage.sync.get(["enabled", "mode", "stats"], (data) => {
  enableToggle.checked = data.enabled !== false;
  toggleLabel.textContent = enableToggle.checked ? "On" : "Off";

  const savedMode = data.mode || "blur";
  modeBtns.forEach(btn => {
    btn.classList.toggle("active", btn.dataset.mode === savedMode);
  });

  if (data.stats) {
    Object.assign(stats, data.stats);
    updateStatDisplay();
  }
});

// ── Toggle on/off ─────────────────────────────────────────────────────────────
enableToggle.addEventListener("change", () => {
  const enabled = enableToggle.checked;
  toggleLabel.textContent = enabled ? "On" : "Off";
  chrome.storage.sync.set({ enabled });
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, { type: "TOGGLE", enabled });
  });
});

// ── Mode buttons ──────────────────────────────────────────────────────────────
modeBtns.forEach(btn => {
  btn.addEventListener("click", () => {
    modeBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    chrome.storage.sync.set({ mode: btn.dataset.mode });
  });
});

// ── Poll storage for stats every second (most reliable method) ────────────────
// Content scripts can't reliably message a popup directly — polling storage is simpler
setInterval(() => {
  chrome.storage.sync.get(["stats"], (data) => {
    if (data.stats) {
      Object.assign(stats, data.stats);
      updateStatDisplay();
    }
  });
}, 1000);

// ── Also listen for direct messages (backup) ──────────────────────────────────
chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "STAT_UPDATE") {
    stats.total++;
    if (msg.label === "hate")           stats.hate++;
    else if (msg.label === "offensive") stats.offensive++;
    else                                stats.clean++;
    chrome.storage.sync.set({ stats });
    updateStatDisplay();
  }
});

function updateStatDisplay() {
  document.getElementById("statTotal").textContent     = stats.total;
  document.getElementById("statHate").textContent      = stats.hate;
  document.getElementById("statOffensive").textContent = stats.offensive;
  document.getElementById("statClean").textContent     = stats.clean;
}

// ── Backend health check ──────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch("http://localhost:8000/health", {
      signal: AbortSignal.timeout(2000)
    });
    if (res.ok) {
      statusDot.className      = "dot ok";
      statusText.textContent   = "Backend connected";
      return;
    }
  } catch {}
  statusDot.className    = "dot";
  statusText.textContent = "Backend offline — start server";
}

checkHealth();