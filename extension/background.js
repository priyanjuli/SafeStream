/**
 * HinglishGuard - Background Service Worker
 * Resets stats when a YouTube tab is closed or navigated away.
 */

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.sync.set({
    enabled: true,
    mode: "blur",
    stats: { total: 0, hate: 0, offensive: 0, clean: 0 }
  });
  chrome.action.setBadgeBackgroundColor({ color: "#E24B4A" });
});

// Reset stats when a tab with YouTube live is closed
chrome.tabs.onRemoved.addListener((tabId) => {
  resetStats();
});

// Reset stats when user navigates away from YouTube
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.url && !changeInfo.url.includes("youtube.com")) {
    resetStats();
  }
});

function resetStats() {
  chrome.storage.sync.set({
    stats: { total: 0, hate: 0, offensive: 0, clean: 0 }
  });
  // Clear badge on all tabs
  chrome.tabs.query({}, (tabs) => {
    tabs.forEach(t => chrome.action.setBadgeText({ text: "", tabId: t.id }));
  });
}

chrome.runtime.onMessage.addListener((msg, sender) => {
  if (msg.type === "COUNT_UPDATE") {
    const label = msg.count > 0 ? String(msg.count) : "";
    chrome.action.setBadgeText({ text: label, tabId: sender.tab?.id });
  }
});