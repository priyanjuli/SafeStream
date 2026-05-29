/**
 * HinglishGuard - Content Script FINAL
 * Fixes:
 *   1. Keyword pre-filter for common Hinglish offensive words (instant, no API needed)
 *   2. Faster batching for high-speed chats
 *   3. More robust YouTube iframe detection
 */

const API_URL     = "http://localhost:8000/predict";
const BATCH_SIZE  = 30;    // increased from 20
const DEBOUNCE_MS = 500;   // reduced from 1000 — catches fast chats
const MAX_QUEUE   = 100;   // drop oldest if queue gets too long

let pendingQueue     = [];
let debounceTimer    = null;
let extensionEnabled = true;
let chatObserver     = null;
let flaggedCount     = 0;
let isAttached       = false;

// ── Hinglish keyword pre-filter ───────────────────────────────────────────────
// These common words are instantly flagged WITHOUT waiting for the API.
// Saves latency and catches words the model may have missed due to training data gaps.
const OFFENSIVE_KEYWORDS = new Set([
  // Common Hinglish offensive
  "pagal","paagal","bakwaas","bakwas","bewakoof","bewakuf","bekar","chutiya",
  "madarchod","bhenchod","bsdk","mc","bc","lodu","gadha","gadhe","ullu",
  "kamina","harami","saala","sala","kutte","kutta","suar","hijra","randi",
  "haramkhor","nalayak","nikamma","gandu","gaandu","jhatu","fattu",
  // Hate-coded
  "katua","miyaan","bhakt","libtard","sanghi","anti-national","antinational",
  // English slurs that appear in Indian chats
  "nigger","nigga","faggot","retard","idiot","stupid","loser","moron",
  "bastard","bitch","asshole","fuck","shit","crap","damn","hell",
]);

const HATE_KEYWORDS = new Set([
  "desh nikalo","desh se bhago","maar dalo","jaan se maaro",
  "terrorist","bomb blast","genocide","ethnic cleansing",
  "kashmir hamara","goli maaro","shoot them",
]);

function keywordCheck(text) {
  const lower = text.toLowerCase();
  const words  = lower.split(/\s+/);
  for (const word of words) {
    const clean = word.replace(/[^a-z\u0900-\u097f]/g, ""); // strip punctuation
    if (HATE_KEYWORDS.has(clean) || [...HATE_KEYWORDS].some(k => lower.includes(k))) {
      return { flagged: true, label: "hate", confidence: 0.95, scores: {}, fromKeyword: true };
    }
    if (OFFENSIVE_KEYWORDS.has(clean)) {
      return { flagged: true, label: "offensive", confidence: 0.92, scores: {}, fromKeyword: true };
    }
  }
  return null;
}

// ── YouTube chat selectors ────────────────────────────────────────────────────
const YT_CHAT_SELECTORS = [
  "#item-list.yt-live-chat-item-list-renderer",
  "#items.yt-live-chat-item-list-renderer",
  "yt-live-chat-item-list-renderer #items",
  "#chat-messages",
  "#contents.yt-live-chat-item-list-renderer",
];
const YT_MSG_SELECTOR  = "yt-live-chat-text-message-renderer";
const YT_TEXT_SELECTOR = "#message";

chrome.storage.sync.get(["enabled","mode"], (data) => {
  extensionEnabled = data.enabled !== false;
});
chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "TOGGLE") extensionEnabled = msg.enabled;
});

// ── Init ──────────────────────────────────────────────────────────────────────
function init() {
  if (!window.location.hostname.includes("youtube.com")) return;
  console.log("[HinglishGuard] Starting...");

  // Watch page for iframe appearing
  new MutationObserver(tryAttach).observe(document.body, { childList: true, subtree: true });
  tryAttach();

  // Retry every 2s (faster than before)
  setInterval(() => { if (!isAttached) tryAttach(); }, 2000);
}

function tryAttach() {
  const iframe = document.querySelector("iframe#chatframe");
  if (!iframe) return;

  const iframeDoc = iframe.contentDocument || iframe.contentWindow?.document;
  if (!iframeDoc || iframeDoc.readyState !== "complete") return;

  let container = null;
  for (const sel of YT_CHAT_SELECTORS) {
    container = iframeDoc.querySelector(sel);
    if (container) { console.log(`[HinglishGuard] Container: ${sel}`); break; }
  }
  if (!container || container._hgAttached) return;

  container._hgAttached = true;
  isAttached = true;
  attachObserver(container);

  iframe.contentWindow.addEventListener("unload", () => {
    isAttached = false;
    if (chatObserver) chatObserver.disconnect();
    chatObserver = null;
  });
}

// ── Observer ──────────────────────────────────────────────────────────────────
function attachObserver(container) {
  if (chatObserver) chatObserver.disconnect();

  chatObserver = new MutationObserver((mutations) => {
    if (!extensionEnabled) return;

    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) {
        if (!(node instanceof Element)) continue;

        const candidates = node.matches(YT_MSG_SELECTOR)
          ? [node]
          : [...node.querySelectorAll(YT_MSG_SELECTOR)];

        for (const msgEl of candidates) {
          const textEl = msgEl.querySelector(YT_TEXT_SELECTOR);
          if (!textEl || textEl.dataset.hgStatus) continue;

          const text = textEl.innerText?.trim();
          if (!text || text.length < 2) continue;

          textEl.dataset.hgStatus = "pending";

          // ── Keyword pre-filter: instant result, no API call needed ────────
          const kwResult = keywordCheck(text);
          if (kwResult) {
            applyResult(textEl, kwResult);
            savestat(kwResult.label);
            continue; // don't queue for API
          }

          // ── Queue for API ─────────────────────────────────────────────────
          if (pendingQueue.length >= MAX_QUEUE) {
            pendingQueue.shift(); // drop oldest to avoid memory buildup
          }
          pendingQueue.push({ el: textEl, text });
        }
      }
    }

    if (pendingQueue.length > 0) scheduleBatch();
  });

  chatObserver.observe(container, { childList: true, subtree: true });
  console.log("[HinglishGuard] Observer attached ✓");
}

// ── Batching ──────────────────────────────────────────────────────────────────
function scheduleBatch() {
  clearTimeout(debounceTimer);
  // Flush immediately if queue is getting large (fast chat)
  if (pendingQueue.length >= BATCH_SIZE) {
    flushBatch();
  } else {
    debounceTimer = setTimeout(flushBatch, DEBOUNCE_MS);
  }
}

async function flushBatch() {
  if (pendingQueue.length === 0) return;

  const batch = pendingQueue.splice(0, BATCH_SIZE);

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts: batch.map(b => b.text) })
    });
    if (!res.ok) return;

    const data = await res.json();
    data.results.forEach((result, i) => {
      if (batch[i].el.dataset.hgStatus === "pending") { // not already handled by keyword filter
        applyResult(batch[i].el, result);
        savestat(result.label);
      }
    });

    // Flush again immediately if more messages piled up during this API call
    if (pendingQueue.length > 0) flushBatch();

  } catch (err) {
    console.log("[HinglishGuard] API error:", err.message);
  }
}

// ── Save stat to storage (popup polls this) ───────────────────────────────────
function savestat(label) {
  chrome.storage.sync.get(["stats"], (data) => {
    const s = data.stats || { total:0, hate:0, offensive:0, clean:0 };
    s.total++;
    if (label === "hate")           s.hate++;
    else if (label === "offensive") s.offensive++;
    else                            s.clean++;
    chrome.storage.sync.set({ stats: s });
  });

  if (label === "hate" || label === "offensive") {
    flaggedCount++;
    chrome.runtime.sendMessage({ type: "COUNT_UPDATE", count: flaggedCount });
  }
}

// ── Apply visual to DOM ───────────────────────────────────────────────────────
function applyResult(el, result) {
  el.dataset.hgStatus = result.label;
  if (!result.flagged) return;

  chrome.storage.sync.get(["mode"], (data) => {
    const mode = data.mode || "blur";

    if (mode === "blur") {
      el.style.filter  = "blur(6px)";
      el.style.cursor  = "pointer";
      el.title = `[HinglishGuard] ${result.label} (${(result.confidence*100).toFixed(0)}%) — click to reveal`;
      el.addEventListener("click", () => {
        el.style.filter = "none";
        el.title = "";
      }, { once: true });

    } else if (mode === "flag") {
      if (el.querySelector(".hg-badge")) return; // don't double-badge
      const badge = document.createElement("span");
      badge.className   = "hg-badge";
      badge.textContent = result.label === "hate" ? "⚠ HATE" : "⚑ OFFENSIVE";
      badge.style.cssText = `
        display:inline-block;margin-left:6px;padding:1px 7px;border-radius:4px;
        font-size:10px;font-weight:700;vertical-align:middle;
        background:${result.label === "hate" ? "#E24B4A" : "#EF9F27"};color:#fff;`;
      el.appendChild(badge);

    } else if (mode === "hide") {
      const parent = el.closest("yt-live-chat-text-message-renderer");
      if (parent) parent.style.display = "none";
    }
  });
}

init();