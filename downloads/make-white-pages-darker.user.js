// ==UserScript==
// @name         Make white pages darker
// @namespace    http://tampermonkey.net/
// @version      2026-06-08
// @description  make white pages darker; ctrl+alt+cmd+F1 darker / F2 lighter, F3 toggles on/off (per site, macOS)
// @author       OliverNguyen.io
// @match        *://*/*
// @icon         https://cdn-icons-png.flaticon.com/512/4445/4445942.png
// @grant        none
// ==/UserScript==

(function() {
  'use strict';
  const OVERLAY_ID = 'z_darker';
  const THRESHOLD = 240; // RGB threshold for "white" detection
  const STORAGE_KEY = 'z_darker_opacity';
  const ENABLED_KEY = 'z_darker_enabled';
  // 👉 Dim color, yellow
  const OVERLAY_RGB = '15, 8, 0';
  // 👉 Alternative, gray: '0, 0, 0'
  const DEFAULT_OPACITY = 0.16;
  const STEP = 0.02; // opacity delta per keypress
  const MIN = 0;
  const MAX = 0.6;

  // --- Brightness state (persisted per-site via localStorage) ---
  // A stored value means the user has taken manual control of this site:
  // we always apply it and ignore the dark-mode / white-page detection.
  let userControlled = false;
  let opacity = DEFAULT_OPACITY;
  let enabled = true;
  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored !== null) {
    const parsed = parseFloat(stored);
    if (!Number.isNaN(parsed)) {
      opacity = clamp(parsed);
      userControlled = true;
    }
  }
  const storedEnabled = localStorage.getItem(ENABLED_KEY);
  if (storedEnabled !== null) {
    enabled = storedEnabled === '1';
    userControlled = true;
  }

  function clamp(v) {
    return Math.min(MAX, Math.max(MIN, v));
  }
  function buildBg() {
    return `rgba(${OVERLAY_RGB}, ${opacity})`;
  }

  // --- macOS-style HUD: sun icon + level bar, auto-fades after 2s ---
  const HUD_ID = 'z_darker_hud';
  const FILL_ID = 'z_darker_hud_fill';
  let hudTimer = null;

  function showHUD() {
    // 👉 brightness level: more light = fuller bar. F1 (lighter) lowers opacity → fills more.
    const level = enabled ? 1 - opacity / MAX : 1;

    let hud = document.getElementById(HUD_ID);
    if (!hud) {
      hud = document.createElement('div');
      hud.id = HUD_ID;
      hud.style.cssText = `
        position: fixed;
        left: 50%; bottom: 12%;
        transform: translateX(-50%);
        display: flex; flex-direction: column; align-items: center;
        gap: 18px;
        width: 150px; padding: 24px;
        box-sizing: border-box;
        background: rgba(40, 40, 40, 0.5);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border-radius: 20px;
        pointer-events: none;
        z-index: 2147483647;
        opacity: 0;
        transition: opacity 0.35s ease;
      `;
      hud.innerHTML = `
        <svg width="60" height="60" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round">
          <circle cx="12" cy="12" r="4.2" fill="#fff" stroke="none"></circle>
          <line x1="12" y1="2.2" x2="12" y2="5"></line>
          <line x1="12" y1="19" x2="12" y2="21.8"></line>
          <line x1="2.2" y1="12" x2="5" y2="12"></line>
          <line x1="19" y1="12" x2="21.8" y2="12"></line>
          <line x1="5.1" y1="5.1" x2="7" y2="7"></line>
          <line x1="17" y1="17" x2="18.9" y2="18.9"></line>
          <line x1="5.1" y1="18.9" x2="7" y2="17"></line>
          <line x1="17" y1="7" x2="18.9" y2="5.1"></line>
        </svg>
        <div style="width: 100%; height: 6px; border-radius: 3px; background: rgba(255,255,255,0.25); overflow: hidden;">
          <div id="${FILL_ID}" style="height: 100%; width: 0%; background: #fff; border-radius: 3px; transition: width 0.15s ease;"></div>
        </div>
      `;
      document.documentElement.appendChild(hud);
    }

    const fill = document.getElementById(FILL_ID);
    if (fill) fill.style.width = `${Math.round(level * 100)}%`;

    void hud.offsetWidth; // force reflow so the fade-in runs on first build
    hud.style.opacity = '1';
    clearTimeout(hudTimer);
    hudTimer = setTimeout(() => { hud.style.opacity = '0'; }, 2000);
  }

  // --- Detect system theme ---
  const darkModeQuery = window.matchMedia('(prefers-color-scheme: dark)');

  // --- Detect if background is near white ---
  function isBackgroundWhite(threshold = THRESHOLD) {
    function check(elem) {
      if (!elem) return false;
      const bg = window.getComputedStyle(elem).backgroundColor;

      const match = bg.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
      if (!match) return false;

      const [r, g, b] = match.slice(1).map(Number);
      return r > threshold && g > threshold && b > threshold;
    }
    return check(document.body) || check(document.documentElement) || check(document.querySelector('main'));
  }

  // --- Apply or remove dim overlay ---
  function toggleOverlay(enable) {
    let overlay = document.getElementById(OVERLAY_ID);

    if (enable) {
      if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = OVERLAY_ID;
        overlay.style.cssText = `
          position: fixed;
          top: 0; left: 0;
          width: 100%; height: 100%;
          background: ${buildBg()};
          pointer-events: none;
          z-index: 99999999;
        `;
        document.documentElement.appendChild(overlay);
        console.log('[>>>—— DARKEN WHITE PAGE ——<<<]');
      } else {
        // 👉 refresh so live opacity changes show
        overlay.style.background = buildBg();
      }
    } else if (overlay) {
      overlay.remove();
      console.log('[>>>—— REMOVE DARKEN OVERLAY ——<<<]');
    }
  }

  // --- Decide whether to dim ---
  function run() {
    if (userControlled) {
      // 👉 manual control wins, survives reloads, ignores detection
      toggleOverlay(enabled && opacity > 0);
      return;
    }
    const isDarkMode = darkModeQuery.matches;
    const isWhitePage = isBackgroundWhite();
    toggleOverlay(isDarkMode && isWhitePage);
  }

  // --- Adjust brightness via hotkeys (persisted per-site) ---
  function adjust(delta) {
    opacity = clamp(opacity + delta);
    userControlled = true;
    enabled = true; // tuning brightness implies wanting the overlay on
    localStorage.setItem(STORAGE_KEY, String(opacity));
    localStorage.setItem(ENABLED_KEY, '1');
    toggleOverlay(opacity > 0); // force overlay on when darkening, off at 0
    showHUD();
    console.log(`[>>>—— DARKEN OPACITY ${opacity.toFixed(2)} ——<<<]`);
  }

  // --- Toggle overlay on/off, keeping the chosen opacity ---
  function toggle() {
    userControlled = true;
    enabled = !enabled;
    if (enabled && opacity <= 0) opacity = DEFAULT_OPACITY; // restore something visible
    localStorage.setItem(STORAGE_KEY, String(opacity));
    localStorage.setItem(ENABLED_KEY, enabled ? '1' : '0');
    toggleOverlay(enabled && opacity > 0);
    showHUD();
    console.log(`[>>>—— DARKEN ${enabled ? 'ON' : 'OFF'} ——<<<]`);
  }

  // ctrl+alt+cmd+F1 → darker, F2 → lighter, F3 → toggle on/off (macOS)
  window.addEventListener('keydown', (e) => {
    if (!(e.ctrlKey && e.altKey && e.metaKey)) return;
    if (e.code === 'F1') {
      adjust(STEP);
    } else if (e.code === 'F2') {
      adjust(-STEP);
    } else if (e.code === 'F3') {
      toggle();
    } else {
      return;
    }
    e.preventDefault();
    e.stopPropagation();
  }, true);

  // --- Initial + reactive ---
  run();
  if (document.readyState === 'complete' || document.readyState === 'interactive') {
    run();
  } else {
    document.addEventListener('DOMContentLoaded', run);
  }

  // React to system theme changes
  darkModeQuery.addEventListener('change', run);
})();
