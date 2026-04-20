/* ═══════════════════════════════════════════════════════════════
   SignSpeak — Frontend Logic
   Polling, prediction display, sentence builder, stats
   ═══════════════════════════════════════════════════════════════ */

// ─── State ─────────────────────────────────────────────────────
const state = {
  currentLetter: '',
  confidence: 0,
  holdLetter: '',
  holdCount: 0,
  holdThreshold: 10,          // 10 polls × 200 ms ≈ 2 s
  sentence: '',
  cooldown: false,
  totalDetections: 0,
  confidenceSum: 0,
  sessionStart: Date.now(),
  prevLetter: null,            // for pop animation
};

// ─── DOM References ────────────────────────────────────────────
const $letter        = document.getElementById('predicted-letter');
const $confidenceVal = document.getElementById('confidence-value');
const $confidenceBar = document.getElementById('confidence-bar');
const $statusWrap    = document.getElementById('detection-status');
const $statusText    = document.getElementById('status-text');
const $holdBar       = document.getElementById('hold-bar');
const $holdText      = document.getElementById('hold-text');
const $sentenceText  = document.getElementById('sentence-text');
const $grid          = document.getElementById('alphabet-grid');
const $statDetect    = document.getElementById('stat-detections-val');
const $statConf      = document.getElementById('stat-confidence-val');
const $statSession   = document.getElementById('stat-session-val');

// ─── Build Alphabet Grid ──────────────────────────────────────
const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

function buildAlphabetGrid() {
  LETTERS.forEach(l => {
    const card = document.createElement('div');
    card.className = 'alphabet-card';
    card.dataset.letter = l;
    card.textContent = l;
    $grid.appendChild(card);
  });
}
buildAlphabetGrid();

// ─── Polling ──────────────────────────────────────────────────
function poll() {
  fetch('/prediction')
    .then(r => r.json())
    .then(data => {
      updatePrediction(data);
      updateHold(data);
      highlightAlphabet(data.letter);
      updateStats(data);
    })
    .catch(() => {});          // silently ignore transient failures
}

// ─── Prediction Display ───────────────────────────────────────
function updatePrediction(data) {
  const letter = data.letter || '';
  const conf   = data.confidence || 0;

  // Skip "nothing" predictions
  const displayLetter = (letter.toLowerCase() === 'nothing') ? '' : letter;

  if (displayLetter) {
    $letter.textContent = displayLetter;
    // Trigger pop animation when letter changes
    if (displayLetter !== state.prevLetter) {
      $letter.classList.remove('active');
      void $letter.offsetWidth;          // reflow trick
      $letter.classList.add('active');
      state.prevLetter = displayLetter;
    } else {
      $letter.classList.add('active');
    }
    $confidenceVal.textContent = conf.toFixed(1) + '%';
    $confidenceBar.style.width = conf + '%';
    $statusWrap.classList.add('detected');
    $statusText.textContent = 'Hand Detected';
  } else {
    $letter.textContent = '?';
    $letter.classList.remove('active');
    $confidenceVal.textContent = '0%';
    $confidenceBar.style.width = '0%';
    $statusWrap.classList.remove('detected');
    $statusText.textContent = 'Show your hand';
    state.prevLetter = null;
  }

  state.currentLetter = displayLetter;
  state.confidence = conf;
}

// ─── Hold-to-Add ──────────────────────────────────────────────
function updateHold(data) {
  if (state.cooldown) return;

  const letter = data.letter || '';
  const isNothing = letter.toLowerCase() === 'nothing';
  const effective = isNothing ? '' : letter;

  if (effective && effective === state.holdLetter && data.confidence > 40) {
    state.holdCount++;
  } else {
    state.holdLetter = effective;
    state.holdCount = effective ? 1 : 0;
  }

  const progress = Math.min((state.holdCount / state.holdThreshold) * 100, 100);
  $holdBar.style.width = progress + '%';

  if (state.holdCount >= state.holdThreshold && effective) {
    // Decide what to add
    const lower = effective.toLowerCase();
    if (lower === 'del') {
      deleteLast();
    } else if (lower === 'space') {
      addSpace();
    } else {
      state.sentence += effective;
      updateSentence();
    }

    state.holdCount = 0;
    state.cooldown = true;
    $holdText.textContent = '✓ Added!';
    $holdBar.style.width = '0%';

    setTimeout(() => {
      state.cooldown = false;
      $holdText.textContent = 'Hold sign to add…';
    }, 1200);
  } else if (effective) {
    $holdText.textContent = `Hold "${effective}" to add…`;
  } else {
    $holdText.textContent = 'Hold sign to add…';
    $holdBar.style.width = '0%';
  }
}

// ─── Sentence Builder ─────────────────────────────────────────
function updateSentence() {
  $sentenceText.textContent = state.sentence;
  // Auto-scroll to end
  const display = document.getElementById('sentence-display');
  display.scrollLeft = display.scrollWidth;
}

function addSpace() {
  state.sentence += ' ';
  updateSentence();
}

function deleteLast() {
  state.sentence = state.sentence.slice(0, -1);
  updateSentence();
}

function clearSentence() {
  state.sentence = '';
  updateSentence();
}

function copySentence() {
  navigator.clipboard.writeText(state.sentence).then(() => {
    const btn = document.getElementById('copy-btn');
    const original = btn.textContent;
    btn.textContent = '✓ Copied!';
    setTimeout(() => { btn.textContent = original; }, 1500);
  });
}

// Expose to HTML onclick
window.addSpace      = addSpace;
window.deleteLast    = deleteLast;
window.clearSentence = clearSentence;
window.copySentence  = copySentence;

// ─── Alphabet Highlight ───────────────────────────────────────
let activeCard = null;

function highlightAlphabet(letter) {
  if (activeCard) activeCard.classList.remove('active');

  if (letter && letter.length === 1) {
    const card = $grid.querySelector(`[data-letter="${letter.toUpperCase()}"]`);
    if (card) {
      card.classList.add('active');
      activeCard = card;
    }
  }
}

// ─── Stats ────────────────────────────────────────────────────
function updateStats(data) {
  if (data.letter && data.letter.toLowerCase() !== 'nothing') {
    state.totalDetections++;
    state.confidenceSum += data.confidence;
  }
  $statDetect.textContent = state.totalDetections.toLocaleString();
  const avg = state.totalDetections > 0
    ? (state.confidenceSum / state.totalDetections).toFixed(1)
    : 0;
  $statConf.textContent = avg + '%';
}

function updateSessionTime() {
  const elapsed = Math.floor((Date.now() - state.sessionStart) / 1000);
  const m = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const s = String(elapsed % 60).padStart(2, '0');
  $statSession.textContent = `${m}:${s}`;
}

// ─── Intervals ────────────────────────────────────────────────
setInterval(poll, 200);
setInterval(updateSessionTime, 1000);
