/**
 * ============================================================================
 * FILE: frontend/src/voiceAssistant.js
 * PURPOSE: Female Voice Verdict Engine (Neural MP3 + Offline Browser Fallback).
 * ============================================================================
 *
 * WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
 * Speaks every inspection verdict out loud so operators don't have to watch the
 * screen constantly:
 *   1. Primary Engine  : Calls `POST /api/tts` (Microsoft Edge Neural Female MP3)
 *                        and caches audio blobs in memory for instant replay.
 *   2. Offline Fallback: Uses the browser's built-in Web Speech API
 *                        (`window.speechSynthesis`) when offline or selected.
 * No extra npm packages are needed.
 */

export const DEFAULT_VOICE_PACKS = [
  {
    id: 'en-US-AriaNeural',
    label: 'Aria HD — Natural Female (US)',
    accent: 'US English',
  },
  {
    id: 'en-GB-SoniaNeural',
    label: 'Sonia HD — Executive Female (UK)',
    accent: 'British English',
  },
  {
    id: 'en-IN-NeerjaNeural',
    label: 'Neerja HD — Clear Female (India)',
    accent: 'Indian English',
  },
  {
    id: 'en-US-JennyNeural',
    label: 'Jenny HD — Warm Assistant (US)',
    accent: 'US English',
  },
  {
    id: 'en-AU-NatashaNeural',
    label: 'Natasha HD — Studio Female (AU)',
    accent: 'Australian English',
  },
  {
    id: 'offline-browser-female',
    label: 'Offline Female Voice (Browser)',
    accent: 'Local System',
  },
];

const audioBlobCache = new Map();
let activeAudio = null;
let speakToken = 0;

const FEMALE_NAME_HINTS =
  /aria|jenny|sonia|neerja|natasha|libby|maisie|clara|molly|zira|hazel|heera|samantha|victoria|karen|moira|tessa|serena|ava|emma|allison|susan|michelle|female|woman/i;
const MALE_NAME_HINTS =
  /\b(david|mark|guy|ryan|george|james|daniel|richard|christopher|eric|steffan|liam|prabhat|ravi|male|man)\b/i;

/**
 * HOW IT WORKS:
 * Searches the device's built-in browser voices (`window.speechSynthesis.getVoices()`)
 * and picks the clearest English female voice in priority order:
 *   1. Natural / Online / Google female English voice
 *   2. Named OS female voice (Zira, Hazel, Heera, Samantha, etc.)
 *   3. Any non-male English voice (or first available voice as last resort).
 */
export function pickBestBrowserFemaleVoice() {
  if (typeof window === 'undefined' || !window.speechSynthesis) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  if (!voices.length) return null;

  const englishVoices = voices.filter((v) => /^en(-|_|$)/i.test(v.lang));
  const pool = englishVoices.length ? englishVoices : voices;

  // 1. Prefer Natural / Online female English voices
  const naturalFemale = pool.find(
    (v) =>
      /natural|online|google/i.test(v.name) &&
      FEMALE_NAME_HINTS.test(v.name) &&
      !MALE_NAME_HINTS.test(v.name)
  );
  if (naturalFemale) return naturalFemale;

  // 2. Any explicitly named female voice (e.g. Zira, Hazel, Heera, Google UK English Female)
  const namedFemale = pool.find(
    (v) => FEMALE_NAME_HINTS.test(v.name) && !MALE_NAME_HINTS.test(v.name)
  );
  if (namedFemale) return namedFemale;

  // 3. Any non-male English voice
  const nonMale = pool.find((v) => !MALE_NAME_HINTS.test(v.name));
  return nonMale || pool[0];
}

/** Stops any active Neural MP3 audio or browser speech immediately and invalidates older pending requests. */
export function stopFemaleSpeech() {
  speakToken += 1;
  if (activeAudio) {
    try {
      activeAudio.pause();
      activeAudio.currentTime = 0;
    } catch {
      // ignore
    }
    activeAudio = null;
  }
  if (typeof window !== 'undefined' && window.speechSynthesis) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}

/** Offline speech engine using the browser's built-in Web Speech API (works with zero internet). */
function speakBrowserFallback(text, token, onStart, onEnd) {
  if (typeof window === 'undefined' || !window.speechSynthesis) {
    onEnd?.();
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const chosen = pickBestBrowserFemaleVoice();
    if (chosen) {
      utter.voice = chosen;
      utter.lang = chosen.lang || 'en-US';
    } else {
      utter.lang = 'en-US';
    }
    utter.rate = 0.98;
    utter.pitch = 1.07;
    utter.volume = 1.0;
    utter.onstart = () => {
      if (token === speakToken) onStart?.();
    };
    utter.onend = () => {
      if (token === speakToken) onEnd?.();
    };
    utter.onerror = () => {
      if (token === speakToken) onEnd?.();
    };
    window.speechSynthesis.speak(utter);
  } catch {
    onEnd?.();
  }
}

/**
 * HOW IT WORKS (MAIN VOICE FUNCTION):
 *   1. Cancels any currently speaking audio and increments `speakToken` so stale fetches are ignored.
 *   2. If user chose offline browser voice -> calls `speakBrowserFallback()`.
 *   3. Checks `audioBlobCache` in browser RAM first; otherwise POSTs to `/api/tts` and caches the MP3 URL.
 *   4. Plays the MP3 via `new Audio(url)`; automatically falls back to offline speech if anything fails.
 */
export async function speakFemaleVerdict(
  text,
  voiceId = 'en-US-AriaNeural',
  { onStart, onEnd } = {}
) {
  if (!text) return;
  stopFemaleSpeech();
  const currentToken = speakToken;

  if (voiceId === 'offline-browser-female') {
    speakBrowserFallback(text, currentToken, onStart, onEnd);
    return;
  }

  const cacheKey = `${voiceId}::${text}`;
  try {
    let audioUrl = audioBlobCache.get(cacheKey);
    if (!audioUrl) {
      const resp = await fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, voice: voiceId }),
      });
      if (!resp.ok) {
        throw new Error(`TTS HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      if (!blob || blob.size < 200) {
        throw new Error('Empty TTS audio');
      }
      audioUrl = URL.createObjectURL(blob);
      audioBlobCache.set(cacheKey, audioUrl);
    }

    if (currentToken !== speakToken) return;

    const audio = new Audio(audioUrl);
    activeAudio = audio;
    audio.onplay = () => {
      if (currentToken === speakToken) onStart?.();
    };
    audio.onended = () => {
      if (activeAudio === audio) activeAudio = null;
      if (currentToken === speakToken) onEnd?.();
    };
    audio.onerror = () => {
      if (activeAudio === audio) activeAudio = null;
      if (currentToken === speakToken) {
        speakBrowserFallback(text, currentToken, onStart, onEnd);
      }
    };

    await audio.play();
  } catch {
    if (currentToken === speakToken) {
      speakBrowserFallback(text, currentToken, onStart, onEnd);
    }
  }
}
