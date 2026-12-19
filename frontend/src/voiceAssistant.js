/**
 * Female Voice Pack Assistant for Jaguar Land Rover Vision AOI.
 *
 * Primary Engine : Studio Neural Female TTS (/api/tts backed by Microsoft Edge Neural Voices)
 *                  with instant client-side Blob caching.
 * Fallback Engine: Smart Browser Web Speech Female Voice selector (works 100% offline).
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
