/**
 * ============================================================================
 * FILE: frontend/src/App.jsx
 * PURPOSE: Main React Workstation UI for Jaguar Land Rover Hybrid Vision AOI.
 * ============================================================================
 *
 * WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
 * Renders the complete operator dashboard in the browser:
 *   1. Top Navbar      : Backend status dot + Female Voice Pack selector/mute.
 *   2. 4 KPI Cards     : Total, Approved (OK), Rejected (NOT OK), First-Pass Yield.
 *   3. Left Panel      : File drag-and-drop upload OR Live Camera viewfinder with
 *                        real-time vector tracking overlay (`/api/track`) that draws
 *                        hole ring, GO-pin, burr alert, and green sticker box!
 *   4. Right Stage     : Verdict banner, Overlay / Original / Split image tabs,
 *                        2x Bore Zoom thumbnail, Stage 1 & 2 tolerance gauges,
 *                        and fullscreen image lightbox modal.
 *
 * LIBRARIES USED AND WHY WE NEED THEM:
 * - react (`useState`, `useEffect`, `useRef`):
 *     * `useState`  : Live UI state (result, counters, voice, camera, errors).
 *     * `useEffect` : Startup API checks + continuous `/api/track` live loop.
 *     * `useRef`    : Direct handles to `<video>`, `<canvas>`, and file inputs.
 * - react-icons/bs     : Crisp Bootstrap SVG icons (no external CDN needed).
 * - ./voiceAssistant.js: Our helper that plays spoken PASS/REJECT verdicts.
 */

import React, { useEffect, useRef, useState } from 'react';
import {
  BsArrowCounterclockwise,
  BsArrowsFullscreen,
  BsBullseye,
  BsCameraFill,
  BsCameraVideoFill,
  BsCameraVideoOffFill,
  BsCheckCircleFill,
  BsClockHistory,
  BsCloudArrowUpFill,
  BsDownload,
  BsExclamationTriangleFill,
  BsEyeFill,
  BsGraphUpArrow,
  BsImage,
  BsInfoCircleFill,
  BsLayersFill,
  BsLayoutSplit,
  BsPatchCheckFill,
  BsShieldCheck,
  BsSliders,
  BsSoundwave,
  BsSymmetryVertical,
  BsVolumeMuteFill,
  BsVolumeUpFill,
  BsXCircleFill,
  BsXLg,
  BsXOctagonFill,
} from 'react-icons/bs';
import {
  DEFAULT_VOICE_PACKS,
  speakFemaleVerdict,
  stopFemaleSpeech,
} from './voiceAssistant.js';

const MAX_ROUGHNESS_PCT = 1.105;
const MAX_BURR_PCT = 4.82;
const MIN_STICKER_RATIO = 1.10;

export default function App() {
  // Core inspection state
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [apiOnline, setApiOnline] = useState(true);

  // Acquisition mode: 'upload' | 'camera'
  const [acquireTab, setAcquireTab] = useState('upload');
  const [dragActive, setDragActive] = useState(false);

  // Stage view mode: 'overlay' | 'original' | 'split'
  const [viewMode, setViewMode] = useState('overlay');
  const [lightboxImg, setLightboxImg] = useState(null);

  // Session KPIs & in-memory history (no dataset links)
  const [counts, setCounts] = useState({ total: 0, ok: 0, ng: 0 });
  const [history, setHistory] = useState([]);

  // Female Voice Pack Assistant state
  const [voicePacks, setVoicePacks] = useState(DEFAULT_VOICE_PACKS);
  const [selectedVoice, setSelectedVoice] = useState('en-US-AriaNeural');
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);

  // Live Camera state
  const [cameraOpen, setCameraOpen] = useState(false);
  const [mirrorCam, setMirrorCam] = useState(false);
  const [videoDevices, setVideoDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState('');

  const videoRef = useRef(null);
  const trackCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);
  const mobileSnapInputRef = useRef(null);
  const baumerSettingsTimerRef = useRef(null);
  const [liveHoleInfo, setLiveHoleInfo] = useState(null);

  // Baumer VCXU-32C Industrial Camera state
  const [baumerStatus, setBaumerStatus] = useState({
    neoapi_installed: false,
    connected: false,
    exposure: 100000,
    gain: 0,
  });
  const [baumerFrameUrl, setBaumerFrameUrl] = useState('');
  const [baumerBusy, setBaumerBusy] = useState(false);
  const [baumerManualOverride, setBaumerManualOverride] = useState(false);

  // Poll live Baumer preview frame when Baumer tab is open and camera is connected
  useEffect(() => {
    if (acquireTab !== 'baumer' || !baumerStatus.connected) return;
    let active = true;
    let lastObjUrl = null;

    async function pollBaumer() {
      while (active) {
        if (!loading) {
          try {
            const resp = await fetch(`/api/baumer/frame?t=${Date.now()}`);
            if (resp.ok && active) {
              const blob = await resp.blob();
              const objUrl = URL.createObjectURL(blob);
              if (lastObjUrl) URL.revokeObjectURL(lastObjUrl);
              lastObjUrl = objUrl;
              setBaumerFrameUrl(objUrl);
            }
          } catch {
            // Ignore transient frame drop
          }
        }
        await new Promise((r) => setTimeout(r, 140));
      }
    }

    pollBaumer();
    return () => {
      active = false;
      if (lastObjUrl) URL.revokeObjectURL(lastObjUrl);
    };
  }, [acquireTab, baumerStatus.connected, loading]);

  async function refreshBaumerStatus() {
    try {
      const r = await fetch('/api/baumer/status');
      if (r.ok) {
        const data = await r.json();
        setBaumerStatus((prev) => ({ ...prev, ...data }));
      }
    } catch {
      // Ignore
    }
  }

  async function connectBaumer() {
    setBaumerBusy(true);
    setError('');
    try {
      const resp = await fetch('/api/baumer/connect', { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || 'Could not connect to Baumer camera.');
      }
      setBaumerStatus((prev) => ({ ...prev, ...data }));
    } catch (err) {
      setError(err.message);
    } finally {
      setBaumerBusy(false);
    }
  }

  async function disconnectBaumer() {
    setBaumerBusy(true);
    try {
      const resp = await fetch('/api/baumer/disconnect', { method: 'POST' });
      if (resp.ok) {
        const data = await resp.json();
        setBaumerStatus((prev) => ({ ...prev, ...data }));
      }
      setBaumerFrameUrl('');
    } finally {
      setBaumerBusy(false);
    }
  }

  async function updateBaumerSetting(patch) {
    try {
      const resp = await fetch('/api/baumer/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      if (resp.ok) {
        const data = await resp.json();
        setBaumerStatus((prev) => ({ ...prev, ...data }));
      }
    } catch {
      // Ignore
    }
  }

  function updateBaumerSettingDebounced(patch) {
    if (baumerSettingsTimerRef.current) {
      clearTimeout(baumerSettingsTimerRef.current);
    }
    baumerSettingsTimerRef.current = setTimeout(() => {
      updateBaumerSetting(patch);
    }, 180);
  }

  async function captureAndInspectBaumer() {
    setLoading(true);
    setError('');
    try {
      const resp = await fetch('/api/baumer/inspect', { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || 'Baumer capture & inspection failed.');
      }
      setApiOnline(true);
      recordInspectionResult(data);
    } catch (err) {
      setError(err.message || 'Baumer capture failed.');
    } finally {
      setLoading(false);
    }
  }

  // Gentle live hole-scanning circle overlay (runs alongside green center reticle without flooding Wi-Fi)
  useEffect(() => {
    if (!cameraOpen) {
      setLiveHoleInfo(null);
      return;
    }
    let active = true;
    const scratchCanvas = document.createElement('canvas');

    function drawHoleOverlay(track) {
      const video = videoRef.current;
      const canvas = trackCanvasRef.current;
      if (!video || !canvas) return;
      const rect = video.getBoundingClientRect();
      const cw = Math.max(1, Math.round(rect.width));
      const ch = Math.max(1, Math.round(rect.height));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, cw, ch);
      if (!track?.hole?.detected || !video.videoWidth || !video.videoHeight) return;

      const vidAspect = video.videoWidth / video.videoHeight;
      const boxAspect = cw / ch;
      let drawW, drawH, offX, offY;
      if (vidAspect > boxAspect) {
        drawW = cw;
        drawH = cw / vidAspect;
        offX = 0;
        offY = (ch - drawH) / 2;
      } else {
        drawH = ch;
        drawW = ch * vidAspect;
        offY = 0;
        offX = (cw - drawW) / 2;
      }

      const mapX = (nx) => offX + (mirrorCam ? 1 - nx : nx) * drawW;
      const mapY = (ny) => offY + ny * drawH;

      const h = track.hole;
      const cx = mapX(h.cx);
      const cy = mapY(h.cy);
      const pinCx = mapX(h.pin_cx);
      const pinCy = mapY(h.pin_cy);
      const outerR = Math.max(6, (h.rx * drawW + h.ry * drawH) / 2);
      const pinR = Math.max(4, h.pin_r * drawW);

      // Strictly keep live hole-scanning circle INSIDE the big green center reticle (112px -> radius 56px)
      const reticleCx = cw / 2;
      const reticleCy = ch / 2;
      const reticleR = 56;
      const distFromReticleCenter = Math.hypot(cx - reticleCx, cy - reticleCy);
      if (distFromReticleCenter > reticleR) {
        return;
      }

      ctx.save();
      // Clip drawing strictly inside the big green reticle circle
      ctx.beginPath();
      ctx.arc(reticleCx, reticleCy, reticleR - 2, 0, Math.PI * 2);
      ctx.clip();

      // Outer cyan scanning ring around the detected hole
      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, outerR + 3, 0, Math.PI * 2);
      ctx.stroke();

      // Inner GO-Pin status circle (green if bore OK, red if burr/undersize)
      ctx.strokeStyle = h.hole_ok ? '#22c55e' : '#ef4444';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(pinCx, pinCy, pinR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    async function pollHole() {
      while (active) {
        const video = videoRef.current;
        if (video && video.readyState >= 2 && video.videoWidth > 0 && !loading) {
          try {
            const targetW = Math.min(560, video.videoWidth);
            const scale = targetW / video.videoWidth;
            const targetH = Math.max(64, Math.round(video.videoHeight * scale));
            scratchCanvas.width = targetW;
            scratchCanvas.height = targetH;
            const sctx = scratchCanvas.getContext('2d');
            sctx.drawImage(video, 0, 0, targetW, targetH);

            const blob = await new Promise((resolve) =>
              scratchCanvas.toBlob(resolve, 'image/jpeg', 0.7)
            );
            if (blob && active) {
              const form = new FormData();
              form.append('file', blob, 'track.jpg');
              const resp = await fetch('/api/track', { method: 'POST', body: form });
              if (resp.ok && active) {
                const trackData = await resp.json();
                setLiveHoleInfo(trackData);
                drawHoleOverlay(trackData);
              }
            }
          } catch {
            // Ignore transient frame drop
          }
        }
        await new Promise((r) => setTimeout(r, 220));
      }
    }

    pollHole();
    return () => {
      active = false;
    };
  }, [cameraOpen, mirrorCam, loading]);

  useEffect(() => {
    // Check backend health & available neural female voice packs
    fetch('/api/health')
      .then((r) => setApiOnline(r.ok))
      .catch(() => setApiOnline(false));

    fetch('/api/voices')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.voices) && data.voices.length > 0) {
          const merged = [
            ...data.voices,
            {
              id: 'offline-browser-female',
              label: 'Offline Female Voice (Browser)',
              accent: 'Local System',
            },
          ];
          setVoicePacks(merged);
          if (data.default) setSelectedVoice(data.default);
        }
      })
      .catch(() => {});

    // Preload browser speech voices list for offline fallback
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      window.speechSynthesis.getVoices();
    }

    const onKeyDown = (e) => {
      if (e.key === 'Escape') setLightboxImg(null);
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      if (baumerSettingsTimerRef.current) {
        clearTimeout(baumerSettingsTimerRef.current);
      }
      stopCamera();
      stopFemaleSpeech();
    };
  }, []);

  /** Plays spoken female verdict audio via voiceAssistant.js (unless muted, or if `forceSpeak=true`). */
  function announceText(text, forceSpeak = false) {
    if ((!voiceEnabled && !forceSpeak) || !text) return;
    speakFemaleVerdict(text, selectedVoice, {
      onStart: () => setIsSpeaking(true),
      onEnd: () => setIsSpeaking(false),
    });
  }

  /** Returns the backend's `voice_announcement` text, or builds a matching English fallback sentence. */
  function buildFallbackSpeech(data) {
    if (!data) return '';
    if (data.voice_announcement) return data.voice_announcement;
    if (data.status === 'OK') {
      return 'Inspection passed. The hole bore is clean, and the green O K approval sticker is present.';
    }
    if (data.predicted_class === 'okstickermissing') {
      return 'Inspection rejected. The hole bore is okay, but the green O K sticker is missing.';
    }
    if (!data.hole?.detected) {
      return 'Inspection rejected. Primary inspection hole was not detected or is blocked.';
    }
    return 'Inspection rejected. Hole is undersize with an inner burr defect detected.';
  }

  /**
   * HOW IT WORKS: Updates the dashboard after an inspection finishes — stores the result,
   * switches viewer to Annotated Overlay, increments Total/OK/NG counters, prepends to the
   * 12-item Recent Session Log, and speaks the verdict aloud.
   */
  function recordInspectionResult(data) {
    setResult(data);
    setViewMode('overlay');
    setCounts((prev) => ({
      total: prev.total + 1,
      ok: prev.ok + (data.status === 'OK' ? 1 : 0),
      ng: prev.ng + (data.status !== 'OK' ? 1 : 0),
    }));

    const entry = {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      data,
    };
    setHistory((prev) => [entry, ...prev].slice(0, 12));

    announceText(buildFallbackSpeech(data));
  }

  /**
   * HOW IT WORKS: Sends any image `File` (drag-drop, file browser, or camera capture) as
   * `multipart/form-data` to `POST /api/inspect`, shows loading spinner while OpenCV/CNN
   * runs on the server, and feeds the returned JSON report to `recordInspectionResult()`.
   */
  async function uploadAndInspect(file) {
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const resp = await fetch('/api/inspect', {
        method: 'POST',
        body: form,
      });
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `Inspection server error (${resp.status})`);
      }
      const data = await resp.json();
      setApiOnline(true);
      recordInspectionResult(data);
    } catch (err) {
      setError(err.message || 'Failed to inspect uploaded image.');
    } finally {
      setLoading(false);
    }
  }

  /**
   * HOW IT WORKS: Requests webcam/phone camera access (`navigator.mediaDevices.getUserMedia`,
   * preferring the rear camera on mobile), lists available video devices for switching,
   * and attaches the live stream to `<video ref={videoRef} />`.
   */
  async function startCamera(preferredDeviceId = selectedDeviceId) {
    setError('');
    stopCamera();
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera access is not supported in this browser.');
      }

      const videoConstraints = preferredDeviceId
        ? {
            deviceId: { exact: preferredDeviceId },
            width: { ideal: 1920 },
            height: { ideal: 1440 },
          }
        : {
            width: { ideal: 1920 },
            height: { ideal: 1440 },
            facingMode: { ideal: 'environment' },
          };

      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      streamRef.current = stream;
      setCameraOpen(true);

      // Enumerate video inputs after permission is granted
      const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      const cams = devices.filter((d) => d.kind === 'videoinput');
      setVideoDevices(cams);
      if (!preferredDeviceId && cams.length > 0) {
        const activeTrack = stream.getVideoTracks()[0];
        const activeId = activeTrack?.getSettings?.()?.deviceId || cams[0].deviceId;
        setSelectedDeviceId(activeId);
      }

      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 40);
    } catch (err) {
      setError(
        `Unable to access camera (${err.message}). Please allow camera permissions or use Upload Image.`
      );
    }
  }

  /** Stops every active video track so the camera hardware turns off cleanly and ends live tracking. */
  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }

  /** Copies the current full-resolution `<video>` frame onto a canvas, encodes JPEG, and runs `uploadAndInspect()`. */
  function captureFromCamera() {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) {
      setError('Camera feed is still initializing. Wait a moment and capture again.');
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (mirrorCam) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (blob) {
          const stamp = new Date().toISOString().replace(/[:.]/g, '-');
          const file = new File([blob], `live_capture_${stamp}.jpg`, {
            type: 'image/jpeg',
          });
          uploadAndInspect(file);
        }
      },
      'image/jpeg',
      0.95
    );
  }

  /** Creates a temporary download link to save the annotated overlay JPEG (`JLR_AOI_<status>_<name>.jpg`). */
  function downloadAnnotatedReport() {
    if (!result?.overlay_data_url) return;
    const a = document.createElement('a');
    a.href = result.overlay_data_url;
    const base = (result.filename || 'part').replace(/\.[^.]+$/, '');
    a.download = `JLR_AOI_${result.status}_${base}.jpg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }

  /** Stops speech playback and clears KPI counters, session history, current result, and error banner. */
  function resetSession() {
    stopFemaleSpeech();
    setIsSpeaking(false);
    setCounts({ total: 0, ok: 0, ng: 0 });
    setHistory([]);
    setResult(null);
    setError('');
  }

  // Computed metrics for Bootstrap UI
  const passYield =
    counts.total > 0 ? Math.round((counts.ok / counts.total) * 100) : 0;

  const verdictHeadline =
    result?.status === 'OK'
      ? 'APPROVED — PART OK'
      : result?.predicted_class === 'okstickermissing'
      ? 'REJECTED — HOLE OK, OK STICKER MISSING'
      : !result?.hole?.detected
      ? 'REJECTED — PRIMARY HOLE NOT DETECTED'
      : 'REJECTED — HOLE UNDERSIZE / INNER BURR';

  const roughnessPct = Number(result?.hole?.ellipse_std_pct ?? 0);
  const burrPct = Number(result?.hole?.p99_burr_pct ?? 0);
  const stickerRatio = Number(result?.sticker?.sticker_to_hole_ratio ?? 0);

  const roughnessBarWidth = Math.min(
    100,
    Math.round((roughnessPct / (MAX_ROUGHNESS_PCT * 1.6)) * 100)
  );
  const burrBarWidth = Math.min(
    100,
    Math.round((burrPct / (MAX_BURR_PCT * 1.6)) * 100)
  );
  const stickerBarWidth = Math.min(
    100,
    Math.round((stickerRatio / 8.0) * 100)
  );

  return (
    <div className="container-fluid py-3 px-3 px-lg-4 aoi-wrapper">
      {/* Top Executive Navbar */}
      <nav className="jlr-navbar p-3 mb-3 d-flex flex-wrap align-items-center justify-content-between gap-3">
        <div className="d-flex align-items-center gap-3">
          <div className="brand-emblem">
            <BsShieldCheck />
          </div>
          <div>
            <div className="d-flex align-items-center gap-2 flex-wrap">
              <h1 className="h5 mb-0 fw-bold text-white">
                Jaguar Land Rover — Automated Optical Inspection
              </h1>
              <span className="badge rounded-pill bg-dark border border-secondary d-inline-flex align-items-center gap-2 px-2 py-1">
                <span className="live-dot" />
                <span className="text-light" style={{ fontSize: '0.72rem' }}>
                  {apiOnline ? 'Vision Engine Ready' : 'Offline'}
                </span>
              </span>
            </div>
            <p className="mb-0 small text-slate-muted">
              Scale-Invariant Bore Metrology &amp; &ldquo;ACPPL OK&rdquo; Quality Approval Station
            </p>
          </div>
        </div>

        {/* Female Voice Pack Control Bar */}
        <div className="voice-control-bar d-flex flex-wrap align-items-center gap-2">
          {isSpeaking && (
            <span className="voice-wave-badge">
              <BsSoundwave /> Speaking...
            </span>
          )}

          <button
            type="button"
            className={`btn btn-sm d-inline-flex align-items-center gap-1 fw-semibold ${
              voiceEnabled ? 'btn-success' : 'btn-outline-secondary text-light'
            }`}
            onClick={() => {
              const next = !voiceEnabled;
              setVoiceEnabled(next);
              if (!next) {
                stopFemaleSpeech();
                setIsSpeaking(false);
              }
            }}
            title={voiceEnabled ? 'Mute Female Voice Assistant' : 'Enable Female Voice Assistant'}
          >
            {voiceEnabled ? <BsVolumeUpFill /> : <BsVolumeMuteFill />}
            <span>{voiceEnabled ? 'Voice ON' : 'Muted'}</span>
          </button>

          <select
            aria-label="Select Female Voice Pack"
            className="form-select form-select-sm voice-select"
            value={selectedVoice}
            onChange={(e) => setSelectedVoice(e.target.value)}
          >
            {voicePacks.map((vp) => (
              <option key={vp.id} value={vp.id}>
                {vp.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-sm btn-outline-info d-inline-flex align-items-center gap-1"
            onClick={() =>
              announceText(
                'Jaguar Land Rover vision inspection assistant ready. Please upload or capture a bracket image.',
                true
              )
            }
          >
            <BsSoundwave />
            <span>Test Voice</span>
          </button>
        </div>
      </nav>

      {/* 4 Bootstrap KPI Summary Cards */}
      <div className="row g-3 mb-4">
        <div className="col-6 col-xl-3">
          <div className="kpi-card d-flex align-items-center justify-content-between">
            <div>
              <div className="kpi-label">Total Inspected</div>
              <div className="kpi-value text-white mt-1">{counts.total}</div>
              <div className="small text-slate-muted">Active session parts</div>
            </div>
            <div className="kpi-icon neutral">
              <BsLayersFill />
            </div>
          </div>
        </div>

        <div className="col-6 col-xl-3">
          <div className="kpi-card d-flex align-items-center justify-content-between">
            <div>
              <div className="kpi-label">Approved (OK)</div>
              <div className="kpi-value mt-1" style={{ color: '#34d399' }}>
                {counts.ok}
              </div>
              <div className="small text-slate-muted">Bore &amp; Sticker verified</div>
            </div>
            <div className="kpi-icon ok">
              <BsCheckCircleFill />
            </div>
          </div>
        </div>

        <div className="col-6 col-xl-3">
          <div className="kpi-card d-flex align-items-center justify-content-between">
            <div>
              <div className="kpi-label">Rejected (NOT OK)</div>
              <div className="kpi-value mt-1" style={{ color: '#f87171' }}>
                {counts.ng}
              </div>
              <div className="small text-slate-muted">Burr or missing sticker</div>
            </div>
            <div className="kpi-icon ng">
              <BsXOctagonFill />
            </div>
          </div>
        </div>

        <div className="col-6 col-xl-3">
          <div className="kpi-card">
            <div className="d-flex align-items-center justify-content-between">
              <div>
                <div className="kpi-label">First-Pass Yield</div>
                <div className="kpi-value text-white mt-1">
                  {counts.total > 0 ? `${passYield}%` : '—'}
                </div>
              </div>
              <div className="d-flex align-items-center gap-2">
                {counts.total > 0 && (
                  <button
                    type="button"
                    className="btn btn-sm btn-outline-secondary text-light d-inline-flex align-items-center gap-1"
                    onClick={resetSession}
                    title="Reset Session Counters & History"
                  >
                    <BsArrowCounterclockwise /> Reset
                  </button>
                )}
                <div className="kpi-icon yield">
                  <BsGraphUpArrow />
                </div>
              </div>
            </div>
            <div className="progress jlr-progress mt-2">
              <div
                className="progress-bar bg-success"
                role="progressbar"
                style={{ width: `${passYield}%` }}
                aria-valuenow={passYield}
                aria-valuemin="0"
                aria-valuemax="100"
              />
            </div>
          </div>
        </div>
      </div>

      {/* Error Alert */}
      {error && (
        <div
          className="alert alert-danger d-flex align-items-center justify-content-between py-2 px-3 mb-3 rounded-3"
          role="alert"
        >
          <div className="d-flex align-items-center gap-2">
            <BsExclamationTriangleFill className="flex-shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-outline-danger py-0 px-2"
            onClick={() => setError('')}
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Workstation Grid */}
      <div className="row g-4 align-items-start">
        {/* LEFT COLUMN: Clean Live Acquisition + Criteria + Session Log */}
        <div className="col-12 col-lg-4">
          <div className="jlr-card p-3 p-md-4 mb-3">
            <div className="d-flex align-items-center justify-content-between mb-3">
              <h2 className="h6 mb-0 fw-bold text-white d-flex align-items-center gap-2">
                <BsBullseye className="text-info" />
                <span>Part Image Acquisition</span>
              </h2>
              {loading && (
                <span className="badge bg-primary d-inline-flex align-items-center gap-2">
                  <span
                    className="spinner-border spinner-border-sm"
                    role="status"
                    aria-hidden="true"
                  />
                  Inspecting...
                </span>
              )}
            </div>

            {/* Hidden File Inputs */}
            <input
              ref={fileInputRef}
              type="file"
              accept=".bmp,.png,.jpg,.jpeg,.webp,image/*"
              className="d-none"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadAndInspect(f);
                e.target.value = '';
              }}
            />
            <input
              ref={mobileSnapInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="d-none"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadAndInspect(f);
                e.target.value = '';
              }}
            />

            {/* Mode Switcher Pills */}
            <ul className="nav nav-pills nav-fill gap-2 mb-3 mode-pills">
              <li className="nav-item">
                <button
                  type="button"
                  className={`nav-link d-inline-flex align-items-center justify-content-center gap-2 ${
                    acquireTab === 'upload' ? 'active' : ''
                  }`}
                  onClick={() => {
                    stopCamera();
                    setAcquireTab('upload');
                  }}
                >
                  <BsCloudArrowUpFill />
                  <span>Upload Image</span>
                </button>
              </li>
              <li className="nav-item">
                <button
                  type="button"
                  className={`nav-link d-inline-flex align-items-center justify-content-center gap-2 ${
                    acquireTab === 'camera' ? 'active' : ''
                  }`}
                  onClick={() => {
                    setAcquireTab('camera');
                    if (!cameraOpen) startCamera();
                  }}
                >
                  <BsCameraVideoFill />
                  <span>Webcam</span>
                </button>
              </li>
              <li className="nav-item">
                <button
                  type="button"
                  className={`nav-link d-inline-flex align-items-center justify-content-center gap-2 ${
                    acquireTab === 'baumer' ? 'active' : ''
                  }`}
                  onClick={() => {
                    stopCamera();
                    setAcquireTab('baumer');
                    refreshBaumerStatus();
                  }}
                >
                  <BsBullseye />
                  <span>Baumer Cam</span>
                </button>
              </li>
            </ul>

            {acquireTab === 'baumer' ? (
              <div>
                {baumerStatus.connected ? (
                  <>
                    <div className="camera-viewport mb-3">
                      {baumerFrameUrl ? (
                        <img
                          src={baumerFrameUrl}
                          alt="Baumer VCXU-32C Live"
                          style={{ width: '100%', maxHeight: 300, objectFit: 'contain', display: 'block', background: '#000' }}
                        />
                      ) : (
                        <div className="p-5 text-center text-slate-muted small">
                          Waiting for Baumer frame...
                        </div>
                      )}
                      <div className="camera-reticle-overlay">
                        <div className="reticle-ring" />
                      </div>
                      <div className="camera-track-badge">
                        BAUMER VCXU-32C CONNECTED
                      </div>
                    </div>

                    <div className="jlr-subcard p-2 px-3 mb-3 small">
                      <div className="d-flex justify-content-between align-items-center mb-2">
                        <span className="fw-semibold text-white">Camera Exposure Mode</span>
                        <button
                          type="button"
                          className={`btn btn-sm py-0 px-2 ${
                            baumerManualOverride ? 'btn-warning text-dark' : 'btn-outline-success'
                          }`}
                          onClick={() => setBaumerManualOverride((v) => !v)}
                        >
                          {baumerManualOverride ? 'Manual Override ON' : 'Natural (Locked)'}
                        </button>
                      </div>
                      <div className="d-flex justify-content-between text-slate-muted mb-1">
                        <span>Exposure (&micro;s)</span>
                        <strong className="text-white">
                          {Math.round(baumerStatus.exposure ?? 100000)}
                        </strong>
                      </div>
                      <input
                        type="range"
                        className="form-range mb-2"
                        min="5000"
                        max="250000"
                        step="2500"
                        disabled={!baumerManualOverride}
                        value={baumerStatus.exposure ?? 100000}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setBaumerStatus((p) => ({ ...p, exposure: val }));
                          updateBaumerSettingDebounced({ exposure: val });
                        }}
                      />
                      <div className="d-flex justify-content-between text-slate-muted mb-1">
                        <span>Gain</span>
                        <strong className="text-white">
                          {Number(baumerStatus.gain ?? 0).toFixed(1)}
                        </strong>
                      </div>
                      <input
                        type="range"
                        className="form-range mb-1"
                        min="0"
                        max="20"
                        step="0.5"
                        disabled={!baumerManualOverride}
                        value={baumerStatus.gain ?? 0}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setBaumerStatus((p) => ({ ...p, gain: val }));
                          updateBaumerSettingDebounced({ gain: val });
                        }}
                      />
                      <div className="text-slate-muted" style={{ fontSize: '0.70rem' }}>
                        {baumerManualOverride
                          ? 'Manual sliders active — adjust carefully to avoid white blowout.'
                          : 'Natural camera exposure is preserved on connect & capture.'}
                      </div>
                    </div>

                    <div className="d-grid gap-2">
                      <button
                        type="button"
                        className="btn btn-success fw-semibold py-2 d-inline-flex align-items-center justify-content-center gap-2"
                        disabled={loading}
                        onClick={captureAndInspectBaumer}
                      >
                        <BsCameraFill />
                        <span>Capture &amp; Inspect (Baumer)</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-outline-danger d-inline-flex align-items-center justify-content-center gap-1"
                        disabled={baumerBusy}
                        onClick={disconnectBaumer}
                      >
                        <BsCameraVideoOffFill />
                        <span>Disconnect Baumer</span>
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="jlr-subcard p-4 text-center">
                    <BsBullseye className="fs-1 text-info mb-2" />
                    <h3 className="h6 fw-bold text-white mb-1">Baumer VCXU-32C Camera</h3>
                    <p className="small text-slate-muted mb-3">
                      Close Baumer Camera Explorer first, then click Connect to capture natural live BGR8 frames (exposure is left untouched).
                    </p>
                    <button
                      type="button"
                      className="btn btn-primary fw-semibold px-4 d-inline-flex align-items-center gap-2"
                      disabled={baumerBusy}
                      onClick={connectBaumer}
                    >
                      <BsBullseye />
                      <span>{baumerBusy ? 'Connecting...' : 'Connect Baumer Camera'}</span>
                    </button>
                  </div>
                )}
              </div>
            ) : acquireTab === 'upload' ? (
              <>
                <div
                  className={`upload-dropzone mb-3 ${dragActive ? 'drag-active' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragActive(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) uploadAndInspect(f);
                  }}
                >
                  <div className="dropzone-icon-ring">
                    <BsCloudArrowUpFill />
                  </div>
                  <h3 className="h6 fw-bold text-white mb-1">
                    Drag &amp; drop part image here
                  </h3>
                  <p className="small text-slate-muted mb-2">
                    or click to browse from computer or mobile gallery
                  </p>
                  <div className="d-flex flex-wrap justify-content-center gap-1">
                    <span className="badge bg-dark border border-secondary text-light">
                      Mobile 4K/12MP
                    </span>
                    <span className="badge bg-dark border border-secondary text-light">
                      Webcam JPG/PNG
                    </span>
                    <span className="badge bg-dark border border-secondary text-light">
                      Industrial BMP
                    </span>
                  </div>
                </div>

                <div className="d-grid gap-2">
                  <button
                    type="button"
                    className="btn btn-primary fw-semibold py-2 d-inline-flex align-items-center justify-content-center gap-2"
                    disabled={loading}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <BsImage />
                    <span>Browse &amp; Inspect Image</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-outline-light btn-sm py-2 d-inline-flex align-items-center justify-content-center gap-2"
                    disabled={loading}
                    onClick={() => mobileSnapInputRef.current?.click()}
                  >
                    <BsCameraFill className="text-success" />
                    <span>Quick Mobile Camera Snap</span>
                  </button>
                </div>
              </>
            ) : (
              <div>
                {videoDevices.length > 1 && (
                  <div className="mb-2">
                    <select
                      className="form-select form-select-sm voice-select w-100"
                      value={selectedDeviceId}
                      onChange={(e) => {
                        setSelectedDeviceId(e.target.value);
                        startCamera(e.target.value);
                      }}
                    >
                      {videoDevices.map((d, i) => (
                        <option key={d.deviceId || i} value={d.deviceId}>
                          {d.label || `Camera ${i + 1}`}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {cameraOpen ? (
                  <>
                    <div className="camera-viewport mb-3">
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className={mirrorCam ? 'mirrored' : ''}
                      />
                      <div className="camera-reticle-overlay">
                        <div className="reticle-ring" />
                      </div>
                      <canvas ref={trackCanvasRef} className="camera-track-canvas" />
                      <div className="camera-track-badge">
                        {liveHoleInfo?.hole?.detected
                          ? `SCANNING HOLE: ${
                              liveHoleInfo.hole.hole_ok ? 'BORE OK' : 'BURR / NG'
                            } (${liveHoleInfo.inference_ms}ms)`
                          : 'SCANNING FOR HOLE...'}
                      </div>
                    </div>

                    <div className="d-grid gap-2">
                      <button
                        type="button"
                        className="btn btn-success fw-semibold py-2 d-inline-flex align-items-center justify-content-center gap-2"
                        disabled={loading}
                        onClick={captureFromCamera}
                      >
                        <BsCameraFill />
                        <span>Capture &amp; Inspect Now</span>
                      </button>

                      <div className="d-flex gap-2">
                        <button
                          type="button"
                          className="btn btn-sm btn-outline-secondary text-light flex-fill d-inline-flex align-items-center justify-content-center gap-1"
                          onClick={() => setMirrorCam((m) => !m)}
                        >
                          <BsSymmetryVertical />
                          <span>{mirrorCam ? 'Unmirror' : 'Mirror View'}</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-outline-danger flex-fill d-inline-flex align-items-center justify-content-center gap-1"
                          onClick={stopCamera}
                        >
                          <BsCameraVideoOffFill />
                          <span>Stop Camera</span>
                        </button>
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="jlr-subcard p-4 text-center">
                    <BsCameraVideoFill className="fs-1 text-info mb-2" />
                    <p className="small text-slate-muted mb-3">
                      Connect a USB webcam, industrial UVC camera, or mobile camera to capture live frames.
                    </p>
                    <button
                      type="button"
                      className="btn btn-success fw-semibold px-4 d-inline-flex align-items-center gap-2"
                      onClick={() => startCamera()}
                    >
                      <BsCameraVideoFill />
                      <span>Start Live Camera</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 2-Stage Decision Logic & Lighting Guide Card */}
          <div className="jlr-card p-3 p-md-4 mb-3">
            <h3 className="h6 fw-bold text-white d-flex align-items-center gap-2 mb-3">
              <BsSliders className="text-success" />
              <span>Automated Quality Rules</span>
            </h3>
            <div className="d-flex flex-column gap-2 small">
              <div className="jlr-subcard p-2 px-3 d-flex align-items-start gap-2">
                <BsCheckCircleFill className="text-success mt-1 flex-shrink-0" />
                <div>
                  <strong className="text-white">1. Bore &amp; Burr Metrology:</strong>
                  <div className="text-slate-muted">
                    Rim roughness &le; <code>1.11%</code> &amp; inward burr &le;{' '}
                    <code>4.82%</code> of bore diameter.
                  </div>
                </div>
              </div>
              <div className="jlr-subcard p-2 px-3 d-flex align-items-start gap-2">
                <BsPatchCheckFill className="text-warning mt-1 flex-shrink-0" />
                <div>
                  <strong className="text-white">2. Green &ldquo;ACPPL OK&rdquo; Sticker:</strong>
                  <div className="text-slate-muted">
                    Tight HSV green detection + PyTorch CNN verification at any 360&deg; angle.
                  </div>
                </div>
              </div>
              <div className="jlr-subcard p-2 px-3 d-flex align-items-start gap-2">
                <BsInfoCircleFill className="text-info mt-1 flex-shrink-0" />
                <div className="text-slate-muted">
                  <strong className="text-light">Mobile / Webcam Tip:</strong> Place a plain white sheet (or clean contrasting surface) behind the bracket so the through-hole edge is clearly visible.
                </div>
              </div>
            </div>
          </div>

          {/* Recent Session Inspections (Only populated during live user session) */}
          {history.length > 0 && (
            <div className="jlr-card p-3 p-md-4">
              <div className="d-flex align-items-center justify-content-between mb-2">
                <h3 className="h6 mb-0 fw-bold text-white d-flex align-items-center gap-2">
                  <BsClockHistory className="text-info" />
                  <span>Recent Session Log</span>
                </h3>
                <span className="badge bg-dark border border-secondary">
                  {history.length}
                </span>
              </div>
              <div className="d-flex flex-column gap-2 mt-2" style={{ maxHeight: 260, overflowY: 'auto' }}>
                {history.map((item) => {
                  const isOk = item.data.status === 'OK';
                  const isSticker = item.data.predicted_class === 'okstickermissing';
                  return (
                    <div
                      key={item.id}
                      className={`history-item d-flex align-items-center justify-content-between gap-2 ${
                        result === item.data ? 'active' : ''
                      }`}
                      onClick={() => {
                        setResult(item.data);
                        setViewMode('overlay');
                      }}
                    >
                      <div className="text-truncate">
                        <div className="small fw-semibold text-white text-truncate">
                          {item.data.filename}
                        </div>
                        <div className="text-slate-muted" style={{ fontSize: '0.73rem' }}>
                          {item.timestamp} &bull; {item.data.inference_ms} ms
                        </div>
                      </div>
                      <span
                        className={`badge rounded-pill ${
                          isOk
                            ? 'bg-success'
                            : isSticker
                            ? 'bg-warning text-dark'
                            : 'bg-danger'
                        }`}
                      >
                        {isOk ? 'OK' : isSticker ? 'NO STICKER' : 'BURR / NG'}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: Verdict Banner + Visual Stage + Tolerance Gauges */}
        <div className="col-12 col-lg-8">
          {result ? (
            <>
              {/* Executive Verdict Card */}
              <div
                className={`verdict-card verdict-${result.predicted_class} mb-3 d-flex flex-wrap align-items-center justify-content-between gap-3`}
              >
                <div className="d-flex align-items-center gap-3">
                  <div className="verdict-icon-box">
                    {result.status === 'OK' ? (
                      <BsCheckCircleFill />
                    ) : result.predicted_class === 'okstickermissing' ? (
                      <BsExclamationTriangleFill />
                    ) : (
                      <BsXCircleFill />
                    )}
                  </div>
                  <div>
                    <h2 className="verdict-title">
                      {loading ? 'ANALYZING PART...' : verdictHeadline}
                    </h2>
                    <p className="mb-0 small text-light opacity-90 mt-1">
                      {result.reason}
                    </p>
                  </div>
                </div>

                <div className="d-flex flex-wrap align-items-center gap-2">
                  <button
                    type="button"
                    className="btn btn-sm btn-light fw-semibold d-inline-flex align-items-center gap-1"
                    onClick={() => announceText(buildFallbackSpeech(result), true)}
                    title="Replay Female Voice Verdict"
                  >
                    <BsVolumeUpFill className="text-primary" />
                    <span>Replay Voice</span>
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm btn-outline-light d-inline-flex align-items-center gap-1"
                    onClick={downloadAnnotatedReport}
                    title="Download Annotated Inspection JPG"
                  >
                    <BsDownload />
                    <span>Save Report</span>
                  </button>
                </div>
              </div>

              {/* Over-exposure Warning Banner (Read-only diagnostic; never alters camera/image) */}
              {result.exposure_warning && (
                <div
                  className="alert alert-warning d-flex align-items-center gap-2 py-2 px-3 mb-3 rounded-3 small fw-semibold"
                  role="alert"
                >
                  <BsExclamationTriangleFill className="flex-shrink-0" />
                  <span>{result.exposure_warning}</span>
                </div>
              )}

              {/* Multi-View Visual Stage */}
              <div className="stage-container mb-3">
                <div className="stage-header d-flex flex-wrap align-items-center justify-content-between gap-2">
                  <div className="d-flex align-items-center gap-2 flex-wrap small">
                    <span className="fw-semibold text-white">{result.filename}</span>
                    {result.input_resolution && (
                      <span className="badge bg-dark border border-secondary text-slate-muted">
                        {result.input_resolution[0]}&times;{result.input_resolution[1]} px
                      </span>
                    )}
                    <span className="badge bg-dark border border-secondary text-info">
                      {result.inference_ms} ms
                    </span>
                  </div>

                  <div className="btn-group btn-group-sm" role="group">
                    <button
                      type="button"
                      className={`btn ${
                        viewMode === 'overlay' ? 'btn-primary' : 'btn-outline-secondary text-light'
                      } d-inline-flex align-items-center gap-1`}
                      onClick={() => setViewMode('overlay')}
                    >
                      <BsEyeFill /> Overlay
                    </button>
                    <button
                      type="button"
                      className={`btn ${
                        viewMode === 'original' ? 'btn-primary' : 'btn-outline-secondary text-light'
                      } d-inline-flex align-items-center gap-1`}
                      onClick={() => setViewMode('original')}
                    >
                      <BsImage /> Original
                    </button>
                    <button
                      type="button"
                      className={`btn ${
                        viewMode === 'split' ? 'btn-primary' : 'btn-outline-secondary text-light'
                      } d-inline-flex align-items-center gap-1`}
                      onClick={() => setViewMode('split')}
                    >
                      <BsLayoutSplit /> Split
                    </button>
                    <button
                      type="button"
                      className="btn btn-outline-secondary text-light d-inline-flex align-items-center gap-1"
                      onClick={() =>
                        setLightboxImg(
                          viewMode === 'original'
                            ? result.original_data_url
                            : result.overlay_data_url
                        )
                      }
                      title="Expand Fullscreen"
                    >
                      <BsArrowsFullscreen />
                    </button>
                  </div>
                </div>

                <div className="stage-body">
                  {viewMode === 'split' ? (
                    <div className="row g-3 w-100">
                      <div className="col-12 col-md-6 text-center">
                        <div className="small text-slate-muted mb-1 fw-semibold">
                          Original Frame
                        </div>
                        <img
                          src={result.original_data_url}
                          alt="Original part"
                          className="split-img"
                          onClick={() => setLightboxImg(result.original_data_url)}
                        />
                      </div>
                      <div className="col-12 col-md-6 text-center">
                        <div className="small text-info mb-1 fw-semibold">
                          Inspected Metrology Overlay
                        </div>
                        <img
                          src={result.overlay_data_url}
                          alt="Inspected overlay"
                          className="split-img"
                          onClick={() => setLightboxImg(result.overlay_data_url)}
                        />
                      </div>
                    </div>
                  ) : (
                    <img
                      src={
                        viewMode === 'original'
                          ? result.original_data_url
                          : result.overlay_data_url
                      }
                      alt={result.filename}
                      className="stage-img"
                      onClick={() =>
                        setLightboxImg(
                          viewMode === 'original'
                            ? result.original_data_url
                            : result.overlay_data_url
                        )
                      }
                    />
                  )}
                </div>
              </div>

              {/* Stage 1 & Stage 2 Detailed Metrology Cards */}
              <div className="row g-3">
                {/* Stage 1: Bore & Burr Card */}
                <div className="col-12 col-xl-7">
                  <div className="jlr-card p-3 p-md-4 h-100">
                    <div className="d-flex align-items-center justify-content-between mb-3">
                      <h3 className="h6 mb-0 fw-bold text-white">
                        Stage 1 — Bore Gauge &amp; Burr Metrology
                      </h3>
                      <span
                        className={`badge rounded-pill px-3 py-2 ${
                          result.hole.detected && result.hole.hole_ok
                            ? 'bg-success'
                            : 'bg-danger'
                        }`}
                      >
                        {result.hole.detected && result.hole.hole_ok
                          ? 'BORE PASS'
                          : !result.hole.detected
                          ? 'HOLE NOT FOUND'
                          : 'BURR / UNDERSIZE'}
                      </span>
                    </div>

                    <div className="row g-3 align-items-center">
                      {result.bore_zoom_data_url && (
                        <div className="col-12 col-sm-5 text-center">
                          <img
                            src={result.bore_zoom_data_url}
                            alt="2x Bore Zoom"
                            className="bore-zoom-frame"
                            onClick={() => setLightboxImg(result.bore_zoom_data_url)}
                          />
                          <div className="small text-slate-muted mt-1">
                            2&times; Bore Rim Zoom (Click to enlarge)
                          </div>
                        </div>
                      )}

                      <div className={result.bore_zoom_data_url ? 'col-12 col-sm-7' : 'col-12'}>
                        {/* Rim Roughness Tolerance Gauge */}
                        <div className="mb-3">
                          <div className="d-flex justify-content-between small mb-1">
                            <span className="text-slate-muted">
                              Rim Roughness (Limit &le; {MAX_ROUGHNESS_PCT.toFixed(2)}%)
                            </span>
                            <strong
                              className={
                                roughnessPct <= MAX_ROUGHNESS_PCT
                                  ? 'text-success'
                                  : 'text-danger'
                              }
                            >
                              {roughnessPct.toFixed(2)}%
                            </strong>
                          </div>
                          <div className="progress jlr-progress">
                            <div
                              className={`progress-bar ${
                                roughnessPct <= MAX_ROUGHNESS_PCT
                                  ? 'bg-success'
                                  : 'bg-danger'
                              }`}
                              style={{ width: `${roughnessBarWidth}%` }}
                            />
                          </div>
                        </div>

                        {/* Inward Burr Depth Tolerance Gauge */}
                        <div className="mb-3">
                          <div className="d-flex justify-content-between small mb-1">
                            <span className="text-slate-muted">
                              Inward Burr Depth P99 (Limit &le; {MAX_BURR_PCT.toFixed(2)}%)
                            </span>
                            <strong
                              className={
                                burrPct <= MAX_BURR_PCT ? 'text-success' : 'text-danger'
                              }
                            >
                              {burrPct.toFixed(2)}%
                            </strong>
                          </div>
                          <div className="progress jlr-progress">
                            <div
                              className={`progress-bar ${
                                burrPct <= MAX_BURR_PCT ? 'bg-success' : 'bg-danger'
                              }`}
                              style={{ width: `${burrBarWidth}%` }}
                            />
                          </div>
                        </div>

                        <div className="row g-2 text-center">
                          <div className="col-4">
                            <div className="jlr-subcard p-2">
                              <div className="text-slate-muted" style={{ fontSize: '0.7rem' }}>
                                Peak Burr
                              </div>
                              <div className="fw-bold small text-white">
                                {Number(result.hole.max_burr_pct ?? 0).toFixed(2)}%
                              </div>
                            </div>
                          </div>
                          <div className="col-4">
                            <div className="jlr-subcard p-2">
                              <div className="text-slate-muted" style={{ fontSize: '0.7rem' }}>
                                GO-Pin Ratio
                              </div>
                              <div className="fw-bold small text-white">
                                {result.hole.pin_to_minor_ratio}
                              </div>
                            </div>
                          </div>
                          <div className="col-4">
                            <div className="jlr-subcard p-2">
                              <div className="text-slate-muted" style={{ fontSize: '0.7rem' }}>
                                Solidity
                              </div>
                              <div className="fw-bold small text-white">
                                {result.hole.solidity}
                              </div>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Stage 2: Green OK Sticker Card */}
                <div className="col-12 col-xl-5">
                  <div className="jlr-card p-3 p-md-4 h-100 d-flex flex-column justify-content-between">
                    <div>
                      <div className="d-flex align-items-center justify-content-between mb-3">
                        <h3 className="h6 mb-0 fw-bold text-white">
                          Stage 2 — &ldquo;ACPPL OK&rdquo; Sticker
                        </h3>
                        <span
                          className={`badge rounded-pill px-3 py-2 ${
                            result.sticker.sticker_ok
                              ? 'bg-success'
                              : 'bg-warning text-dark'
                          }`}
                        >
                          {result.sticker.sticker_ok ? 'STICKER PRESENT' : 'STICKER MISSING'}
                        </span>
                      </div>

                      <div className="mb-3">
                        <div className="d-flex justify-content-between small mb-1">
                          <span className="text-slate-muted">
                            Sticker / Bore Area Ratio (Min &ge; {MIN_STICKER_RATIO}&times;)
                          </span>
                          <strong
                            className={
                              result.sticker.sticker_ok ? 'text-success' : 'text-warning'
                            }
                          >
                            {stickerRatio > 0 ? `${stickerRatio.toFixed(2)}×` : '0.00×'}
                          </strong>
                        </div>
                        <div className="progress jlr-progress">
                          <div
                            className={`progress-bar ${
                              result.sticker.sticker_ok ? 'bg-success' : 'bg-warning'
                            }`}
                            style={{ width: `${stickerBarWidth}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    <div className="row g-2">
                      <div className="col-6">
                        <div className="jlr-subcard p-2 px-3">
                          <div className="text-slate-muted" style={{ fontSize: '0.72rem' }}>
                            Sticker Color &amp; CNN
                          </div>
                          <div className="fw-bold small text-white">
                            {result.sticker.sticker_ok
                              ? `${result.sticker.color_name || 'Verified'} (${Math.round(
                                  (result.sticker.ocr_confidence ?? 1) * 100
                                )}%)`
                              : 'Not Detected'}
                          </div>
                        </div>
                      </div>
                      <div className="col-6">
                        <div className="jlr-subcard p-2 px-3">
                          <div className="text-slate-muted" style={{ fontSize: '0.72rem' }}>
                            Aspect Ratio
                          </div>
                          <div className="fw-bold small text-white">
                            {result.sticker.detected ? result.sticker.aspect_ratio : '—'}
                          </div>
                        </div>
                      </div>
                      <div className="col-6">
                        <div className="jlr-subcard p-2 px-3">
                          <div className="text-slate-muted" style={{ fontSize: '0.72rem' }}>
                            Shape Solidity
                          </div>
                          <div className="fw-bold small text-white">
                            {result.sticker.detected ? result.sticker.solidity : '—'}
                          </div>
                        </div>
                      </div>
                      <div className="col-6">
                        <div className="jlr-subcard p-2 px-3">
                          <div className="text-slate-muted" style={{ fontSize: '0.72rem' }}>
                            Hole Sensor Mode
                          </div>
                          <div className="fw-bold small text-info text-truncate">
                            {result.hole.segmentation_mode || 'auto'}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </>
          ) : (
            /* Clean Production Empty State (Zero Dataset References) */
            <div className="jlr-card hero-empty">
              <div className="hero-orb">
                <BsShieldCheck />
              </div>
              <h2 className="h4 fw-bold text-white mb-2">
                Ready for Live Part Inspection
              </h2>
              <p className="text-slate-muted mb-4" style={{ maxWidth: 520 }}>
                Upload any bracket photograph (mobile camera, USB webcam, or industrial imaging station) or open the live camera viewfinder to verify bore tolerances and quality sticker presence with instant female voice feedback.
              </p>

              <div className="d-flex flex-wrap justify-content-center gap-3 mb-4">
                <button
                  type="button"
                  className="btn btn-primary px-4 py-2 fw-semibold d-inline-flex align-items-center gap-2"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <BsCloudArrowUpFill />
                  <span>Upload Part Image</span>
                </button>
                <button
                  type="button"
                  className="btn btn-success px-4 py-2 fw-semibold d-inline-flex align-items-center gap-2"
                  onClick={() => {
                    setAcquireTab('camera');
                    startCamera();
                  }}
                >
                  <BsCameraVideoFill />
                  <span>Open Live Camera</span>
                </button>
              </div>

              <div className="row g-3 w-100" style={{ maxWidth: 680 }}>
                <div className="col-12 col-md-4">
                  <div className="jlr-subcard p-3 h-100">
                    <BsBullseye className="text-info fs-4 mb-2" />
                    <div className="small fw-bold text-white">Scale-Invariant</div>
                    <div className="text-slate-muted" style={{ fontSize: '0.76rem' }}>
                      Auto-normalizes 480p webcams up to 12MP phone photos
                    </div>
                  </div>
                </div>
                <div className="col-12 col-md-4">
                  <div className="jlr-subcard p-3 h-100">
                    <BsPatchCheckFill className="text-success fs-4 mb-2" />
                    <div className="small fw-bold text-white">2-Stage Verdict</div>
                    <div className="text-slate-muted" style={{ fontSize: '0.76rem' }}>
                      Distinguishes burr defects from missing green stickers
                    </div>
                  </div>
                </div>
                <div className="col-12 col-md-4">
                  <div className="jlr-subcard p-3 h-100">
                    <BsSoundwave className="text-warning fs-4 mb-2" />
                    <div className="small fw-bold text-white">HD Female Voice</div>
                    <div className="text-slate-muted" style={{ fontSize: '0.76rem' }}>
                      Instant neural female voice verdict announcements
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Fullscreen Lightbox Modal */}
      {lightboxImg && (
        <div
          className="lightbox-backdrop"
          onClick={() => setLightboxImg(null)}
          role="dialog"
          aria-modal="true"
        >
          <div className="mb-3 d-flex align-items-center gap-3">
            <span className="text-light small fw-semibold">
              Fullscreen Metrology View (Click anywhere or press ESC to close)
            </span>
            <button
              type="button"
              className="btn btn-sm btn-outline-light d-inline-flex align-items-center gap-1"
              onClick={() => setLightboxImg(null)}
            >
              <BsXLg /> Close
            </button>
          </div>
          <img
            src={lightboxImg}
            alt="Fullscreen inspection"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}
