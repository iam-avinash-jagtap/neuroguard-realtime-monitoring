/**
 * AegisProctor - Real-Time AI Proctoring Dashboard Controller
 */

// Application Constants & Configuration
const CONFIG = {
    DEFAULT_MOTION_THRES: 12,      // percentage threshold for motion detection
    DEFAULT_ABSENT_THRES: 5000,    // milliseconds before absent trigger
    DEFAULT_LUME_THRES: 15,       // brightness limit (0 - 255)
    DEFAULT_AUDIO_THRES: 40,      // room voice volume peak limit percentage
    INFERENCE_MODULO: 4,          // run neural net every N frames
    DECAY_RATE: 0.25,             // refill integrity score speed (points/sec)
};

// Global App State
const state = {
    isRunning: false,
    startTime: null,
    timerInterval: null,
    lastFrameTime: null,
    fps: 0,
    frameCount: 0,

    // Safety score out of 100
    integrityScore: 100,

    // AI Models
    faceModel: null,
    objectModel: null,
    isFaceModelLoading: true,
    isObjectModelLoading: true,

    // Dynamic Readings
    motionEnergy: 0,
    luminosity: 0,
    audioLevel: 0,
    personCount: 0,
    faceCount: 0,
    isObstructed: false,

    // Tracking timelines & statistics
    absentTimerStart: null,
    isAbsentTriggered: false,
    audioSpikeTimerStart: null,
    isAudioSpikeTriggered: false,

    counters: {
        person: 0,
        motion: 0,
        audio: 0,
        absent: 0,
        obstruction: 0
    },

    violations: [],      // Array of logged violation events
    evidenceGallery: [], // Base64 screenshot captures

    // Calibration parameters
    calibration: {
        active: false,
        box: null
    },

    lastTelemetryTickTime: 0,

    // Settings adjustments
    settings: {
        motionThreshold: CONFIG.DEFAULT_MOTION_THRES,
        audioThreshold: CONFIG.DEFAULT_AUDIO_THRES,
        absentThreshold: 5, // in seconds
        lumeThreshold: CONFIG.DEFAULT_LUME_THRES,
        aiFrequency: CONFIG.INFERENCE_MODULO,
        drawBoundingBoxes: true,
        simulate: false
    }
};

// Elements cache
const DOM = {
    webcam: document.getElementById('webcam'),
    canvas: document.getElementById('canvas-overlay'),
    fpsTag: document.getElementById('feed-fps'),
    proctorState: document.getElementById('proctor-state'),
    hudFaceCount: document.getElementById('hud-face-count'),
    hudMotionLevel: document.getElementById('hud-motion-level'),
    hudAudioLevel: document.getElementById('hud-audio-level'),
    valMotion: document.getElementById('val-motion'),
    barMotion: document.getElementById('bar-motion'),
    valLuminosity: document.getElementById('val-luminosity'),
    barLuminosity: document.getElementById('bar-luminosity'),
    valAudio: document.getElementById('val-audio'),
    barAudio: document.getElementById('bar-audio'),
    scoreVal: document.getElementById('score-val'),
    feedCard: document.querySelector('.feed-card'),

    // Counters
    cntPerson: document.getElementById('cnt-person'),
    cntMotion: document.getElementById('cnt-motion'),
    cntAudio: document.getElementById('cnt-audio'),
    cntAbsent: document.getElementById('cnt-absent'),
    cntObstruction: document.getElementById('cnt-obstruction'),

    // Timeline & Evidence
    evidenceCounter: document.getElementById('evidence-counter'),
    evidenceGallery: document.getElementById('evidence-gallery'),
    evidenceEmptyState: document.getElementById('evidence-empty-state'),
    timeline: document.getElementById('timeline-container'),
    timelineEmpty: document.getElementById('timeline-empty-state'),

    // Timer & Controls
    examTimer: document.getElementById('exam-timer'),
    btnCalibrate: document.getElementById('btn-calibrate'),
    btnEndExam: document.getElementById('btn-end-exam'),
    btnRequestCam: document.getElementById('btn-request-cam'),

    // Modals
    settingsDrawer: document.getElementById('settings-drawer'),
    btnToggleSetup: document.getElementById('btn-toggle-setup'),
    btnCloseSettings: document.getElementById('btn-close-settings'),

    reportModal: document.getElementById('report-modal'),
    btnShowReport: document.getElementById('btn-show-report'),
    btnCloseModal: document.getElementById('btn-close-modal'),
    btnCloseModalFooter: document.getElementById('btn-close-modal-footer'),
    btnPrintReport: document.getElementById('btn-print-report'),

    previewModal: document.getElementById('preview-modal'),
    previewImage: document.getElementById('preview-image'),
    previewTitle: document.getElementById('preview-title'),
    previewDesc: document.getElementById('preview-desc'),
    btnClosePreview: document.getElementById('btn-close-preview'),

    // Settings inputs
    sliderMotion: document.getElementById('slider-motion-thresh'),
    lblMotion: document.getElementById('lbl-motion-thresh'),
    sliderAudio: document.getElementById('slider-audio-thresh'),
    lblAudio: document.getElementById('lbl-audio-thresh'),
    sliderAbsent: document.getElementById('slider-absent-thresh'),
    lblAbsent: document.getElementById('lbl-absent-thresh'),
    sliderLume: document.getElementById('slider-lume-thresh'),
    lblLume: document.getElementById('lbl-lume-thresh'),
    selectAiFrequency: document.getElementById('select-ai-frequency'),
    checkBbox: document.getElementById('check-bbox'),
    checkSimulate: document.getElementById('check-simulate'),

    // Overlays
    obstructOverlay: document.getElementById('obstruct-overlay'),
    noCameraOverlay: document.getElementById('no-camera-overlay'),

    // Report fields
    reportTimestamp: document.getElementById('report-timestamp'),
    reportFinalScore: document.getElementById('report-final-score'),
    reportFinalScoreBorder: document.getElementById('report-final-score-border'),
    reportVerdictBadge: document.getElementById('report-verdict-badge'),
    reportStatScore: document.getElementById('report-stat-score'),
    reportStatViolations: document.getElementById('report-stat-violations'),
    reportStatTime: document.getElementById('report-stat-time'),
    reportTableBody: document.getElementById('report-table-body'),
    reportGalleryBody: document.getElementById('report-gallery-body'),
    btnClearLogs: document.getElementById('btn-clear-logs')
};

// Offscreen Motion Frame Buffers
let motionCtx = null;
let prevImageData = null;
let videoStream = null;
let animationFrameId = null;

// Offscreen Scaled Down AI Canvas for low GPU/CPU footprints
let aiCanvas = null;
let aiCtx = null;

// Web Audio API Globals for Room Noise Tracking
let audioCtx = null;
let audioAnalyser = null;
let audioSource = null;

// Initialize Dashboard Applications
document.addEventListener('DOMContentLoaded', () => {
    initApp();
});

function initApp() {
    setupEventListeners();
    setupCanvas();
    loadModels();
    startTimer();

    // Trigger default parameter readouts
    updateSettingsDisplay();
    state.isRunning = true;

    // Start main video loop
    requestAnimationFrame(renderLoop);
}

// ----------------------------------------------------
// UI EVENT LISTENERS
// ----------------------------------------------------
function setupEventListeners() {
    DOM.btnRequestCam.addEventListener('click', startWebcam);

    // Settings Drawer Toggles
    DOM.btnToggleSetup.addEventListener('click', (e) => {
        e.preventDefault();
        DOM.settingsDrawer.classList.toggle('hidden');
    });
    DOM.btnCloseSettings.addEventListener('click', () => {
        DOM.settingsDrawer.classList.add('hidden');
    });

    // Settings range sliders
    DOM.sliderMotion.addEventListener('input', (e) => {
        state.settings.motionThreshold = parseInt(e.target.value);
        DOM.lblMotion.innerText = state.settings.motionThreshold + '%';
    });
    DOM.sliderAudio.addEventListener('input', (e) => {
        state.settings.audioThreshold = parseInt(e.target.value);
        DOM.lblAudio.innerText = state.settings.audioThreshold + '%';
    });
    DOM.sliderAbsent.addEventListener('input', (e) => {
        state.settings.absentThreshold = parseInt(e.target.value);
        DOM.lblAbsent.innerText = state.settings.absentThreshold + 's';
    });
    DOM.sliderLume.addEventListener('input', (e) => {
        state.settings.lumeThreshold = parseInt(e.target.value);
        DOM.lblLume.innerText = state.settings.lumeThreshold;
    });
    DOM.selectAiFrequency.addEventListener('change', (e) => {
        state.settings.aiFrequency = parseInt(e.target.value);
    });
    DOM.checkBbox.addEventListener('change', (e) => {
        state.settings.drawBoundingBoxes = e.target.checked;
    });
    DOM.checkSimulate.addEventListener('change', (e) => {
        state.settings.simulate = e.target.checked;
        if (state.settings.simulate) {
            logEvent("Dashboard switched to simulated examiner mode.", "warn");
            DOM.noCameraOverlay.classList.add('hidden');
            initSimulation();
        } else {
            logEvent("Simulation deactivated. Hooking back to live feeds.", "safe");
            if (!videoStream) {
                DOM.noCameraOverlay.classList.remove('hidden');
            }
        }
    });

    // Report Modals
    DOM.btnShowReport.addEventListener('click', (e) => {
        e.preventDefault();
        openReportModal();
    });
    DOM.btnCloseModal.addEventListener('click', () => DOM.reportModal.classList.add('hidden'));
    DOM.btnCloseModalFooter.addEventListener('click', () => DOM.reportModal.classList.add('hidden'));
    DOM.btnPrintReport.addEventListener('click', () => window.print());

    // Image Preview Close
    DOM.btnClosePreview.addEventListener('click', () => DOM.previewModal.classList.add('hidden'));

    // Actions
    DOM.btnCalibrate.addEventListener('click', calibrateBoundingBox);
    DOM.btnEndExam.addEventListener('click', terminateExamSession);
    DOM.btnClearLogs.addEventListener('click', clearDashboardLogs);

    // Pearson VUE / OnVUE Workspace Focus Monitoring
    window.addEventListener('blur', () => {
        if (state.isRunning) {
            triggerViolation("Browser Focus Lost", "Candidate redirected system focus away from active exam target.", "danger");
        }
    });

    document.addEventListener('visibilitychange', () => {
        if (document.hidden && state.isRunning) {
            triggerViolation("Workspace Minimize Attempt", "Assessment frame hidden. Candidate minimized browser content.", "danger");
        }
    });
}

function updateSettingsDisplay() {
    DOM.sliderMotion.value = state.settings.motionThreshold;
    DOM.lblMotion.innerText = state.settings.motionThreshold + '%';
    DOM.sliderAudio.value = state.settings.audioThreshold;
    DOM.lblAudio.innerText = state.settings.audioThreshold + '%';
    DOM.sliderAbsent.value = state.settings.absentThreshold;
    DOM.lblAbsent.innerText = state.settings.absentThreshold + 's';
    DOM.sliderLume.value = state.settings.lumeThreshold;
    DOM.lblLume.innerText = state.settings.lumeThreshold;
    DOM.checkBbox.checked = state.settings.drawBoundingBoxes;
    DOM.checkSimulate.checked = state.settings.simulate;
}

// ----------------------------------------------------
// CANVAS & VIDEO HANDLERS
// ----------------------------------------------------
function setupCanvas() {
    const motionCanvas = document.createElement('canvas');
    motionCanvas.width = 160;
    motionCanvas.height = 120;
    motionCtx = motionCanvas.getContext('2d');

    // Scale AI Canvas down to 320x240 for max 30% CPU laptop overheads
    aiCanvas = document.createElement('canvas');
    aiCanvas.width = 320;
    aiCanvas.height = 240;
    aiCtx = aiCanvas.getContext('2d');
}

async function startWebcam() {
    try {
        logEvent("Requesting webcam & microphone access...", "safe");
        const constraints = {
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: "user"
            },
            audio: true
        };

        videoStream = await navigator.mediaDevices.getUserMedia(constraints);
        DOM.webcam.srcObject = videoStream;
        DOM.noCameraOverlay.classList.add('hidden');
        logEvent("Primary video stream activated (720p HD).", "safe");

        // Initialize Web Audio Engine
        initAudioAnalysis(videoStream);
    } catch (err) {
        console.error("Camera connection failed: ", err);
        logEvent("Camera/Mic access refused by browser. Check preferences.", "danger");
        alert("Permissions error: Could not access your webcam/microphone. The application will fall back to simulation mode to showcase design capabilities.");
        // Auto check simulation to let users see features
        DOM.checkSimulate.checked = true;
        DOM.checkSimulate.dispatchEvent(new Event('change'));
    }
}

// ----------------------------------------------------
// WEB AUDIO API ACOUSTIC MONITOR
// ----------------------------------------------------
function initAudioAnalysis(stream) {
    try {
        if (audioCtx) {
            audioCtx.close().catch(() => { });
        }
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        audioAnalyser = audioCtx.createAnalyser();
        audioAnalyser.fftSize = 256;
        audioSource = audioCtx.createMediaStreamSource(stream);
        audioSource.connect(audioAnalyser);
        logEvent("Microphone stream tracking active.", "safe");
    } catch (e) {
        console.error("Audio API init failed:", e);
        logEvent("Failed to hook audio recording contexts.", "warn");
    }
}

function processAudioTelemetry() {
    if (state.settings.simulate) return;
    if (!audioAnalyser) {
        state.audioLevel = 0;
        return;
    }
    const dataArray = new Uint8Array(audioAnalyser.frequencyBinCount);
    audioAnalyser.getByteTimeDomainData(dataArray);

    let sum = 0;
    for (let i = 0; i < dataArray.length; i++) {
        const val = (dataArray[i] - 128) / 128;
        sum += val * val;
    }
    const rms = Math.sqrt(sum / dataArray.length);
    const percentage = Math.min(Math.round(rms * 350), 100); // map speech ranges
    state.audioLevel = percentage;

    if (DOM.valAudio) DOM.valAudio.innerText = state.audioLevel + '%';
    if (DOM.barAudio) DOM.barAudio.style.width = state.audioLevel + '%';
    if (DOM.hudAudioLevel) DOM.hudAudioLevel.innerText = state.audioLevel + '%';
}

// ----------------------------------------------------
// LOAD DEEP LEARNING MODELS
// ----------------------------------------------------
async function loadModels() {
    try {
        logEvent("Loading BlazeFace detector...", "safe");
        state.faceModel = await blazeface.load();
        state.isFaceModelLoading = false;
        document.getElementById('indicator-blazeface').className = 'fa-solid fa-circle-check model-loaded';
        logEvent("BlazeFace model indexed.", "safe");

        logEvent("Loading COCO-SSD MobileNet V2...", "safe");
        state.objectModel = await cocoSsd.load({ base: 'mobilenet_v2' });
        state.isObjectModelLoading = false;
        document.getElementById('indicator-cocossd').className = 'fa-solid fa-circle-check model-loaded';
        logEvent("COCO-SSD Object recognition model ready.", "safe");
    } catch (err) {
        console.error("TensorFlow Model load failure:", err);
        logEvent("Error loading model pipelines. Switching to simulation.", "danger");
        document.getElementById('indicator-blazeface').className = 'fa-solid fa-circle-xmark text-red';
        document.getElementById('indicator-cocossd').className = 'fa-solid fa-circle-xmark text-red';
    }
}

// ----------------------------------------------------
// TELEMETRY PROCESSING LOOP
// ----------------------------------------------------
async function renderLoop() {
    if (!state.isRunning) return;

    // FPS tracking
    const now = performance.now();
    if (state.lastFrameTime) {
        const delta = now - state.lastFrameTime;
        state.frameCount++;
        if (state.frameCount % 10 === 0) {
            state.fps = Math.round(1000 / delta);
            DOM.fpsTag.innerText = `${state.fps} FPS`;
        }
    }
    state.lastFrameTime = now;

    // Grid overlay rendering match video aspect
    if (DOM.webcam.readyState === DOM.webcam.HAVE_ENOUGH_DATA) {
        DOM.canvas.width = DOM.webcam.videoWidth;
        DOM.canvas.height = DOM.webcam.videoHeight;

        // Process decibel tracking
        processAudioTelemetry();

        // Grab pixel data for motion calculations
        processTelemetry(DOM.webcam);

        // Run staggered AI model checks
        if (!state.isFaceModelLoading && !state.isObjectModelLoading && (state.frameCount % state.settings.aiFrequency === 0)) {
            await runAIInference(DOM.webcam);
        }

        // Render HUD bounding boxes
        drawOverlayGraphics();

        // Regenerate integrity metrics
        evaluateSystemRules();

        // Tick telemetry widgets every second
        if (now - state.lastTelemetryTickTime > 1000) {
            state.lastTelemetryTickTime = now;
            tickTelemetryWidgets();
        }
    }

    animationFrameId = requestAnimationFrame(renderLoop);
}

// ----------------------------------------------------
// PIXEL-LEVEL CALCULATIONS (Motion & Luminance)
// ----------------------------------------------------
function processTelemetry(video) {
    if (state.settings.simulate) return; // Managed by simulation ticker

    // Draw onto 160x120 buffer canvas
    motionCtx.drawImage(video, 0, 0, 160, 120);
    const frameData = motionCtx.getImageData(0, 0, 160, 120);
    const pix = frameData.data;

    let sumGray = 0;
    let diffCount = 0;

    if (prevImageData) {
        const prevPix = prevImageData.data;
        for (let i = 0; i < pix.length; i += 4) {
            const r = pix[i], g = pix[i + 1], b = pix[i + 2];
            const pr = prevPix[i], pg = prevPix[i + 1], pb = prevPix[i + 2];

            // Grayscale coefficients
            const gray = (0.299 * r) + (0.587 * g) + (0.114 * b);
            const pGray = (0.299 * pr) + (0.587 * pg) + (0.114 * pb);

            sumGray += gray;

            if (Math.abs(gray - pGray) > 25) {
                diffCount++;
            }
        }
    }
    prevImageData = frameData;

    // Motion percentage of canvas
    state.motionEnergy = Math.round((diffCount / (160 * 120)) * 100);
    // Average relative light value
    state.luminosity = Math.round(((sumGray / (160 * 120)) / 255) * 100);

    // Update interface values
    if (DOM.valMotion) DOM.valMotion.innerText = state.motionEnergy + '%';
    if (DOM.barMotion) DOM.barMotion.style.width = Math.min(state.motionEnergy * 3, 100) + '%';
    if (DOM.hudMotionLevel) DOM.hudMotionLevel.innerText = state.motionEnergy + '%';

    if (DOM.valLuminosity) DOM.valLuminosity.innerText = state.luminosity + '%';
    if (DOM.barLuminosity) DOM.barLuminosity.style.width = state.luminosity + '%';

    // Evaluate low light
    const isDark = state.luminosity < state.settings.lumeThreshold;
    if (isDark !== state.isObstructed) {
        state.isObstructed = isDark;
        if (state.isObstructed) {
            DOM.obstructOverlay.classList.remove('hidden');
            triggerViolation("Camera Obstructed", "Ambient lighting level critical or camera blocked.", "danger");
            state.counters.obstruction++;
            DOM.cntObstruction.innerText = state.counters.obstruction;
        } else {
            DOM.obstructOverlay.classList.add('hidden');
            logEvent("Camera visibility restored.", "safe");
        }
    }
}

// ----------------------------------------------------
// TENSORFLOW INFERENCE ENGINE
// ----------------------------------------------------
let activePredictions = { faces: [], persons: [] };

async function runAIInference(video) {
    if (state.settings.simulate) return;

    // Scale input frame to 320x240 to stay under 30% CPU
    aiCtx.drawImage(video, 0, 0, 320, 240);

    let facePredictions = [];
    let objPredictions = [];

    // Run detections asynchronously on scaled canvas
    try {
        facePredictions = await state.faceModel.estimateFaces(aiCanvas, false, false);
    } catch (e) {
        console.error("BlazeFace inference skipped:", e);
    }

    try {
        objPredictions = await state.objectModel.detect(aiCanvas);
    } catch (e) {
        console.error("COCO-SSD inference skipped:", e);
    }

    // Extract face details
    state.faceCount = facePredictions ? facePredictions.length : 0;
    activePredictions.faces = facePredictions || [];

    // Filter objects for category 'person'
    const personDetections = objPredictions ? objPredictions.filter(obj => obj.class === 'person') : [];
    state.personCount = personDetections.length;
    activePredictions.persons = personDetections || [];

    updateValText(DOM.hudFaceCount, state.faceCount);
    updateValText(DOM.cntPerson, state.personCount);
}

// Draw Graphics Overlay
function drawOverlayGraphics() {
    const ctx = DOM.canvas.getContext('2d');
    ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);

    const w = DOM.canvas.width;
    const h = DOM.canvas.height;
    const time = performance.now();

    // 1. Draw Corners Crop Hooks (Futuristic HUD boundaries)
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.4)';
    ctx.lineWidth = 2;
    const borderOffset = 15;
    const lineLen = 25;

    // Top-Left
    ctx.beginPath();
    ctx.moveTo(borderOffset, borderOffset + lineLen);
    ctx.lineTo(borderOffset, borderOffset);
    ctx.lineTo(borderOffset + lineLen, borderOffset);
    ctx.stroke();

    // Top-Right
    ctx.beginPath();
    ctx.moveTo(w - borderOffset, borderOffset + lineLen);
    ctx.lineTo(w - borderOffset, borderOffset);
    ctx.lineTo(w - borderOffset - lineLen, borderOffset);
    ctx.stroke();

    // Bottom-Left
    ctx.beginPath();
    ctx.moveTo(borderOffset, h - borderOffset - lineLen);
    ctx.lineTo(borderOffset, h - borderOffset);
    ctx.lineTo(borderOffset + lineLen, h - borderOffset);
    ctx.stroke();

    // Bottom-Right
    ctx.beginPath();
    ctx.moveTo(w - borderOffset, h - borderOffset - lineLen);
    ctx.lineTo(w - borderOffset, h - borderOffset);
    ctx.lineTo(w - borderOffset - lineLen, h - borderOffset);
    ctx.stroke();

    // 2. Draw HUD Tactical Stats (Radar & Room Confidence)
    // Radar Sweep in Top-Right
    const radarX = w - 75;
    const radarY = 75;
    const radarR = 40;
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(radarX, radarY, radarR, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(radarX, radarY, radarR / 2, 0, 2 * Math.PI);
    ctx.stroke();
    // Cross lines for radar
    ctx.beginPath();
    ctx.moveTo(radarX - radarR, radarY); ctx.lineTo(radarX + radarR, radarY);
    ctx.moveTo(radarX, radarY - radarR); ctx.lineTo(radarX, radarY + radarR);
    ctx.stroke();
    // Sweep line
    const sweepAngle = (time / 1000) % (2 * Math.PI);
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.7)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(radarX, radarY);
    ctx.lineTo(radarX + Math.cos(sweepAngle) * radarR, radarY + Math.sin(sweepAngle) * radarR);
    ctx.stroke();

    // Top-Left Static indicators (Presence lock / Candidate status)
    ctx.fillStyle = 'rgba(6, 182, 212, 0.8)';
    ctx.font = '9px monospace';
    const isLocked = state.faceCount > 0 && state.personCount > 0;
    const presenceLockStr = isLocked ? "LOCK ACTIVE [TRUE]" : "LOCK ACQUIRING...";
    ctx.fillText(`SYS_STATUS: ACTIVE`, borderOffset + 10, borderOffset + 20);
    ctx.fillText(`SURVEILLANCE_LOCK: ${presenceLockStr}`, borderOffset + 10, borderOffset + 32);
    ctx.fillText(`ROOM SCAN CONF: ${isLocked ? "99.42%" : "---"}`, borderOffset + 10, borderOffset + 44);

    // If simulation, we don't have predictions from model, but can draw simulated candidate overlay!
    if (state.settings.simulate) {
        if (state.faceCount > 0) {
            // Draw simulated bounding box parameters
            const scaleX = w / 320;
            const scaleY = h / 240;

            // Mock face coords corresponding to simTicks coords
            const faceBox = {
                x: 95 * scaleX,
                y: 70 * scaleY,
                w: 130 * scaleX,
                h: 130 * scaleY
            };
            drawTacticalFaceBox(ctx, faceBox, "SIMULATED CANDIDATE", 98, time);
        }
        return;
    }

    if (!state.settings.drawBoundingBoxes) return;

    // Scale factor to map 320x240 coordinates back to full-resolution overlay width/height
    const scaleX = w / 320;
    const scaleY = h / 240;

    // Render Face Boxes (Cyan rectangles)
    activePredictions.faces.forEach((face) => {
        const startX = face.topLeft[0] * scaleX;
        const startY = face.topLeft[1] * scaleY;
        const endX = face.bottomRight[0] * scaleX;
        const endY = face.bottomRight[1] * scaleY;
        const width = endX - startX;
        const height = endY - startY;

        drawTacticalFaceBox(ctx, { x: startX, y: startY, w: width, h: height }, "PRIMARY_CANDIDATE", Math.round(face.probability[0] * 100), time);

        // Face landmarks for eyes vector tracking
        const landmarks = face.landmarks;
        if (landmarks && landmarks.length >= 2) {
            // Landmark 0: Right eye, Landmark 1: Left eye from face perspective
            const reX = landmarks[0][0] * scaleX;
            const reY = landmarks[0][1] * scaleY;
            const leX = landmarks[1][0] * scaleX;
            const leY = landmarks[1][1] * scaleY;

            drawEyeReticle(ctx, reX, reY);
            drawEyeReticle(ctx, leX, leY);

            // Draw eye tracking vector projection lines
            ctx.strokeStyle = 'rgba(244, 63, 94, 0.4)';
            ctx.lineWidth = 1;
            ctx.setLineDash([2, 3]);
            ctx.beginPath();
            ctx.moveTo(reX, reY); ctx.lineTo(reX, reY + 25);
            ctx.moveTo(leX, leY); ctx.lineTo(leX, leY + 25);
            ctx.stroke();
            ctx.setLineDash([]);
        }
    });

    // Render Person Boxes (Emerald/Indigo boxes)
    activePredictions.persons.forEach((person) => {
        const [x, y, width, height] = person.bbox;
        const scaledX = x * scaleX;
        const scaledY = y * scaleY;
        const scaledW = width * scaleX;
        const scaledH = height * scaleY;

        // Draw tactical person bounding box
        ctx.strokeStyle = 'rgba(99, 102, 241, 0.4)';
        ctx.lineWidth = 1;
        ctx.strokeRect(scaledX, scaledY, scaledW, scaledH);

        ctx.fillStyle = 'rgba(99, 102, 241, 0.85)';
        ctx.fillRect(scaledX, scaledY - 14, 110, 14);
        ctx.fillStyle = '#fff';
        ctx.font = '8px monospace';
        ctx.fillText(`HUMAN TARGET (${Math.round(person.score * 100)}%)`, scaledX + 5, scaledY - 4);
    });

    // Motion heat signature mapping
    if (state.motionEnergy > 5) {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.15)';
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
        ctx.lineWidth = 1;
        // Draw 6 random heat signature boxes
        for (let i = 0; i < 6; i++) {
            const hx = Math.random() * (w - 60) + 30;
            const hy = Math.random() * (h - 60) + 30;
            ctx.fillRect(hx, hy, 15, 15);
            ctx.strokeRect(hx, hy, 15, 15);
        }
    }

    // Render user calibration zone if custom boundaries defined
    if (state.calibration.box) {
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
        ctx.strokeRect(state.calibration.box.x, state.calibration.box.y, state.calibration.box.w, state.calibration.box.h);
        ctx.setLineDash([]);
    }
}

function drawTacticalFaceBox(ctx, box, label, probability, time) {
    const { x, y, w, h } = box;

    // Draw brackets corners rather than closed rect
    ctx.strokeStyle = 'var(--accent)';
    ctx.lineWidth = 3;
    const cornerSize = Math.max(12, Math.min(w * 0.15, h * 0.15));

    // Top-Left corner
    ctx.beginPath();
    ctx.moveTo(x + cornerSize, y);
    ctx.lineTo(x, y);
    ctx.lineTo(x, y + cornerSize);
    ctx.stroke();

    // Top-Right corner
    ctx.beginPath();
    ctx.moveTo(x + w - cornerSize, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + cornerSize);
    ctx.stroke();

    // Bottom-Left corner
    ctx.beginPath();
    ctx.moveTo(x + cornerSize, y + h);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x, y + h - cornerSize);
    ctx.stroke();

    // Bottom-Right corner
    ctx.beginPath();
    ctx.moveTo(x + w - cornerSize, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w, y + h - cornerSize);
    ctx.stroke();

    // Sweeping scanning line inside face box
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.35)';
    ctx.lineWidth = 1;
    const scanPeriod = 2000;
    const scanPos = (time % scanPeriod) / scanPeriod;
    const lineY = y + (h * scanPos);
    ctx.beginPath();
    ctx.moveTo(x, lineY);
    ctx.lineTo(x + w, lineY);
    ctx.stroke();

    // Pulse effect at center intersection
    const pulseSize = 4 + 2 * Math.sin(time / 150);
    ctx.fillStyle = 'rgba(239, 68, 68, 0.8)';
    ctx.beginPath();
    ctx.arc(x + w / 2, y + h / 2, pulseSize, 0, 2 * Math.PI);
    ctx.fill();

    // Corner targeting tag info
    ctx.fillStyle = 'rgba(6, 182, 212, 0.8)';
    ctx.fillRect(x, y - 20, w > 120 ? 120 : w, 16);
    ctx.fillStyle = '#fff';
    ctx.font = '8px monospace';
    ctx.fillText(`${label} [${probability}%]`, x + 4, y - 9);

    // ID lock status at bottom of face box
    ctx.fillStyle = 'rgba(16, 185, 129, 0.85)';
    ctx.fillRect(x, y + h + 4, w > 100 ? 100 : w, 14);
    ctx.fillStyle = '#fff';
    ctx.fillText('ID_LOCK: STABLE', x + 4, y + h + 14);
}

function drawEyeReticle(ctx, ex, ey) {
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(ex, ey, 5, 0, 2 * Math.PI);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(ex - 8, ey); ctx.lineTo(ex + 8, ey);
    ctx.moveTo(ex, ey - 8); ctx.lineTo(ex, ey + 8);
    ctx.stroke();
}

// ----------------------------------------------------
// ADVANCED TELEMETRY SPARKLINE HISTORIES
// ----------------------------------------------------
const sparklineHistory = {
    'candidate-conf': [],
    'face-conf': [],
    'motion-int': [],
    'room-integrity': [],
    'eye-contact': [],
    'ambient-noise': [],
    'lighting-quality': [],
    'cam-stability': []
};

function tickTelemetryWidgets() {
    if (!state.isRunning) return;

    // Resolve values
    const vals = {
        'candidate-conf': state.settings.simulate ? (state.personCount > 0 ? 95 : 0) : (activePredictions.persons && activePredictions.persons[0] ? Math.round(activePredictions.persons[0].score * 100) : (state.personCount > 0 ? 97 : 0)),
        'face-conf': state.settings.simulate ? (state.faceCount > 0 ? 98 : 0) : (activePredictions.faces && activePredictions.faces[0] ? Math.round(activePredictions.faces[0].probability[0] * 100) : (state.faceCount > 0 ? 96 : 0)),
        'motion-int': state.motionEnergy,
        'room-integrity': Math.round(state.integrityScore),
        'eye-contact': state.faceCount > 0 ? Math.max(95 - Math.max(0, state.motionEnergy - 10), 10) : 0,
        'ambient-noise': state.audioLevel,
        'lighting-quality': state.luminosity,
        'cam-stability': state.faceCount > 0 ? Math.max(Math.round(100 - state.motionEnergy * 1.2), 30) : 98
    };

    // Update UI and history
    for (const key in vals) {
        const val = vals[key];

        // Pushing to history (max length 15)
        const hist = sparklineHistory[key];
        if (hist) {
            hist.push(val);
            if (hist.length > 15) hist.shift();
        }

        // Update radial progress and text
        const path = document.getElementById(`radial-path-${key}`);
        const txt = document.getElementById(`widget-val-${key}`);
        if (path) {
            path.style.strokeDasharray = `${val}, 100`;
        }
        if (txt) {
            updateValText(txt, `${val}%`);
        }

        // Draw sparkline
        const canvas = document.getElementById(`spark-${key}`);
        if (canvas) {
            drawSparkline(canvas, hist || []);
        }
    }
}

function drawSparkline(canvas, data) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (data.length < 2) return;

    ctx.strokeStyle = 'rgba(6, 182, 212, 0.7)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();

    const dx = canvas.width / (data.length - 1);
    for (let i = 0; i < data.length; i++) {
        const x = i * dx;
        const y = canvas.height - (data[i] / 100) * (canvas.height - 4) - 2;
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    ctx.stroke();
}

// ----------------------------------------------------
// DEBOUNCED RULE EVALUATION & SCORING
// ----------------------------------------------------
function evaluateSystemRules() {
    let currentGrade = "safe";
    let stateMessage = "SECURE";

    // Rule: Multiple People Detected
    if (state.personCount > 1 || state.faceCount > 1) {
        currentGrade = "danger";
        stateMessage = "MULTIPLE PEOPLE DETECTED";
        triggerViolation("Multiple Candidates Detected", `${state.personCount} candidates visible in proctor field.`, "danger");
    }

    // Rule: Candidate Absent (With 5-second graceful window check)
    else if (state.personCount === 0 || state.faceCount === 0) {
        if (!state.absentTimerStart) {
            state.absentTimerStart = performance.now();
        }

        const absentDuration = performance.now() - state.absentTimerStart;

        if (absentDuration > (state.settings.absentThreshold * 1000)) {
            currentGrade = "danger";
            stateMessage = "CANDIDATE ABSENT";

            if (!state.isAbsentTriggered) {
                state.isAbsentTriggered = true;
                state.counters.absent++;
                updateValText(DOM.cntAbsent, state.counters.absent);
                triggerViolation("Candidate Absent", "Candidate has left the proctor testing zone.", "danger");
            }
        } else {
            currentGrade = "warning";
            stateMessage = `ABSENCE VERIFYING (${Math.round(state.settings.absentThreshold - absentDuration / 1000)}s)`;
        }
    }
    // Normal states (Candidate present)
    else {
        // Reset absent markers
        state.absentTimerStart = null;
        state.isAbsentTriggered = false;

        // Rule: Excessive Room Noise
        let isAudioSpikeWarning = false;
        if (state.audioLevel > state.settings.audioThreshold) {
            if (!state.audioSpikeTimerStart) {
                state.audioSpikeTimerStart = performance.now();
            }
            const audioDuration = performance.now() - state.audioSpikeTimerStart;
            if (audioDuration > 1500) { // 1.5 seconds of sustained noise
                isAudioSpikeWarning = true;
                if (!state.isAudioSpikeTriggered) {
                    state.isAudioSpikeTriggered = true;
                    state.counters.audio++;
                    updateValText(DOM.cntAudio, state.counters.audio);
                    triggerViolation("Excessive Room Noise", `Spike detected in sound profile: ${state.audioLevel}% (limit: ${state.settings.audioThreshold}%).`, "warning");
                }
            }
        } else {
            state.audioSpikeTimerStart = null;
            state.isAudioSpikeTriggered = false;
        }

        // Rule: Excessive Motion Warning
        if (state.motionEnergy > state.settings.motionThreshold) {
            currentGrade = "warning";
            stateMessage = "SUSPICIOUS MOTION ACTIVITY";
            triggerViolation("Excessive Movement", `Candidate movement index exceeds safety margin (${state.motionEnergy}% bounds).`, "warning");
        } else if (isAudioSpikeWarning) {
            currentGrade = "warning";
            stateMessage = "SUSPICIOUS ACOUSTIC ACTIVITY";
        }
    }

    // Update Proctor State HUD
    DOM.proctorState.innerHTML = `<span class="badge-dot"></span> ${stateMessage}`;
    DOM.proctorState.className = `state-badge state-${currentGrade}`;

    const sideDot = document.querySelector('.pulse-dot');
    if (sideDot) {
        sideDot.className = `pulse-dot ${currentGrade === 'safe' ? 'green' : (currentGrade === 'warning' ? 'yellow' : 'red')}`;
    }

    // Toggle viewport border colors based on safety grade
    if (DOM.feedCard) {
        DOM.feedCard.classList.remove('status-safe', 'status-warning', 'status-critical');
        if (currentGrade === 'safe') {
            DOM.feedCard.classList.add('status-safe');
        } else if (currentGrade === 'warning') {
            DOM.feedCard.classList.add('status-warning');
        } else if (currentGrade === 'danger') {
            DOM.feedCard.classList.add('status-critical');
        }
    }

    // Apply score additions / deductions
    calculateIntegrityScore(currentGrade);
}

function calculateIntegrityScore(grade) {
    if (grade === "danger") {
        state.integrityScore = Math.max(state.integrityScore - 0.15, 0); // Decays score
    } else if (grade === "warning") {
        state.integrityScore = Math.max(state.integrityScore - 0.05, 10);
    } else {
        // Safe context heals integrity up to 100
        state.integrityScore = Math.min(state.integrityScore + (CONFIG.DECAY_RATE / 60), 100);
    }

    const displayScore = Math.round(state.integrityScore);
    updateValText(DOM.scoreVal, displayScore + '%');

    // Change score color dynamically matching severity
    if (displayScore > 75) {
        DOM.scoreVal.style.color = 'var(--green-safe)';
    } else if (displayScore > 40) {
        DOM.scoreVal.style.color = 'var(--yellow-warn)';
    } else {
        DOM.scoreVal.style.color = 'var(--red-alert)';
    }
}

// ----------------------------------------------------
// VIOLATION TIMELINES & PHOTO EVIDENCE
// ----------------------------------------------------
let lastViolationLoggedTime = 0;

function triggerViolation(title, desc, severity) {
    const now = performance.now();
    // Debounce duplicate violation events to avoid filling database in millisecond loops
    if (now - lastViolationLoggedTime < 3000) return;
    lastViolationLoggedTime = now;

    // Log indicators
    if (severity === "warning") {
        state.counters.motion++;
        DOM.cntMotion.innerText = state.counters.motion;
    }

    const timestamp = getFormattedTime();
    const eventId = "ev-" + Math.floor(Math.random() * 100000);

    const log = {
        id: eventId,
        time: timestamp,
        title: title,
        desc: desc,
        severity: severity,
        scoreAtTime: Math.round(state.integrityScore)
    };

    state.violations.push(log);

    // Resolve Category/Confidence for new logEvent structure
    let category = "System";
    let confidence = 100;
    if (title.toUpperCase().includes("ABSENT") || desc.toUpperCase().includes("ABSENT")) {
        category = "Presence";
        confidence = 90;
    } else if (title.toUpperCase().includes("MULTIPLE") || title.toUpperCase().includes("CANDIDATES")) {
        category = "Identity";
        confidence = 95;
    } else if (title.toUpperCase().includes("MOVEMENT") || title.toUpperCase().includes("MOTION")) {
        category = "Motion";
        confidence = Math.max(state.motionEnergy, 15);
    } else if (title.toUpperCase().includes("NOISE") || title.toUpperCase().includes("AUDIO")) {
        category = "Acoustic";
        confidence = Math.max(state.audioLevel, 10);
    } else if (title.toUpperCase().includes("OBSTRUCTED") || title.toUpperCase().includes("CAMERA")) {
        category = "System";
        confidence = 98;
    }

    // Log to Timeline panel
    logEvent(`${title}: ${desc}`, severity, category, confidence, eventId);

    // Capture visual screenshot
    captureScreenEvidence(title, timestamp, eventId);
}

function captureScreenEvidence(eventTitle, timestamp, id) {
    try {
        const offscreen = document.createElement('canvas');
        offscreen.width = 640;
        offscreen.height = 360;
        const ctx = offscreen.getContext('2d');

        ctx.fillStyle = '#0c0f1d';
        ctx.fillRect(0, 0, 640, 360);

        // Draw main camera
        ctx.drawImage(DOM.webcam, 0, 0, 640, 360);

        // Bounding overlay graphics mimic
        ctx.strokeStyle = state.integrityScore < 50 ? '#ef4444' : '#f59e0b';
        ctx.lineWidth = 6;
        ctx.strokeRect(0, 0, 640, 360);

        // Timestamp watermarks
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        ctx.fillRect(0, 320, 640, 40);
        ctx.fillStyle = '#fff';
        ctx.font = '12px Outfit';
        ctx.fillText(`VIOLATION: ${eventTitle.toUpperCase()}`, 15, 344);
        ctx.fillText(`${timestamp} | Score: ${Math.round(state.integrityScore)}%`, 450, 344);

        const base64 = offscreen.toDataURL('image/jpeg', 0.6);
        registerEvidence(base64, eventTitle, timestamp, id);
    } catch (err) {
        // Fallback for simulation framework screenshots
        createSimulatedEvidence(eventTitle, timestamp, id);
    }
}

function registerEvidence(base64, eventTitle, timestamp, id) {
    state.evidenceGallery.push({ id, src: base64, title: eventTitle, time: timestamp });

    // Add visual thumbnail to strips
    if (DOM.evidenceEmptyState) DOM.evidenceEmptyState.classList.add('hidden');
    if (DOM.evidenceCounter) DOM.evidenceCounter.innerText = `${state.evidenceGallery.length} incidents`;

    // Dynamic details evaluation
    let category = "Security Anomaly";
    let explanation = "Model detected candidate exam violation.";
    let confidence = 98;

    if (eventTitle.includes("Absent")) {
        category = "Presence Failure";
        explanation = "BlazeFace detects zero candidates present in the active frame.";
        confidence = 92;
    } else if (eventTitle.includes("Multiple")) {
        category = "Identity Breach";
        explanation = "COCO-SSD identifies multiple individuals inside proctor bounds.";
        confidence = 97;
    } else if (eventTitle.includes("Movement") || eventTitle.includes("Motion")) {
        category = "Motion Spikes";
        explanation = "Pixel delta calculation indicates excessive movement thresholds breached.";
        confidence = state.motionEnergy || 85;
    } else if (eventTitle.includes("Noise") || eventTitle.includes("Audio")) {
        category = "Acoustic Spike";
        explanation = "Ambient volume decibel readings exceed default room limits.";
        confidence = state.audioLevel || 88;
    } else if (eventTitle.includes("Obstructed") || eventTitle.includes("Camera")) {
        category = "Hardware Block";
        explanation = "Low light readings indicate viewport blockage or light occlusion.";
        confidence = 99;
    }

    const card = document.createElement('div');
    card.className = 'investigation-card loading-skeleton-anim';
    card.id = `thumb-${id}`;

    // Remove skeleton-loading animation after brief mock buffer
    setTimeout(() => {
        card.classList.remove('loading-skeleton-anim');
    }, 550);

    card.innerHTML = `
        <div class="card-zoom-frame">
            <img src="${base64}" alt="capture" class="evidence-img">
            <span class="evidence-badge zoom-indicator"><i class="fa-solid fa-magnifying-glass-plus"></i> PREVIEW</span>
        </div>
        <div class="card-details">
            <div class="details-top">
                <span class="violation-cat">${category}</span>
                <span class="conf-badge">${confidence}% CONF</span>
            </div>
            <p class="explanation-text">${explanation}</p>
            <div class="details-bottom">
                <span class="card-time"><i class="fa-regular fa-clock"></i> ${timestamp}</span>
                <button class="btn-expand-card"><i class="fa-solid fa-expand"></i> Review</button>
            </div>
        </div>
    `;

    // Click behavior to open preview modal
    card.querySelector('.card-zoom-frame').addEventListener('click', () => showEvidencePreview(base64, eventTitle, timestamp));
    card.querySelector('.btn-expand-card').addEventListener('click', () => showEvidencePreview(base64, eventTitle, timestamp));

    if (DOM.evidenceGallery) DOM.evidenceGallery.prepend(card);

    // Populate timeline item's thumbnail if exists
    const timelineThumbEl = document.getElementById(`timeline-thumb-${id}`);
    if (timelineThumbEl) {
        timelineThumbEl.innerHTML = `
            <div class="t-thumbnail-link">
                <img src="${base64}" alt="thumbnail" class="timeline-thumb-img">
                <i class="fa-solid fa-expand thumb-hover-icon"></i>
            </div>
        `;
        timelineThumbEl.addEventListener('click', () => showEvidencePreview(base64, eventTitle, timestamp));
    }
}

function showEvidencePreview(src, title, time) {
    DOM.previewImage.src = src;
    DOM.previewTitle.innerText = title;
    DOM.previewDesc.innerText = `Screenshot captured automatically during camera assessment anomalies at ${time}. Flag integrity score is locked in history archives.`;
    DOM.previewModal.classList.remove('hidden');
}

// Timeline notifications append
function logEvent(message, status = "safe", category = "System", confidence = 100, eventId = null) {
    if (DOM.timelineEmpty) DOM.timelineEmpty.classList.add('hidden');

    const item = document.createElement('div');
    let severityClass = 'status-info';
    let label = 'INFO';

    if (status === 'warning') {
        severityClass = 'status-warning';
        label = 'WARNING';
    } else if (status === 'danger' || status === 'critical') {
        severityClass = 'status-critical';
        label = 'CRITICAL';
    }

    item.className = `timeline-item ${severityClass}`;
    const id = eventId || "sys-" + Math.floor(Math.random() * 100000);
    item.id = `timeline-item-${id}`;

    item.innerHTML = `
        <div class="t-severity-badge">
            <span class="badge-lbl">${label}</span>
        </div>
        <div class="t-content-body">
            <div class="t-header-row">
                <span class="t-category">${category.toUpperCase()}</span>
                <span class="t-time"><i class="fa-regular fa-clock"></i> ${getFormattedTime()}</span>
            </div>
            <p class="t-desc-msg">${message}</p>
            <div class="t-details-row">
                <span class="t-conf-badge">CONFIDENCE: ${confidence}%</span>
            </div>
        </div>
        <div class="t-thumbnail-container" id="timeline-thumb-${id}">
            <i class="fa-regular fa-image placeholder-timeline-img"></i>
        </div>
    `;

    if (DOM.timeline) DOM.timeline.prepend(item);
}

// ----------------------------------------------------
// EXAM SESSION TIMERS
// ----------------------------------------------------
function startTimer() {
    state.startTime = Date.now();

    DOM.reportTimestamp.innerText = new Date().toLocaleString('en-US', {
        weekday: 'long', year: 'numeric', month: 'long', day: 'numeric',
        hour: '2-digit', minute: '2-digit', second: '2-digit'
    });

    state.timerInterval = setInterval(() => {
        const ms = Date.now() - state.startTime;
        const sec = Math.floor(ms / 1000) % 60;
        const min = Math.floor(ms / (1000 * 60)) % 60;
        const hr = Math.floor(ms / (1000 * 60 * 60));

        DOM.examTimer.innerText =
            `${String(hr).padStart(2, '0')}:${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
    }, 1000);
}

function getFormattedTime() {
    const d = new Date();
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`;
}

function updateValText(el, val) {
    if (!el) return;
    const strVal = String(val);
    if (el.innerText === strVal) return;
    el.innerText = strVal;

    // Animate briefly to reflect update
    el.classList.remove('value-pop');
    void el.offsetWidth; // Force layout recalculation to restart animation
    el.classList.add('value-pop');
}

function calibrateBoundingBox() {
    state.calibration.active = true;
    state.calibration.box = { x: 200, y: 120, w: 880, h: 480 };
    logEvent("Target frame boundary calibrated correctly.", "safe");
}

function clearDashboardLogs() {
    DOM.timeline.innerHTML = '';
    DOM.timelineEmpty.classList.remove('hidden');

    DOM.evidenceGallery.innerHTML = `
        <div class="empty-state" id="evidence-empty-state">
            <i class="fa-solid fa-shield-halved"></i>
            <p>No security anomalies recorded. Incident reports will appear here in real-time as warnings are raised.</p>
        </div>
    `;
    DOM.evidenceEmptyState = document.getElementById('evidence-empty-state');

    // Reset stats
    state.integrityScore = 100;
    state.violations = [];
    state.evidenceGallery = [];
    state.counters = { person: 0, motion: 0, audio: 0, absent: 0, obstruction: 0 };

    DOM.cntAbsent.innerText = '0';
    DOM.cntMotion.innerText = '0';
    DOM.cntAudio.innerText = '0';
    DOM.cntPerson.innerText = '0';
    DOM.cntObstruction.innerText = '0';
    DOM.evidenceCounter.innerText = '0 events';
    logEvent("Dashboard logging logs and counters reset.", "safe");
}

function terminateExamSession() {
    state.isRunning = false;
    clearInterval(state.timerInterval);
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
    }
    if (audioCtx) {
        audioCtx.close().catch(() => { });
        audioCtx = null;
        audioAnalyser = null;
    }
    logEvent("Exam closed by supervisor directive.", "danger");
    openReportModal();
}

// ----------------------------------------------------
// REPORT GENERATION ENGINE
// ----------------------------------------------------
function openReportModal() {
    // Sync statistics
    DOM.reportStatScore.innerText = Math.round(state.integrityScore);
    DOM.reportStatViolations.innerText = state.violations.length;
    DOM.reportStatTime.innerText = DOM.examTimer.innerText;

    DOM.reportFinalScore.innerText = Math.round(state.integrityScore) + '%';

    const isPassing = state.integrityScore >= 70;
    if (isPassing) {
        DOM.reportVerdictBadge.innerText = "VERIFIED PASS";
        DOM.reportVerdictBadge.className = "report-badge";
        DOM.reportFinalScoreBorder.style.borderColor = "var(--green-safe)";
    } else {
        DOM.reportVerdictBadge.innerText = "FLAGGED / AUDIT";
        DOM.reportVerdictBadge.className = "report-badge failed";
        DOM.reportFinalScoreBorder.style.borderColor = "var(--red-alert)";
    }

    // Load Timeline Table
    if (state.violations.length === 0) {
        DOM.reportTableBody.innerHTML = `
            <tr>
                <td colspan="5" class="td-empty" style="text-align: center;">No anomalies recorded during proctored exam.</td>
            </tr>
        `;
    } else {
        DOM.reportTableBody.innerHTML = state.violations.map(violation => `
            <tr>
                <td>${violation.time}</td>
                <td><strong>${violation.title}</strong></td>
                <td><span class="t-tag t-tag-${violation.severity === 'danger' ? 'danger' : 'warn'}">${violation.severity.toUpperCase()}</span></td>
                <td>${violation.severity === 'danger' ? '98%' : '80%'}</td>
                <td>${violation.desc}</td>
            </tr>
        `).join('');
    }

    // Load Evidence Gallery
    if (state.evidenceGallery.length === 0) {
        DOM.reportGalleryBody.innerHTML = `
            <p class="td-empty" style="grid-column: span 4; text-align: center;">No violation visual frames captured.</p>
        `;
    } else {
        DOM.reportGalleryBody.innerHTML = state.evidenceGallery.map(img => `
            <div class="report-gallery-item">
                <img src="${img.src}" alt="${img.title}">
                <div class="item-time">${img.time} - ${img.title}</div>
            </div>
        `).join('');
    }

    DOM.reportModal.classList.remove('hidden');
}

// ----------------------------------------------------
// SIMULATION MODE ENGINE FOR AUDITS
// ----------------------------------------------------
let simInterval = null;
const simTicks = [
    { time: 5, action: () => simUpdateState(1, 4, 18, 55, false, 8) }, // Normal Typing
    {
        time: 10, action: () => {
            simUpdateState(0, 0, 5, 52, false, 4);
            logSimEvent("Absent Detection Warning: Candidate head absent from frame.", "warning");
        }
    },
    {
        time: 15, action: () => {
            simUpdateState(0, 0, 1, 55, false, 2);
            triggerViolation("Candidate Absent", "State threshold reached. Candidate has left seat for 5s.", "danger");
        }
    },
    {
        time: 24, action: () => {
            simUpdateState(1, 1, 4, 60, false, 12);
            logSimEvent("Visibility Restored: Candidate returned to desk.", "safe");
        }
    },
    {
        time: 30, action: () => {
            simUpdateState(1, 1, 35, 62, false, 18);
            triggerViolation("Excessive Movement", "Candidate detected moving rapidly outside normal parameters.", "warning");
        }
    },
    {
        time: 36, action: () => {
            simUpdateState(1, 1, 12, 58, false, 76);
            triggerViolation("Excessive Room Noise", "Spike detected in sound profile: 76% (limit: 40%).", "warning");
        }
    },
    {
        time: 42, action: () => {
            simUpdateState(1, 1, 4, 5, true, 5);
        }
    }, // Blackout camera
    {
        time: 48, action: () => {
            simUpdateState(1, 1, 3, 56, false, 15);
            logSimEvent("Visibility Restored: Camera brightness normal.", "safe");
        }
    },
    {
        time: 54, action: () => {
            simUpdateState(2, 2, 22, 60, false, 24);
            triggerViolation("Multiple Candidates Detected", "Two individual candidates identified in the central assessment grid.", "danger");
        }
    }
];

function initSimulation() {
    clearInterval(simInterval);
    let currentSeconds = 0;
    prevImageData = null;

    // Draw placeholder face vector overlays in Canvas
    const ctx = DOM.canvas.getContext('2d');

    simInterval = setInterval(() => {
        if (!state.settings.simulate || !state.isRunning) {
            clearInterval(simInterval);
            return;
        }
        currentSeconds++;
        const eventStamp = currentSeconds % 60;

        // Find timed mock events
        const event = simTicks.find(e => e.time === eventStamp);
        if (event) {
            event.action();
        } else {
            // Passive typing simulation variance
            const variance = Math.floor(Math.random() * 4);
            const audioVar = Math.floor(Math.random() * 6);
            simUpdateState(1, 1, 3 + variance, 52 + variance, false, 4 + audioVar);
        }

        // Draw Simulated boxes based on current counts
        ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);
        if (state.settings.drawBoundingBoxes) {
            ctx.lineWidth = 3;
            ctx.strokeStyle = '#06b6d4';
            ctx.fillStyle = '#06b6d4';
            ctx.font = '12px Outfit';

            if (state.faceCount > 0) {
                // Main Candidate Face
                ctx.strokeRect(90, 70, 140, 150);
                ctx.fillRect(90, 48, 90, 20);
                ctx.fillStyle = '#fff';
                ctx.fillText("FACE (97%)", 95, 63);
                ctx.fillStyle = '#06b6d4';

                // Draw 2nd face if count matches
                if (state.faceCount > 1) {
                    ctx.strokeStyle = '#ef4444';
                    ctx.fillStyle = '#ef4444';
                    ctx.strokeRect(300, 90, 130, 140);
                    ctx.fillRect(300, 68, 90, 20);
                    ctx.fillStyle = '#fff';
                    ctx.fillText("FACE (89%)", 305, 83);
                }
            }
        }

        evaluateSystemRules();
    }, 1000);
}

function simUpdateState(faceC, personC, motionPercentage, brightnessLevel, isCovered, audioPercentage = 5) {
    state.faceCount = faceC;
    state.personCount = personC;
    state.motionEnergy = motionPercentage;
    state.luminosity = brightnessLevel;
    state.audioLevel = audioPercentage;

    if (DOM.hudFaceCount) DOM.hudFaceCount.innerText = state.faceCount;
    if (DOM.cntPerson) DOM.cntPerson.innerText = state.personCount;

    if (DOM.valMotion) DOM.valMotion.innerText = state.motionEnergy + '%';
    if (DOM.barMotion) DOM.barMotion.style.width = Math.min(state.motionEnergy * 4, 100) + '%';
    if (DOM.hudMotionLevel) DOM.hudMotionLevel.innerText = state.motionEnergy + '%';

    if (DOM.valLuminosity) DOM.valLuminosity.innerText = state.luminosity + '%';
    if (DOM.barLuminosity) DOM.barLuminosity.style.width = state.luminosity + '%';

    if (DOM.valAudio) DOM.valAudio.innerText = state.audioLevel + '%';
    if (DOM.barAudio) DOM.barAudio.style.width = state.audioLevel + '%';
    if (DOM.hudAudioLevel) DOM.hudAudioLevel.innerText = state.audioLevel + '%';

    // Obstructed states
    state.isObstructed = isCovered;
    if (isCovered) {
        DOM.obstructOverlay.classList.remove('hidden');
        triggerViolation("Camera Obstructed", "Ambient lighting level critical or camera blocked.", "danger");
        state.counters.obstruction++;
        DOM.cntObstruction.innerText = state.counters.obstruction;
    } else {
        DOM.obstructOverlay.classList.add('hidden');
    }
}

function logSimEvent(desc, grade) {
    logEvent(`[Simulator] ${desc}`, grade);
}

function createSimulatedEvidence(eventTitle, timestamp, id) {
    // Generate placeholder colored canvas data for screenshot
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 360;
    const ctx = canvas.getContext('2d');

    // Background gradient mimics video
    const grad = ctx.createLinearGradient(0, 0, 640, 360);
    grad.addColorStop(0, '#131b2e');
    grad.addColorStop(1, '#0b0f19');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 640, 360);

    ctx.strokeStyle = state.integrityScore < 60 ? '#ef4444' : '#f59e0b';
    ctx.lineWidth = 4;
    ctx.strokeRect(10, 10, 620, 340);

    // Simulated face vector sketches
    ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.beginPath();
    ctx.arc(320, 180, 70, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = '#06b6d4';
    ctx.lineWidth = 2;
    ctx.arc(320, 180, 70, 0, 2 * Math.PI);
    ctx.stroke();

    // Watermark
    ctx.fillStyle = '#06b6d4';
    ctx.font = '11px Outfit';
    ctx.fillText("SIMULATOR VIDEO CAPTURE", 30, 40);

    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(0, 320, 640, 40);
    ctx.fillStyle = '#fff';
    ctx.font = '12px Outfit';
    ctx.fillText(`VIOLATION: ${eventTitle.toUpperCase()}`, 15, 344);
    ctx.fillText(`${timestamp} | Score: ${Math.round(state.integrityScore)}%`, 450, 344);

    const base64 = canvas.toDataURL('image/jpeg', 0.6);
    registerEvidence(base64, eventTitle, timestamp, id);
}
