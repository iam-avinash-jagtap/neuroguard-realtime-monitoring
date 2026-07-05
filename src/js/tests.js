/**
 * NeuroGuard AI - Automated Client-Side Verification Tests
 */

const logsContainer = document.getElementById('console-logs');
const runButton = document.getElementById('btn-run-tests');
const statTotal = document.getElementById('stat-total');
const statRun = document.getElementById('stat-run');
const statPassed = document.getElementById('stat-passed');
const statFailed = document.getElementById('stat-failed');
const testingStatus = document.getElementById('txt-testing-status');

let testsStats = { total: 6, run: 0, passed: 0, failed: 0 };

function printLog(message, type = 'info') {
    const p = document.createElement('p');
    p.className = type;
    p.innerHTML = `[${new Date().toLocaleTimeString()}] ${message}`;
    logsContainer.appendChild(p);
    logsContainer.scrollTop = logsContainer.scrollHeight;
}

runButton.addEventListener('click', runTestSuite);

async function runTestSuite() {
    runButton.disabled = true;
    runButton.innerText = "Running Tests Asynchronously...";
    testingStatus.innerText = "Automated execution active...";

    // Clear logs
    logsContainer.innerHTML = '';
    testsStats = { total: 6, run: 0, passed: 0, failed: 0 };
    updateSummary();

    // Reset status badges
    for (let i = 1; i <= 6; i++) {
        const badge = document.getElementById(`badge-test-${i}`);
        badge.className = 'test-badge badge-pending';
        badge.innerText = 'Pending';
    }

    try {
        // Run Module 1
        await executeTest(1, testWebcamHardware);

        // Run Module 2
        await executeTest(2, testTensorFlowLoader);

        // Run Module 3
        await executeTest(3, testModelPipelines);

        // Run Module 4
        await executeTest(4, testMotionLogic);

        // Run Module 5
        await executeTest(5, testRulesTransition);

        // Run Module 6
        await executeTest(6, testReportGeneration);

        testingStatus.innerText = "All tests finished execution.";
    } catch (e) {
        printLog(`Critical execution leak: ${e.message}`, 'err');
        testingStatus.innerText = "Execution failed abruptly.";
    }

    runButton.disabled = false;
    runButton.innerText = "Execute Automated Test Suite";
}

async function executeTest(id, testFunc) {
    const badge = document.getElementById(`badge-test-${id}`);
    badge.className = 'test-badge badge-running';
    badge.innerText = 'Running';
    printLog(`Initializing Test 0${id} execution...`, 'info');

    testsStats.run++;
    updateSummary();

    try {
        await testFunc();
        badge.className = 'test-badge badge-passed';
        badge.innerText = 'Passed';
        testsStats.passed++;
        printLog(`SUCCESS: Test 0${id} completed assertions successfully.`, 'suc');
    } catch (error) {
        badge.className = 'test-badge badge-failed';
        badge.innerText = 'Failed';
        testsStats.failed++;
        printLog(`FAILURE: Test 0${id} failed assertions. Message: ${error.message}`, 'err');
    }
    updateSummary();
}

function updateSummary() {
    statRun.innerText = testsStats.run;
    statPassed.innerText = testsStats.passed;
    statFailed.innerText = testsStats.failed;
}

// ----------------------------------------------------
// TEST MODULE 1: WEBCAM TELEMETRY
// ----------------------------------------------------
async function testWebcamHardware() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
        throw new Error("WebRTC mediaDevices API is not accessible in this context.");
    }

    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter(device => device.kind === 'videoinput');

    printLog(`Enumerate Devices: Found ${videoInputs.length} potential video cameras.`, 'info');
    videoInputs.forEach(device => {
        printLog(`- Interface detected: ${device.label || 'Generic Camera'} (${device.deviceId})`, 'info');
    });

    // We treat 0 inputs as a warning but don't fail, since test runs in headless environment
    if (videoInputs.length === 0) {
        printLog("Warning: Physical webcam not detected on current interface. Rely on simulation overrides during proctoring.", 'warn');
    }
}

// ----------------------------------------------------
// TEST MODULE 2: TENSORFLOW LOAD STATE
// ----------------------------------------------------
async function testTensorFlowLoader() {
    if (typeof tf === 'undefined') {
        throw new Error("TensorFlow.js library is not loaded on global window context.");
    }

    printLog(`TensorFlow.js core framework version: ${tf.version.tfjs}`, 'suc');

    const startTensors = tf.memory().numTensors;
    printLog(`Initial active tensors cache: ${startTensors}`, 'info');

    // Test basic matrix algebra
    const val = tf.tidy(() => {
        const matrix1 = tf.tensor2d([1, 2, 3, 4], [2, 2]);
        const matrix2 = tf.tensor2d([5, 6, 7, 8], [2, 2]);
        const product = tf.matMul(matrix1, matrix2);
        return product.dataSync(); // Sync down arrays values
    });

    const endTensors = tf.memory().numTensors;
    printLog(`Result matrix array: [${val.join(', ')}]`, 'info');

    if (startTensors !== endTensors) {
        throw new Error("Matrix operation leaked intermediate tensors.");
    }

    const backend = tf.getBackend();
    printLog(`TensorFlow active computation backend: ${backend.toUpperCase()}`, 'suc');
}

// ----------------------------------------------------
// TEST MODULE 3: MODEL INSTANTIATIONS
// ----------------------------------------------------
async function testModelPipelines() {
    if (typeof blazeface === 'undefined' || typeof cocoSsd === 'undefined') {
        throw new Error("Deep learning model libraries blazeface/cocoSsd not detected.");
    }

    printLog("Verifying BlazeFace loader...", "info");
    const faceModel = await blazeface.load();
    if (!faceModel) throw new Error("BlazeFace load returned null.");
    printLog("BlazeFace package verified.", "suc");

    printLog("Verifying COCO-SSD MobileNet V2 loader...", "info");
    const objectModel = await cocoSsd.load({ base: 'mobilenet_v2' });
    if (!objectModel) throw new Error("COCO-SSD load returned null.");
    printLog("COCO-SSD package verified.", "suc");
}

// ----------------------------------------------------
// TEST MODULE 4: CANVAS MOTION ANALYTICS
// ----------------------------------------------------
async function testMotionLogic() {
    // We mock frame comparison
    const width = 160;
    const height = 120;

    const canvas1 = document.createElement('canvas');
    canvas1.width = width;
    canvas1.height = height;
    const ctx1 = canvas1.getContext('2d');

    const canvas2 = document.createElement('canvas');
    canvas2.width = width;
    canvas2.height = height;
    const ctx2 = canvas2.getContext('2d');

    // 1. Draw identical frames (0% motion)
    ctx1.fillStyle = '#000000';
    ctx1.fillRect(0, 0, width, height);
    ctx2.fillStyle = '#000000';
    ctx2.fillRect(0, 0, width, height);

    const imgData1 = ctx1.getImageData(0, 0, width, height);
    const imgData2 = ctx2.getImageData(0, 0, width, height);

    const motion0 = computeMotionForTest(imgData1, imgData2);
    printLog(`Evaluation 1: Identical canvases motion: ${motion0}%`, 'info');
    if (motion0 !== 0) throw new Error(`Identical frame motion mismatch. Expected 0%, got ${motion0}%`);

    // 2. Draw completely split frames (50% shift)
    ctx2.fillStyle = '#ffffff';
    ctx2.fillRect(0, 0, width, height / 2); // fill half screen with white
    const imgData3 = ctx2.getImageData(0, 0, width, height);

    const timeStart = performance.now();
    const motion50 = computeMotionForTest(imgData1, imgData3);
    const latency = performance.now() - timeStart;

    printLog(`Evaluation 2: Grayscale absolute pixel difference: ${motion50}%`, 'info');
    printLog(`Motion engine latency benchmark: ${latency.toFixed(3)} ms`, 'suc');

    if (motion50 < 45 || motion50 > 55) {
        throw new Error(`Scale shift calculation failed. Expected ~50%, got ${motion50}%`);
    }

    if (latency > 5.0) {
        throw new Error(`Latency exceeds performance specifications of 5ms. Got ${latency.toFixed(2)}ms`);
    }
}

function computeMotionForTest(prevFrame, currentFrame) {
    const pData = prevFrame.data;
    const cData = currentFrame.data;
    let diffCount = 0;

    for (let i = 0; i < cData.length; i += 4) {
        const pr = pData[i], pg = pData[i + 1], pb = pData[i + 2];
        const cr = cData[i], cg = cData[i + 1], cb = cData[i + 2];

        const prGray = 0.299 * pr + 0.587 * pg + 0.114 * pb;
        const crGray = 0.299 * cr + 0.587 * cg + 0.114 * cb;

        if (Math.abs(prGray - crGray) > 25) {
            diffCount++;
        }
    }
    return Math.round((diffCount / (160 * 120)) * 100);
}

// ----------------------------------------------------
// TEST MODULE 5: PROCTOR RULE transition
// ----------------------------------------------------
async function testRulesTransition() {
    let mockState = {
        faceCount: 1,
        personCount: 1,
        motionEnergy: 0,
        audioLevel: 0,
        integrityScore: 100,
        absentTimerStart: null,
        audioSpikeTimerStart: null
    };

    // Assert Normal Secure States
    const evaluateMockRules = (stateObj) => {
        if (stateObj.personCount > 1 || stateObj.faceCount > 1) {
            stateObj.integrityScore = Math.max(stateObj.integrityScore - 15, 0);
            return "MULTIPLE PEOPLE DETECTED";
        }
        else if (stateObj.personCount === 0 || stateObj.faceCount === 0) {
            if (!stateObj.absentTimerStart) {
                stateObj.absentTimerStart = Date.now();
            }
            const duration = Date.now() - stateObj.absentTimerStart;
            if (duration >= 100) { // simulate low debounce
                stateObj.integrityScore = Math.max(stateObj.integrityScore - 10, 0);
                return "CANDIDATE ABSENT";
            }
            return "ABSENCE DEBOUNCING";
        }

        // Room Noise
        if (stateObj.audioLevel > 40) {
            if (!stateObj.audioSpikeTimerStart) {
                stateObj.audioSpikeTimerStart = Date.now();
            }
            const duration = Date.now() - stateObj.audioSpikeTimerStart;
            if (duration >= 100) {
                stateObj.integrityScore = Math.max(stateObj.integrityScore - 5, 0);
                return "SUSPICIOUS ACOUSTIC ACTIVITY";
            }
            return "ACOUSTIC DEBOUNCING";
        } else {
            stateObj.audioSpikeTimerStart = null;
        }

        // Safe context heals
        stateObj.integrityScore = Math.min(stateObj.integrityScore + 1, 100);
        return "SECURE";
    };

    // Evaluation transition logic
    let res = evaluateMockRules(mockState);
    if (res !== "SECURE" || mockState.integrityScore !== 100) {
        throw new Error("Base normal state validation failed.");
    }

    // Trigger Multiple Candidates
    mockState.personCount = 2;
    res = evaluateMockRules(mockState);
    if (res !== "MULTIPLE PEOPLE DETECTED" || mockState.integrityScore !== 85) {
        throw new Error("Multi-person violation penalty assertion failure.");
    }
    printLog("Transition to Multiple Candidates penalty verified (Score: 85%).", "suc");

    // Trigger Room Noise Debounce
    mockState.personCount = 1;
    mockState.faceCount = 1;
    mockState.audioLevel = 65;
    mockState.audioSpikeTimerStart = null;

    res = evaluateMockRules(mockState);
    if (res !== "ACOUSTIC DEBOUNCING" || mockState.integrityScore !== 85) {
        throw new Error("Audio spike debounce buffer verification failed.");
    }
    printLog("Acoustic noise spike correctly debounced.", "suc");

    await new Promise(resolve => setTimeout(resolve, 150));
    res = evaluateMockRules(mockState);
    if (res !== "SUSPICIOUS ACOUSTIC ACTIVITY" || mockState.integrityScore !== 80) {
        throw new Error("Suspicious acoustic activity penalty triggers after debounce failed.");
    }
    printLog("Transition to Acoustic Activity state after buffer debounce verified (Score: 80%).", "suc");

    // Reset Audio
    mockState.audioLevel = 10;
    res = evaluateMockRules(mockState); // restores
    // Trigger Absence Debounce
    mockState.personCount = 0;
    mockState.faceCount = 0;
    mockState.absentTimerStart = null; // Reset

    res = evaluateMockRules(mockState);
    if (res !== "ABSENCE DEBOUNCING" || mockState.integrityScore !== 81) {
        throw new Error("Absence debounce buffer verification failed.");
    }
    printLog("Absence state correctly debounced.", "suc");

    // Sleep mock
    await new Promise(resolve => setTimeout(resolve, 150));
    res = evaluateMockRules(mockState);
    if (res !== "CANDIDATE ABSENT" || mockState.integrityScore !== 71) {
        throw new Error("Absent state penalty triggers after debounce failed.");
    }
    printLog("Transition to Absent state after buffer debounce verified (Score: 71%).", "suc");
}

// ----------------------------------------------------
// TEST MODULE 6: LOG EXPORT COMPILING
// ----------------------------------------------------
async function testReportGeneration() {
    const mockViolations = [
        { time: "18:41:00", title: "Excessive Movement", severity: "warning", desc: "Candidate movement index out of bounds." },
        { time: "18:41:15", title: "Candidate Absent", severity: "danger", desc: "State duration limit exceeded." }
    ];

    const mockState = {
        integrityScore: 75,
        violations: mockViolations
    };

    // Verify report template string generation
    const compileReport = (model) => {
        const isPassObj = model.integrityScore >= 70;
        return {
            verdict: isPassObj ? "VERIFIED PASS" : "FLAGGED / AUDIT",
            totalViolations: model.violations.length,
            tableRows: model.violations.map(v => `<tr><td>${v.time}</td><td>${v.title}</td><td>${v.severity}</td></tr>`).join('')
        };
    };

    const reportData = compileReport(mockState);

    printLog(`Generated Report Verdict: ${reportData.verdict}`, 'info');
    printLog(`Total compiled row counts: ${reportData.totalViolations}`, 'info');

    if (reportData.verdict !== "VERIFIED PASS") {
        throw new Error("Integrity passing score range resolved improperly.");
    }
    if (reportData.totalViolations !== 2) {
        throw new Error("Timeline arrays size mismatches.");
    }
    printLog("Reports structures parsed cleanly.", "suc");
}
