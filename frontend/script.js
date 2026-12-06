
const CLASSES = [
    {
        k: "crackles",
        n: "Crackles",
        c: "var(--crackle)",
        d: "Crackling sounds detected"
    },
    {
        k: "wheezes",
        n: "Wheezes",
        c: "var(--wheeze)",
        d: "Wheezing sounds detected"
    }
];

const API_URL = "http://127.0.0.1:8000/predict";

const $ = id => document.getElementById(id);

let cur = null;
let hist = [];

const ST = "respiraai.history";

function load(k) {
    try {
        return localStorage.getItem(k);
    } catch {
        return null;
    }
}

function save(k, v) {
    try {
        localStorage.setItem(k, v);
    } catch {}
}

try {
    hist = JSON.parse(load(ST) || "[]");
    if (!Array.isArray(hist)) hist = [];
} catch {
    hist = [];
}


// ==========================================
// ERROR HANDLING
// ==========================================

function showErr(message) {
    const error = $("err");
    error.textContent = message;
    error.hidden = !message;
}


// ==========================================
// AUDIO UPLOAD
// ==========================================

const drop = $("drop");
const fi = $("file");

drop.onclick = () => fi.click();

drop.onkeydown = e => {
    if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
    }
};

["dragover", "dragenter"].forEach(event => {
    drop.addEventListener(event, e => {
        e.preventDefault();
        drop.classList.add("on");
    });
});

["dragleave", "drop"].forEach(event => {
    drop.addEventListener(event, e => {
        e.preventDefault();
        drop.classList.remove("on");
    });
});

drop.addEventListener("drop", e => {
    pick(e.dataTransfer.files[0]);
});

fi.onchange = () => pick(fi.files[0]);

$("clear").onclick = reset;


function reset() {
    cur = null;
    fi.value = "";

    $("loaded").hidden = true;
    $("result").hidden = true;
    drop.hidden = false;

    showErr("");

    $("player").pause();
    $("player").removeAttribute("src");
    $("player").load();
}


// ==========================================
// SELECT AND READ AUDIO
// ==========================================

async function pick(file) {
    showErr("");

    if (!file) return;

    const allowedExtensions =
        /\.(wav|mp3|m4a|ogg|flac|aac)$/i;

    if (
        !file.type.startsWith("audio/") &&
        !allowedExtensions.test(file.name)
    ) {
        showErr(
            "Please upload a valid audio recording."
        );
        return;
    }

    if (file.size > 40 * 1024 * 1024) {
        showErr(
            "File is larger than 40 MB."
        );
        return;
    }

    let ctx;

    try {
        const buffer = await file.arrayBuffer();

        ctx = new (
            window.AudioContext ||
            window.webkitAudioContext
        )();

        const audio = await ctx.decodeAudioData(
            buffer.slice(0)
        );

        cur = {
            file: file,
            dur: audio.duration,
            sr: audio.sampleRate
        };

        $("player").src = URL.createObjectURL(file);

        $("info").textContent =
            `${file.name} · ${audio.duration.toFixed(1)} s · ` +
            `${(audio.sampleRate / 1000).toFixed(1)} kHz`;

        $("loaded").hidden = false;
        drop.hidden = true;
        $("result").hidden = true;

        requestAnimationFrame(() => {
            draw(audio.getChannelData(0));
        });

    } catch (error) {
        showErr(
            "This recording could not be read. " +
            "Try uploading a valid WAV or MP3 file."
        );

    } finally {
        if (ctx && ctx.state !== "closed") {
            await ctx.close();
        }
    }
}


// ==========================================
// WAVEFORM VISUALIZATION
// ==========================================

function draw(data) {
    const canvas = $("wave");

    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;

    if (!width || !height) return;

    canvas.width = width * ratio;
    canvas.height = height * ratio;

    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);

    ctx.strokeStyle =
        getComputedStyle(document.documentElement)
            .getPropertyValue("--wave")
            .trim() || "#0e7c86";

    ctx.lineWidth = 1.5;
    ctx.beginPath();

    const step = Math.ceil(data.length / width);

    for (let x = 0; x < width; x++) {
        let min = 1;
        let max = -1;

        for (let i = 0; i < step; i++) {
            const value = data[x * step + i] || 0;

            if (value < min) min = value;
            if (value > max) max = value;
        }

        ctx.moveTo(
            x + 0.5,
            height / 2 + min * height / 2 * 0.95
        );

        ctx.lineTo(
            x + 0.5,
            height / 2 + max * height / 2 * 0.95
        );
    }

    ctx.stroke();
}


// ==========================================
// CALL FASTAPI BACKEND
// ==========================================

async function predict(file) {

    const formData = new FormData();

    formData.append("file", file);

    const response = await fetch(API_URL, {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        let message = `Server error: ${response.status}`;

        try {
            const error = await response.json();
            message = error.detail || message;
        } catch {}

        throw new Error(message);
    }

    const result = await response.json();

    if (
        !result.final_prediction ||
        !result.window_results ||
        !result.total_windows
    ) {
        throw new Error(
            "Unexpected response received from RespiraAI API."
        );
    }

    return result;
}


// ==========================================
// ANALYZE RECORDING
// ==========================================

$("go").onclick = async () => {

    if (!cur) return;

    const button = $("go");

    button.disabled = true;
    button.textContent = "Analyzing...";

    showErr("");

    try {

        const result = await predict(cur.file);

        render(result);

        hist.unshift({
            name: cur.file.name,
            dur: cur.dur,
            t: Date.now(),
            result: result
        });

        hist = hist.slice(0, 30);

        save(ST, JSON.stringify(hist));

        renderHist();

    } catch (error) {

        showErr(
            "Analysis failed: " + error.message
        );

    } finally {

        button.disabled = false;
        button.textContent = "Analyze recording";
    }
};


// ==========================================
// DETERMINE RESULT CATEGORY
// ==========================================

function getVerdict(predictions) {

    const crackles = predictions.crackles.prediction;
    const wheezes = predictions.wheezes.prediction;

    if (crackles && wheezes) {
        return {
            name: "Both detected",
            color: "var(--both)",
            description:
                "Crackles and wheezes detected."
        };
    }

    if (crackles) {
        return {
            name: "Crackles detected",
            color: "var(--crackle)",
            description:
                "Crackling sounds detected."
        };
    }

    if (wheezes) {
        return {
            name: "Wheezes detected",
            color: "var(--wheeze)",
            description:
                "Wheezing sounds detected."
        };
    }

    return {
        name: "Neither detected",
        color: "var(--normal)",
        description:
            "Neither crackles nor wheezes detected."
    };
}


// ==========================================
// DISPLAY FINAL RESULTS
// ==========================================

function render(result) {

    const predictions = result.final_prediction;

    const verdict = getVerdict(predictions);

    $("result").hidden = false;

    const verdictElement = $("verdict");

    verdictElement.style.setProperty(
        "--c",
        verdict.color
    );

    verdictElement.innerHTML = `
        <div class="big">${verdict.name}</div>
        <div class="note">${verdict.description}</div>
    `;


    // Display individual label scores

    $("bars").innerHTML = CLASSES.map(c => {

        const score =
            predictions[c.k].probability * 100;

        const detected =
            predictions[c.k].prediction;

        return `
            <div class="bar" style="--c:${c.c}">
                <span>${c.n}</span>

                <div class="track">
                    <div
                        class="fill"
                        data-w="${score}"
                    ></div>
                </div>

                <em>${score.toFixed(1)}%</em>

                <small>
                    ${detected ? "Detected" : "Not detected"}
                </small>
            </div>
        `;

    }).join("");


    // Animate score bars

    requestAnimationFrame(() => {
        requestAnimationFrame(() => {

            document.querySelectorAll(".fill").forEach(fill => {
                fill.style.width =
                    fill.dataset.w + "%";
            });

        });
    });


    // Low score notice

    const highestScore = Math.max(
        predictions.crackles.probability,
        predictions.wheezes.probability
    );

    $("lowconf").hidden = highestScore >= 0.6;


    // Optional recording information

    if ($("recordingStats")) {
        $("recordingStats").textContent =
            `${result.duration_seconds} seconds · ` +
            `${result.total_windows} windows`;
    }


    // Optional window-level results

    if ($("windowResults")) {
        renderWindows(result.window_results);
    }

    $("result").scrollIntoView({
        behavior: "smooth",
        block: "nearest"
    });
}


// ==========================================
// WINDOW-LEVEL RESULTS
// ==========================================


function renderWindows(windows) {
    const timelineContainer = $("timeline");
    const detailsContainer = $("windowResults");

    if (!timelineContainer || !detailsContainer) return;

    const totalDuration = windows.reduce(
        (sum, w) => sum + (w.end_time - w.start_time),
        0
    );

    // 1. BUILD TIMELINE
    const timeline = windows.map(window => {
        const crackles = window.predictions.crackles;
        const wheezes = window.predictions.wheezes;

        const duration = window.end_time - window.start_time;

        return `
            <div class="timeline-window" style="flex: ${duration}">
                <div class="timeline-number">
                    W${window.window}
                </div>

                <div class="timeline-segment">
                    <div class="timeline-label crackle-label
                        ${crackles.prediction ? "detected" : ""}">
                        ${crackles.prediction ? "✓" : "—"}
                    </div>

                    <div class="timeline-label wheeze-label
                        ${wheezes.prediction ? "detected" : ""}">
                        ${wheezes.prediction ? "✓" : "—"}
                    </div>
                </div>

                <div class="timeline-time">
                    ${window.start_time}s
                </div>
            </div>
        `;
    }).join("");

    timelineContainer.innerHTML = `
        <div class="timeline-heading">
            <h3>Detection timeline</h3>
            <p>Predictions across recording windows</p>
        </div>

        <div class="timeline-legend">
            <span><i class="legend-dot crackle-dot"></i> Crackles</span>
            <span><i class="legend-dot wheeze-dot"></i> Wheezes</span>
        </div>

        <div class="timeline">
            ${timeline}
        </div>

        <div class="timeline-end">
            ${totalDuration.toFixed(1)}s
        </div>
    `;


    // 2. BUILD WINDOW DETAILS
    detailsContainer.innerHTML = `
        <div class="window-details">
            ${windows.map(window => {
                const c = window.predictions.crackles;
                const w = window.predictions.wheezes;

                return `
                    <div class="window-detail">
                        <div class="window-detail-heading">
                            <strong>Window ${window.window}</strong>
                            <span>
                                ${window.start_time}s – ${window.end_time}s
                            </span>
                        </div>

                        <div class="window-score">
                            <span>Crackles</span>
                            <strong>${(c.probability * 100).toFixed(1)}%</strong>
                            <span class="${c.prediction ? "status-detected" : "status-clear"}">
                                ${c.prediction ? "Detected" : "Not detected"}
                            </span>
                        </div>

                        <div class="window-score">
                            <span>Wheezes</span>
                            <strong>${(w.probability * 100).toFixed(1)}%</strong>
                            <span class="${w.prediction ? "status-detected" : "status-clear"}">
                                ${w.prediction ? "Detected" : "Not detected"}
                            </span>
                        </div>
                    </div>
                `;
            }).join("")}
        </div>
    `;
}



// ==========================================
// HISTORY
// ==========================================

function renderHist() {

    const container = $("history");

    if (!hist.length) {
        container.innerHTML =
            '<p class="note">No analyzed recordings yet.</p>';

        return;
    }

    container.innerHTML = hist.map((record, index) => {

        const verdict =
            getVerdict(record.result.final_prediction);

        return `
            <div class="hist" style="--c:${verdict.color}">

                <div>
                    <span class="dot"></span>

                    <b>${verdict.name}</b>

                    <small>
                        ${esc(record.name)} ·
                        ${new Date(record.t).toLocaleDateString()}
                    </small>
                </div>

                <div class="row">
                    <button data-v="${index}">
                        View
                    </button>

                    <button
                        data-d="${index}"
                        aria-label="Delete"
                    >
                        Delete
                    </button>
                </div>

            </div>
        `;

    }).join("");
}


// ==========================================
// SAFE HTML TEXT
// ==========================================

function esc(value) {

    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);

}


// ==========================================
// HISTORY INTERACTIONS
// ==========================================

$("history").onclick = event => {

    const viewIndex = event.target.dataset.v;
    const deleteIndex = event.target.dataset.d;

    if (viewIndex !== undefined) {

        render(hist[Number(viewIndex)].result);

    }

    if (deleteIndex !== undefined) {

        hist.splice(Number(deleteIndex), 1);

        save(ST, JSON.stringify(hist));

        renderHist();

    }
};


// ==========================================
// INITIALIZE
// ==========================================

renderHist();
