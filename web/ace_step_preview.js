import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const NODE_NAME = "AceStepPreviewAudio";
const NORMALIZATION_PEAK = 10 ** (-1 / 20);
const previewPlayers = new Set();
const link = (from, to) => from["connect"](to); // for synchronising audio players
let audioContext = null;
let sharedPositionSeconds = 0;
let transportStartTime = 0;
let transportStartOffset = 0;
let transportPlaying = false;
let transportGeneration = 0;
let transportStartPromise = null;
let animationFrame = 0;

function hasSoloedPreview() {
    return Array.from(previewPlayers).some(
        (player) => player.hasBuffer() && player.isSoloed()
    );
}

function getTransportPosition() {
    if (!transportPlaying || !audioContext) {
        return sharedPositionSeconds;
    }
    return transportStartOffset + Math.max(0, audioContext.currentTime - transportStartTime);
}

function updatePlayers() {
    sharedPositionSeconds = getTransportPosition();
    const soloActive = hasSoloedPreview();
    for (const player of previewPlayers) {
        player.setAudible(
            !player.isMuted() && (!soloActive || player.isSoloed())
        );
        player.update(sharedPositionSeconds);
    }
}

function stopTransport() {
    transportGeneration++;
    sharedPositionSeconds = getTransportPosition();
    transportStartOffset = sharedPositionSeconds;
    transportPlaying = false;
    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
        animationFrame = 0;
    }
    for (const player of previewPlayers) {
        player.stop();
    }
    updatePlayers();
}

function resetTransport() {
    stopTransport();
    sharedPositionSeconds = 0;
    transportStartOffset = 0;
    updatePlayers();
}

async function startTransport() {
    if (transportPlaying) {
        return;
    }
    if (transportStartPromise) {
        return transportStartPromise;
    }

    const generation = transportGeneration;
    transportStartPromise = (async () => {
        if (!Array.from(previewPlayers).some((player) => player.hasBuffer())) {
            return;
        }
        audioContext ||= new AudioContext();
        await audioContext.resume();
        if (generation !== transportGeneration) {
            return;
        }

        const longestDuration = Math.max(
            0,
            ...Array.from(previewPlayers, (player) => player.duration())
        );
        if (sharedPositionSeconds >= longestDuration) {
            sharedPositionSeconds = 0;
        }

        transportStartOffset = sharedPositionSeconds;
        transportStartTime = audioContext.currentTime + 0.05;
        transportPlaying = true;
        const soloActive = hasSoloedPreview();
        for (const player of previewPlayers) {
            const audible =
                !player.isMuted() && (!soloActive || player.isSoloed());
            player.start(transportStartTime, transportStartOffset, audible);
        }
        updatePlayers();
        animationFrame = requestAnimationFrame(updateTransport);
    })();

    try {
        await transportStartPromise;
    } finally {
        transportStartPromise = null;
    }
}

function updateTransport() {
    if (!transportPlaying) {
        return;
    }
    updatePlayers();
    if (!Array.from(previewPlayers).some((player) => player.hasActiveSource())) {
        const longestDuration = Math.max(
            0,
            ...Array.from(previewPlayers, (player) => player.duration())
        );
        transportPlaying = false;
        sharedPositionSeconds = longestDuration;
        transportStartOffset = longestDuration;
        animationFrame = 0;
        updatePlayers();
        return;
    }
    animationFrame = requestAnimationFrame(updateTransport);
}

async function seekTransport(positionSeconds) {
    const wasPlaying = transportPlaying;
    if (wasPlaying) {
        stopTransport();
    }
    sharedPositionSeconds = Math.max(0, positionSeconds);
    transportStartOffset = sharedPositionSeconds;
    updatePlayers();
    if (wasPlaying) {
        await startTransport();
    }
}

function formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) {
        return "0:00";
    }
    const minutes = Math.floor(seconds / 60);
    const remainder = Math.floor(seconds % 60);
    return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

function setPlayButtonIcon(button, isPlaying) {
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("width", "16");
    icon.setAttribute("height", "16");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("focusable", "false");
    icon.style.pointerEvents = "none";

    if (isPlaying) {
        for (const x of [3, 9]) {
            const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
            bar.setAttribute("x", String(x));
            bar.setAttribute("y", "2.5");
            bar.setAttribute("width", "4");
            bar.setAttribute("height", "11");
            bar.setAttribute("rx", "0.5");
            bar.setAttribute("fill", "currentColor");
            icon.append(bar);
        }
    } else {
        const triangle = document.createElementNS("http://www.w3.org/2000/svg", "path");
        triangle.setAttribute("d", "M4 2.5v11L13 8z");
        triangle.setAttribute("fill", "currentColor");
        icon.append(triangle);
    }

    button.replaceChildren(icon);
    button.style.background = isPlaying ? "#6741d9" : "#444";
    button.title = isPlaying ? "Pause synchronized previews" : "Play synchronized previews";
    button.setAttribute("aria-label", button.title);
}

function createPreviewWidget(node) {
    const normalizeWidget = node.widgets?.find(
        (widget) => widget.name === "normalize"
    );
    if (!normalizeWidget) {
        throw new Error("Synchronized Audio Preview is missing its normalize input.");
    }
    normalizeWidget.hidden = true;
    normalizeWidget.computeSize = () => [0, -3.3];
    normalizeWidget.computedHeight = 0;

    const minHeight = 124;
    const root = document.createElement("div");
    root.style.cssText =
        `display:flex;flex-direction:column;gap:6px;width:100%;height:100%;min-height:${minHeight}px;box-sizing:border-box;overflow:hidden;padding:6px;background:#242424;color:#ddd;border-radius:6px;`;

    const controls = document.createElement("div");
    controls.style.cssText =
        "display:flex;flex:0 0 auto;align-items:center;gap:8px;flex-wrap:wrap;";

    const playButton = document.createElement("button");
    playButton.type = "button";
    setPlayButtonIcon(playButton, false);
    playButton.style.cssText =
        "display:flex;align-items:center;justify-content:center;flex:0 0 34px;height:28px;padding:4px;border:0;border-radius:4px;background:#444;color:#fff;cursor:pointer;";

    const muteButton = document.createElement("button");
    muteButton.type = "button";
    muteButton.textContent = "M";
    muteButton.title = "Mute track";
    muteButton.setAttribute("aria-label", "Mute track");
    muteButton.setAttribute("aria-pressed", "false");
    muteButton.style.cssText =
        "flex:0 0 28px;height:28px;padding:4px;border:0;border-radius:4px;background:#444;color:#bbb;font:bold 12px sans-serif;cursor:pointer;";

    const soloButton = document.createElement("button");
    soloButton.type = "button";
    soloButton.textContent = "S";
    soloButton.title = "Solo track";
    soloButton.setAttribute("aria-label", "Solo track");
    soloButton.setAttribute("aria-pressed", "false");
    soloButton.style.cssText =
        "flex:0 0 28px;height:28px;padding:4px;border:0;border-radius:4px;background:#444;color:#bbb;font:bold 12px sans-serif;cursor:pointer;";

    const normalizeButton = document.createElement("button");
    normalizeButton.type = "button";
    normalizeButton.textContent = "N";
    normalizeButton.title =
        "Normalize volume to -1 dBFS (audio output updates on next graph run)";
    normalizeButton.setAttribute("aria-label", normalizeButton.title);
    normalizeButton.setAttribute("aria-pressed", "false");
    normalizeButton.style.cssText =
        "flex:0 0 28px;height:28px;padding:4px;border:0;border-radius:4px;background:#444;color:#bbb;font:bold 12px sans-serif;cursor:pointer;";

    const saveButton = document.createElement("button");
    saveButton.type = "button";
    saveButton.textContent = "Save FLAC";
    saveButton.title = "Save preview to output/audio";
    saveButton.setAttribute("aria-label", "Save preview audio as FLAC");
    saveButton.disabled = true;
    saveButton.style.cssText =
        "height:28px;padding:4px 8px;border:0;border-radius:4px;background:#444;color:#fff;font:12px sans-serif;cursor:pointer;";
    saveButton.style.marginLeft = "auto";
    saveButton.style.opacity = "0.55";
    saveButton.style.cursor = "not-allowed";

    const timeLabel = document.createElement("span");
    timeLabel.textContent = "0:00 / 0:00";
    timeLabel.style.cssText = "font:12px sans-serif;";

    const status = document.createElement("span");
    status.style.cssText = "margin-left:auto;font:12px sans-serif;color:#aaa;";

    controls.append(
        playButton,
        muteButton,
        soloButton,
        normalizeButton,
        timeLabel,
        status,
        saveButton
    );

    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-label", "Audio waveform. Click to seek.");
    canvas.style.cssText =
        "display:block;flex:1 1 auto;width:100%;height:0;min-height:0;box-sizing:border-box;cursor:pointer;touch-action:none;";

    root.append(controls, canvas);
    root.addEventListener("pointerdown", (event) => {
        event.stopPropagation();
    });
    root.addEventListener("click", (event) => {
        event.stopPropagation();
    });

    let bars = [];
    let buffer = null;
    let currentItem = null;
    let sourceNode = null;
    let gainNode = null;
    let muted = false;
    let soloed = false;
    let normalized = Boolean(normalizeWidget.value);
    let normalizationGain = 1;
    let saveInProgress = false;
    let displayedPlayheadRatio = 0;
    let decodeRequest = 0;
    const resizeObserver = new ResizeObserver(drawWaveform);
    resizeObserver.observe(canvas);
    updateControls(sharedPositionSeconds);

    function drawWaveform() {
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) {
            return;
        }
        const ratio = window.devicePixelRatio || 1;
        const width = Math.round(rect.width * ratio);
        const height = Math.round(rect.height * ratio);
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }

        const context = canvas.getContext("2d");
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        context.clearRect(0, 0, rect.width, rect.height);

        if (!bars.length) {
            return;
        }

        const progress = displayedPlayheadRatio;
        const barStep = rect.width / bars.length;
        const centerY = rect.height / 2;
        bars.forEach((amplitude, index) => {
            const barHeight = Math.max(2, amplitude * rect.height * 0.9);
            const x = index * barStep;
            context.fillStyle =
                index / bars.length <= progress ? "#e5e5e5" : "#777";
            context.fillRect(
                x,
                centerY - barHeight / 2,
                Math.max(1, barStep - 2),
                barHeight
            );
        });

        if (buffer) {
            const playheadX = progress * rect.width;
            context.fillStyle = "#63b3ed";
            context.fillRect(playheadX - 1, 0, 2, rect.height);
        }
    }

    function updateControls(positionSeconds) {
        const duration = buffer ? buffer.duration : 0;
        const currentTime = Math.min(positionSeconds, duration);
        displayedPlayheadRatio = duration > 0 ? currentTime / duration : 0;
        timeLabel.textContent = `${formatTime(currentTime)} / ${formatTime(duration)}`;
        setPlayButtonIcon(playButton, transportPlaying);
        muteButton.title = muted ? "Unmute track" : "Mute track";
        muteButton.setAttribute("aria-label", muteButton.title);
        muteButton.setAttribute("aria-pressed", String(muted));
        muteButton.style.background = muted ? "#a33" : "#444";
        muteButton.style.color = muted ? "#fff" : "#bbb";
        soloButton.title = soloed ? "Unsolo track" : "Solo track";
        soloButton.setAttribute("aria-label", soloButton.title);
        soloButton.setAttribute("aria-pressed", String(soloed));
        soloButton.style.background = soloed ? "#b8860b" : "#444";
        soloButton.style.color = soloed ? "#fff" : "#bbb";
        normalizeButton.title = normalized
            ? "Disable normalization (audio output updates on next graph run)"
            : "Normalize volume to -1 dBFS (audio output updates on next graph run)";
        normalizeButton.setAttribute("aria-label", normalizeButton.title);
        normalizeButton.setAttribute("aria-pressed", String(normalized));
        normalizeButton.style.background = normalized ? "#2f6f4e" : "#444";
        normalizeButton.style.color = normalized ? "#fff" : "#bbb";
        drawWaveform();
    }

    function setAudible(isAudible) {
        if (gainNode && audioContext) {
            const now = audioContext.currentTime;
            gainNode.gain.cancelScheduledValues(now);
            gainNode.gain.setTargetAtTime(
                isAudible ? (normalized ? normalizationGain : 1) : 0,
                now,
                0.005
            );
        }
    }

    function stopSource() {
        if (!sourceNode) {
            return;
        }
        const source = sourceNode;
        const gain = gainNode;
        sourceNode = null;
        gainNode = null;
        source.onended = null;
        source.stop();
        source.disconnect();
        gain.disconnect();
    }

    const player = {
        update: updateControls,
        hasBuffer: () => buffer !== null,
        duration: () => (buffer ? buffer.duration : 0),
        hasActiveSource: () => sourceNode !== null,
        isMuted: () => muted,
        isSoloed: () => soloed,
        isNormalized: () => normalized,
        setMuted(value) {
            muted = value;
        },
        setSoloed(value) {
            soloed = value;
        },
        setNormalized(value) {
            normalized = value;
            normalizeWidget.value = value;
            normalizeWidget.callback?.(value);
            node.setDirtyCanvas(true, true);
        },
        setAudible,
        start(when, offset, isAudible) {
            if (!buffer || offset >= buffer.duration) {
                return;
            }
            const source = audioContext.createBufferSource();
            const gain = audioContext.createGain();
            source.buffer = buffer;
            gain.gain.value = isAudible
                ? (normalized ? normalizationGain : 1)
                : 0;
            link(source, gain);
            link(gain, audioContext.destination);

            source.onended = () => {
                if (sourceNode === source) {
                    sourceNode = null;
                    gainNode = null;
                    source.disconnect();
                    gain.disconnect();
                }
            };
            sourceNode = source;
            gainNode = gain;
            source.start(when, offset);
        },
        stop: stopSource,
    };
    previewPlayers.add(player);

    muteButton.addEventListener("click", () => {
        player.setMuted(!player.isMuted());
        updatePlayers();
    });
    soloButton.addEventListener("click", () => {
        player.setSoloed(!player.isSoloed());
        updatePlayers();
    });
    normalizeButton.addEventListener("click", () => {
        player.setNormalized(!player.isNormalized());
        updatePlayers();
    });

    async function savePreview() {
        if (!buffer || !currentItem || saveInProgress) {
            return;
        }

        const item = currentItem;
        saveInProgress = true;
        saveButton.disabled = true;
        saveButton.style.opacity = "0.55";
        saveButton.style.cursor = "not-allowed";
        saveButton.textContent = "Saving...";
        status.textContent = "";
        try {
            const response = await fetch(api.apiURL("/ace_step_extract/save_preview_audio"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    filename: item.filename,
                    subfolder: item.subfolder || "",
                    normalize: normalized,
                }),
            });
            const result = await response.json();
            if (!response.ok) {
                throw new Error(
                    result.error || `Audio save request failed (${response.status}).`
                );
            }
            if (currentItem === item) {
                status.textContent = `Saved ${result.filename}`;
            }
        } catch (error) {
            if (currentItem === item) {
                status.textContent = "Save failed";
            }
            console.error("Synchronized audio preview save failed:", error);
        } finally {
            saveInProgress = false;
            saveButton.disabled = !buffer;
            saveButton.style.opacity = buffer ? "1" : "0.55";
            saveButton.style.cursor = buffer ? "pointer" : "not-allowed";
            saveButton.textContent = "Save FLAC";
        }
    }

    saveButton.addEventListener("click", savePreview);

    async function setSource(item) {
        const request = ++decodeRequest;
        resetTransport();
        currentItem = item;
        buffer = null;
        saveButton.disabled = true;
        saveButton.style.opacity = "0.55";
        saveButton.style.cursor = "not-allowed";
        bars = [];
        status.textContent = "Loading waveform...";

        const params = new URLSearchParams({
            filename: item.filename,
            type: item.type || "temp",
            subfolder: item.subfolder || "",
        });
        const sourceUrl = api.apiURL(`/view?${params}`);
        updatePlayers();

        try {
            const response = await fetch(sourceUrl);
            if (!response.ok) {
                throw new Error(`Preview audio request failed (${response.status}).`);
            }
            audioContext ||= new AudioContext();
            const decoded = await audioContext.decodeAudioData(await response.arrayBuffer());
            if (request !== decodeRequest) {
                return;
            }
            buffer = decoded;
            let peak = 0;
            for (let channelIndex = 0; channelIndex < decoded.numberOfChannels; channelIndex++) {
                const channel = decoded.getChannelData(channelIndex);
                for (let sampleIndex = 0; sampleIndex < channel.length; sampleIndex++) {
                    peak = Math.max(peak, Math.abs(channel[sampleIndex]));
                }
            }
            normalizationGain = peak > 0 ? NORMALIZATION_PEAK / peak : 1;
            saveButton.disabled = saveInProgress;
            saveButton.style.opacity = saveInProgress ? "0.55" : "1";
            saveButton.style.cursor = saveInProgress ? "not-allowed" : "pointer";

            const channel = decoded.getChannelData(0);
            const count = Math.min(160, channel.length);
            const peaks = Array.from({ length: count }, (_, index) => {
                const start = Math.floor((index * channel.length) / count);
                const end = Math.max(
                    start + 1,
                    Math.floor(((index + 1) * channel.length) / count)
                );
                let peak = 0;
                for (let sample = start; sample < end; sample++) {
                    peak = Math.max(peak, Math.abs(channel[sample]));
                }
                return peak;
            });
            const maxPeak = Math.max(...peaks, 1e-6);
            bars = peaks.map((peak) => peak / maxPeak);
            status.textContent = "";
            updatePlayers();
        } catch (error) {
            if (request === decodeRequest) {
                status.textContent = "Waveform unavailable";
                console.error("ACE-Step audio preview failed:", error);
            }
        }
    }

    playButton.addEventListener("click", async () => {
        try {
            if (transportPlaying) {
                stopTransport();
            } else {
                await startTransport();
                status.textContent = "";
            }
        } catch (error) {
            stopTransport();
            status.textContent = "Playback failed";
            console.error("ACE-Step audio playback failed:", error);
        }
    });

    canvas.addEventListener("pointerdown", (event) => {
        event.stopPropagation();
    });
    canvas.addEventListener("click", async (event) => {
        if (!buffer || buffer.duration <= 0) {
            return;
        }
        const rect = canvas.getBoundingClientRect();
        const position = Math.max(
            0,
            Math.min(1, (event.clientX - rect.left) / rect.width)
        );
        try {
            await seekTransport(position * buffer.duration);
        } catch (error) {
            stopTransport();
            status.textContent = "Playback failed";
            console.error("ACE-Step audio playback failed:", error);
        }
    });

    let reservedHeight = 0;
    let fillAvailableHeight = false;
    const getWidgetHeight = () =>
        fillAvailableHeight
            ? Math.max(minHeight, node.size[1] - reservedHeight)
            : minHeight;
    const widget = node.addDOMWidget("audio_preview", "AceStepAudioPreview", root, {
        serialize: false,
        hideOnZoom: false,
        getHeight: getWidgetHeight,
        getMinHeight: () => minHeight,
        margin: 6,
        vueNodeRenderer: "dom",
    });
    widget.computeSize = (width) => [width, minHeight];
    reservedHeight = Math.max(0, node.computeSize()[1] - minHeight);
    fillAvailableHeight = true;

    return {
        setSource(item) {
            if (item && item.filename) {
                void setSource(item);
            } else {
                decodeRequest++;
                resetTransport();
                currentItem = null;
                buffer = null;
                saveButton.disabled = true;
                saveButton.style.opacity = "0.55";
                saveButton.style.cursor = "not-allowed";
                bars = [];
                status.textContent = "";
                updatePlayers();
            }
        },
        dispose() {
            decodeRequest++;
            resetTransport();
            previewPlayers.delete(player);
            resizeObserver.disconnect();
        },
    };
}

app.registerExtension({
    name: "SBCODE.AceStepPreviewAudio",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) {
            return;
        }

        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            this.aceStepAudioPreview = createPreviewWidget(this);
            this.setSize([600, 162]);
            return result;
        };

        const originalOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = originalOnExecuted?.apply(this, arguments);
            this.aceStepAudioPreview?.setSource(message?.audio?.[0]);
            return result;
        };

        const originalOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this.aceStepAudioPreview?.dispose();
            return originalOnRemoved?.apply(this, arguments);
        };
    },
});
