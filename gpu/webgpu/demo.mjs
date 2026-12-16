import { assign } from "./shufflesnap.mjs";

const status = document.querySelector("#status");
const file = document.querySelector("#file");
const run = document.querySelector("#run");
const preset = document.querySelector("#preset");
const input = document.querySelector("#input");
const output = document.querySelector("#output");
let device;

function example() {
    return Array.from({ length: 12000 }, (_, i) => {
        const angle = (i % 7) * Math.PI * 2 / 7;
        const radius = Math.sqrt(Math.random()) * 0.49;
        const spiral = Math.random() * Math.PI * 2;
        return [
            Math.cos(angle) + Math.cos(spiral) * radius,
            Math.sin(angle) + Math.sin(spiral) * radius,
        ];
    });
}

function draw(canvas, points, colors, grid) {
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    let minX = 0, minY = 0;
    let maxX = (grid?.width ?? 1) - 1, maxY = (grid?.height ?? 1) - 1;
    if (!grid) {
        minX = minY = Infinity;
        maxX = maxY = -Infinity;
        for (const [x, y] of points) {
            minX = Math.min(minX, x);
            minY = Math.min(minY, y);
            maxX = Math.max(maxX, x);
            maxY = Math.max(maxY, y);
        }
    }
    const stepX = (canvas.width - 24) / Math.max(1, maxX - minX);
    const stepY = (canvas.height - 24) / Math.max(1, maxY - minY);
    const size = grid ? Math.min(stepX, stepY) * 0.9 : 3;
    for (let i = 0; i < colors.length; i++) {
        const x = grid ? points[2 * i] : points[i][0];
        const y = grid ? points[2 * i + 1] : points[i][1];
        context.fillStyle = colors[i];
        context.fillRect(12 + (x - minX) * stepX - size / 2, 12 + (y - minY) * stepY - size / 2, size, size);
    }
}

const sample = example();
async function solve() {
    run.disabled = true;
    status.textContent = "Preparing points…";
    try {
        const selected = file.files[0];
        if (selected?.size > 24 * 1024 * 1024) throw new Error("Choose a JSON file under 24 MiB");
        const points = selected ? JSON.parse(await selected.text()) : sample;
        if (!Array.isArray(points) || !points.length ||
            !points.every(pair => Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite))) {
            throw new Error("Expected a JSON array of finite [x, y] points");
        }
        const colors = points.map(([x, y]) => {
            const hue = (Math.atan2(y, x) + Math.PI) * 180 / Math.PI;
            return `hsl(${hue} 75% 42%)`;
        });
        draw(input, points, colors);
        if (!device) {
            const adapter = await navigator.gpu?.requestAdapter();
            if (!adapter) throw new Error("Open this page in a browser with WebGPU enabled");
            device = await adapter.requestDevice();
            device.lost.then(() => { device = undefined; });
        }
        status.textContent = `Assigning ${points.length.toLocaleString()} points…`;
        const start = performance.now();
        const grid = await assign(Float64Array.from(points.flat()), { device, preset: preset.value });
        const milliseconds = Math.round(performance.now() - start);
        draw(output, grid.xy, colors, grid);
        status.textContent = `${points.length.toLocaleString()} points · ${grid.width} × ${grid.height} grid · ${milliseconds.toLocaleString()} ms`;
    } catch (error) {
        status.textContent = error.message;
    } finally {
        run.disabled = false;
    }
}

run.onclick = solve;
void solve();
