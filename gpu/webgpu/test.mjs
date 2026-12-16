import { assign } from "./shufflesnap.mjs";

const report = document.querySelector("#report");
const lines = [];
function assert(ok, message) {
    if (!ok) throw new Error(message);
}

function check(result, points, mask) {
    assert(result.cell.length * 2 === points.length, "Incorrect result length");
    assert(new Set(result.cell).size === result.cell.length, "Two points share a cell");
    const { width, height, xy, cell } = result;
    const usable = [];
    for (let i = 0; i < width * height; i++) {
        if (!mask || mask[i]) usable.push(i);
    }
    for (let i = 0; i < cell.length; i++) {
        const x = xy[2 * i];
        const y = xy[2 * i + 1];
        assert(x >= 0 && x < width && y >= 0 && y < height, "Grid coordinate out of bounds");
        assert(usable[cell[i]] === y * width + x, "Cell index does not match the returned coordinate");
    }
    assert(Number.isFinite(result.cost) && result.cost >= 0, "Invalid cost");
}

function uniformPoints(count, width, height) {
    let state = 43;
    return Float32Array.from({ length: count * 2 }, (_, i) => {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        return (state / 2 ** 32) * ((i % 2 === 0 ? width : height) - 1);
    });
}

const tests = async (device) => {
    const exact = [3, 0, 0, 0, 0, 1];
    const mask = [1, 0, 1, 1, 1, 1, 0, 1];
    const result = await assign(exact, { device, mask, width: 4, height: 2, normalize: "none", init: [0, 1, 2] });
    check(result, exact, mask);
    assert(result.cost === 0 && result.converged, "Window failed to find the zero-cost assignment with holes and empty cells");
    lines.push("PASS exact matching with masked and surplus cells");

    // SciPy reference.py, fixed reverse initial placement and the same rounded input.
    for (const [width, height, count, costs] of [
        [19, 13, 137, [48.57488600946682, 47.80286185480374, 47.80286185480374]],
        [47, 3, 111, [75.70817323680407, 78.64915888662821, 78.64915888662821]],
    ]) {
        const points = uniformPoints(count, width, height);
        const mask = Uint8Array.from({ length: width * height }, (_, i) =>
            Number((i % width + 3 * Math.floor(i / width)) % 7 !== 0),
        );
        const usable = mask.reduce((sum, value) => sum + value, 0);
        const init = Int32Array.from({ length: count }, (_, i) => usable - 1 - i);
        for (const [i, preset] of ["fast", "balanced", "quality"].entries()) {
            const actual = await assign(points, { device, width, height, mask, init, preset, normalize: "none" });
            check(actual, points, mask);
            assert(actual.converged && Math.abs(actual.cost - costs[i]) < 0.002,
                `${width}×${height} ${preset} cost ${actual.cost}, expected ${costs[i]}`);
        }
    }
    lines.push("PASS reference parity across all presets, both rectangular masks, clipped edges and coarse strides");

    const diagonal = [0, 9, 2, 0, 4, 6];
    const fit = await assign(diagonal, { device, width: 3, height: 4, pitch: [2, 3], normalize: "fit" });
    check(fit, diagonal);
    const one = await assign([8, 300], { device });
    assert(one.cost === 0 && one.cell[0] === 0 && one.xy.every(value => value === 0), "Incorrect singleton result");
    let rejected = false;
    try {
        await assign([1, 0, 0, 0], { device, init: [0, 0] });
    } catch (error) {
        rejected = error instanceof RangeError;
    }
    assert(rejected, "Duplicate initial cells were not rejected");
    lines.push("PASS anisotropic pitch, normalization, singleton and input validation");

    const points = uniformPoints(1000, 32, 32);
    const options = { device, seed: 19, preset: "balanced" };
    const [start, first, again] = await Promise.all([
        assign(points, { ...options, finalRounds: 0 }),
        assign(points, options),
        assign(points, options),
    ]);
    check(first, points, Array.from({ length: 32 * 32 }, (_, i) =>
        i < 32 * 31 || (i % 32 >= 12 && i % 32 < 20),
    ));
    assert(first.cost < start.cost && first.converged && !start.converged, "Fine rounds did not improve the coarse layout");
    assert(first.cell.every((cell, i) => cell === again.cell[i]), "Identical seeded calls are not deterministic");
    lines.push("PASS deterministic seeded results with a shared device and a bounded final stage");

    // A fresh dispatch has no dirty-window history. It must agree that the
    // previous result has no more improvements in any of the four tilings.
    const settled = await assign(points, { ...options, init: first.cell, maxStride: 1 });
    assert(settled.converged && settled.rounds === 1 && settled.cost === first.cost,
        "Skipping clean windows missed an improvement");
    const displaced = first.cell.slice();
    [displaced[0], displaced[1]] = [displaced[1], displaced[0]];
    const untouched = await assign(points, { ...options, init: displaced, maxStride: 1, finalRounds: 0 });
    assert(untouched.cell.every((cell, i) => cell === displaced[i]), "Stride cap did not skip all coarse stages");
    const refined = await assign(points, { ...options, preset: "fast", init: displaced, maxStride: 4, ratio: 2 });
    assert(refined.cost < untouched.cost && refined.converged, "Warm start did not improve a displaced layout");
    const ties = await assign(new Float32Array(50), { device, preset: "fast", seed: 2 });
    assert(ties.rounds === 1 && ties.converged && ties.cost === 100, "Coincident points triggered spurious moves");
    lines.push("PASS warm starts, stride caps, convergence recheck and coincident points");

    const frames = [];
    const movie = await assign(points, { ...options, onStage: frame => frames.push(frame) });
    assert(frames[0].stride === null && frames.some(f => f.stride?.[0] > 1), "Missing shuffle or coarse stage");
    assert(frames.at(-1).round === movie.rounds && frames.at(-1).xy.every((v, i) => v === first.xy[i]),
        "Playback does not end at the normal solver result");
    assert(frames[0].xy.some((v, i) => v !== movie.xy[i]), "Playback overwrote the shuffled frame");
    lines.push("PASS animation snapshots preserve normal solver results");
};

try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter available");
    const device = await adapter.requestDevice();
    const errors = [];
    device.addEventListener("uncapturederror", event => errors.push(event.error.message));
    try {
        await tests(device);
        assert(errors.length === 0, errors.join("\n"));
    } finally {
        device.destroy();
    }
    report.textContent = lines.join("\n");
    report.dataset.status = "passed";
} catch (error) {
    report.textContent = [...lines, `FAIL ${error.message}`].join("\n");
    report.dataset.status = "failed";
    throw error;
}
