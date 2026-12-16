const presets = { fast: 5, balanced: 8, quality: 12 };
const phaseBytes = 48;
const shaderUrl = new URL("./shufflesnap.wgsl", import.meta.url);
const pipelines = new WeakMap();

function prepare(xy, { width, height, mask, pitch, normalize, seed, init, storageLimit }) {
    if (!xy || !Number.isInteger(xy.length) || xy.length < 2 || xy.length % 2 !== 0) {
        throw new TypeError("Expected at least one interleaved (x, y) pair");
    }
    const count = xy.length / 2;
    const automatic = width === undefined && height === undefined && mask === undefined;
    if (automatic) {
        width = Math.ceil(Math.sqrt(count));
        height = Math.ceil(count / width);
    }
    const size = width * height;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
        size > 0x7fff_ffff || (mask !== undefined && mask?.length !== size)) {
        throw new RangeError("Invalid grid dimensions or mask length");
    }
    if (size * 4 > storageLimit || xy.length * 4 > storageLimit) {
        throw new RangeError("The grid exceeds this WebGPU device's buffer limits");
    }
    if (pitch?.length !== 2 || !Array.from(pitch).every(value => Number.isFinite(value) && value > 0) ||
        !["none", "fit", "bbox"].includes(normalize)) {
        throw new RangeError("Expected positive x/y pitches and normalization of 'none', 'fit' or 'bbox'");
    }
    const usable = new Int32Array(size);
    const occupancy = new Int32Array(size).fill(-2);
    const gridMin = [Infinity, Infinity];
    const gridMax = [-Infinity, -Infinity];
    let cellCount = 0;
    const lastRowLength = count - width * (height - 1);
    const lastRowStart = Math.floor((width - lastRowLength) / 2);
    for (let i = 0; i < size; i++) {
        const x = i % width;
        const y = Math.floor(i / width);
        if (mask !== undefined && !mask[i]) continue;
        if (automatic && y === height - 1 && (x < lastRowStart || x >= lastRowStart + lastRowLength)) continue;
        usable[cellCount++] = i;
        occupancy[i] = -1;
        const gx = x * pitch[0];
        const gy = y * pitch[1];
        gridMin[0] = Math.min(gridMin[0], gx);
        gridMin[1] = Math.min(gridMin[1], gy);
        gridMax[0] = Math.max(gridMax[0], gx);
        gridMax[1] = Math.max(gridMax[1], gy);
    }
    if (cellCount < count) throw new RangeError("Not enough usable grid cells");
    if (gridMax.some(value => value > 1e15 || !Number.isFinite(value)) ||
        Array.from(pitch).some(value => value > 1e15 || Math.fround(value) === 0)) {
        throw new RangeError("Grid coordinates exceed the WebGPU float range");
    }

    const min = [Infinity, Infinity];
    const max = [-Infinity, -Infinity];
    for (let i = 0; i < xy.length; i++) {
        const value = xy[i];
        if (!Number.isFinite(value)) throw new RangeError("Point coordinates must be finite");
        const axis = i % 2;
        min[axis] = Math.min(min[axis], value);
        max[axis] = Math.max(max[axis], value);
    }
    const extents = max.map((value, axis) => value - min[axis]);
    const gridExtents = gridMax.map((value, axis) => value - gridMin[axis]);
    const fitScale = Math.min(...extents.map((extent, axis) => extent > 0 ? gridExtents[axis] / extent : Infinity));
    const points = new Float32Array(xy.length);
    for (let i = 0; i < xy.length; i++) {
        const axis = i % 2;
        const extent = extents[axis];
        const fraction = extent === 0 ? 0.5 : (xy[i] - min[axis]) / extent;
        let value = xy[i];
        if (normalize === "bbox") value = gridMin[axis] + fraction * gridExtents[axis];
        if (normalize === "fit") {
            const midpoint = gridMin[axis] + gridExtents[axis] / 2;
            value = midpoint + (fraction - 0.5) * extent * (Number.isFinite(fitScale) ? fitScale : 1);
        }
        if (!Number.isFinite(value) || Math.abs(value) > 1e15) {
            throw new RangeError("Normalized point coordinates exceed the WebGPU float range");
        }
        points[i] = value;
    }

    if (init !== undefined) {
        if (init?.length !== count) throw new RangeError("Expected one starting cell per point");
        for (let i = 0; i < count; i++) {
            const cell = init[i];
            if (!Number.isInteger(cell) || cell < 0 || cell >= cellCount || occupancy[usable[cell]] !== -1) {
                throw new RangeError("Starting cells must be distinct usable cell indices");
            }
            occupancy[usable[cell]] = i;
        }
    } else {
        // Partial Fisher–Yates shuffle; unselected usable cells stay empty.
        let state = seed >>> 0;
        for (let i = 0; i < count; i++) {
            state = (state + 0x6d2b79f5) | 0;
            let bits = Math.imul(state ^ (state >>> 15), 1 | state);
            bits = (bits + Math.imul(bits ^ (bits >>> 7), 61 | bits)) ^ bits;
            const random = ((bits ^ (bits >>> 14)) >>> 0) / 4294967296;
            const j = i + Math.floor(random * (cellCount - i));
            const selected = usable[j];
            usable[j] = usable[i];
            usable[i] = selected;
            occupancy[selected] = i;
        }
    }
    return { width, height, points, occupancy };
}

function strideSequence(length, window, ratio) {
    let stride = 1;
    while (window * stride < length) stride *= 2;
    const strides = [];
    while (stride > 1 + 1e-9) {
        strides.push(Math.round(stride));
        stride /= ratio;
    }
    return strides;
}

function buildPhases(width, height, pitch, window, ratio, maxStride, tolerance, alignment, storageLimit) {
    const phases = [];
    const axes = [];
    const axisRanges = new Map();
    function axis(length, stride, shift) {
        const key = `${length}/${stride}/${shift}`;
        if (axisRanges.has(key)) return axisRanges.get(key);
        const offset = axes.length / 2;
        for (let residue = 0; residue < Math.min(stride, length); residue++) {
            const slots = Math.ceil((length - residue) / stride);
            // The first full tile starts at +shift, even for odd window sizes.
            for (let start = shift ? shift - window : 0; start < slots; start += window) {
                const first = Math.max(0, start);
                const end = Math.min(slots, start + window);
                if (end <= first) continue;
                if ((axes.length + 2) * 4 > storageLimit) {
                    throw new RangeError("The grid exceeds this WebGPU device's buffer limits");
                }
                axes.push(residue + first * stride, end - first);
            }
        }
        const range = [offset, axes.length / 2 - offset];
        axisRanges.set(key, range);
        return range;
    }
    const xs = strideSequence(width, window, ratio);
    const ys = strideSequence(height, window, ratio);
    const stages = [];
    for (let i = 0; i < Math.max(xs.length, ys.length); i++) {
        const sx = xs[i] ?? 1;
        const sy = ys[i] ?? 1;
        if (Math.max(sx, sy) > maxStride) continue;
        const last = stages.at(-1);
        if ((sx !== 1 || sy !== 1) && (!last || last[0] !== sx || last[1] !== sy)) stages.push([sx, sy]);
    }
    stages.push([1, 1]);
    const half = Math.floor(window / 2);
    for (const [sx, sy] of stages) {
        for (const [dx, dy] of [[0, 0], [0, half], [half, 0], [half, half]]) {
            const [xo, nx] = axis(width, sx, dx);
            const [yo, ny] = axis(height, sy, dy);
            phases.push({ integers: [xo, yo, nx, nx * ny, sx, sy, width], windows: nx * ny });
        }
    }
    const step = Math.ceil(phaseBytes / alignment) * alignment;
    const parameters = new ArrayBuffer(phases.length * step);
    phases.forEach(({ integers }, i) => {
        new Uint32Array(parameters, i * step, 7).set(integers);
        new Float32Array(parameters, i * step + 28, 3).set([tolerance, ...pitch]);
        // Four bits record which stride-one tilings have seen each cell since it last moved.
        if (i >= phases.length - 4) new Uint32Array(parameters, i * step + 40, 1)[0] = 1 << (i % 4);
    });
    return { phases, axes: Uint32Array.from(axes), parameters, step };
}

async function getPipeline(device, window) {
    if (!pipelines.has(device)) {
        const compiled = (async () => {
            const response = await fetch(shaderUrl);
            if (!response.ok) throw new Error(`Could not load the ShuffleSnap shader: HTTP ${response.status}`);
            const module = device.createShaderModule({ code: await response.text(), label: "ShuffleSnap WGSL" });
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter(message => message.type === "error");
            if (errors.length) {
                throw new Error(errors.map(error => `WGSL ${error.lineNum}:${error.linePos}: ${error.message}`).join("\n"));
            }
            const bindings = ["read-only-storage", "storage", "read-only-storage", "storage", "uniform", "storage"];
            const layout = device.createBindGroupLayout({
                entries: bindings.map((type, binding) => ({
                    binding,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: binding === 4 ? { type, hasDynamicOffset: true, minBindingSize: phaseBytes } : { type },
                })),
            });
            return { layout, module, variants: new Map() };
        })();
        pipelines.set(device, compiled);
        compiled.catch(() => pipelines.delete(device));
    }
    const { layout, module, variants } = await pipelines.get(device);
    const serial = window === presets.fast && device.adapterInfo?.isFallbackAdapter;
    const lanes = Math.ceil(window * window / 32) * 32;
    if (!variants.has(window)) {
        const pipeline = device.createComputePipelineAsync({
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module, entryPoint: serial ? "solveSmall" : "solveWindow", constants: { lanes } },
        });
        variants.set(window, pipeline);
        pipeline.catch(() => variants.delete(window));
    }
    return { layout, pipeline: await variants.get(window), windowsPerGroup: serial ? lanes : 1 };
}

/**
 * Assign interleaved 2D points to grid cells. See README.md for inputs and result fields.
 */
export async function assign(xy, {
    width, height, mask, pitch = [1, 1], normalize = "bbox", seed = 0, init,
    preset = "balanced", ratio = Math.SQRT2, maxStride, finalRounds, tolerance = 1e-6, device, onStage,
} = {}) {
    if (onStage !== undefined && typeof onStage !== "function") throw new TypeError("Expected an onStage function");
    if (!Object.hasOwn(presets, preset) || !Number.isFinite(ratio) || ratio < 1.01 ||
        !Number.isInteger(seed) || seed < 0 || seed > 0xffff_ffff ||
        (maxStride !== undefined && (!Number.isSafeInteger(maxStride) || maxStride < 1 || init === undefined)) ||
        (finalRounds !== undefined && (!Number.isSafeInteger(finalRounds) || finalRounds < 0)) ||
        !Number.isFinite(tolerance) || tolerance < 0 || tolerance >= 1) {
        throw new RangeError("Invalid assignment options (maxStride requires an explicit init)");
    }
    const window = presets[preset];
    const ownsDevice = device === undefined;
    if (ownsDevice) {
        const adapter = await globalThis.navigator?.gpu?.requestAdapter();
        if (!adapter) throw new Error("ShuffleSnap requires a WebGPU adapter in a secure context");
        device = await adapter.requestDevice();
    }
    const buffers = [];
    try {
        const storageLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
        const grid = prepare(xy, { width, height, mask, pitch, normalize, seed, init, storageLimit });
        const { points, occupancy } = grid;
        const { layout, pipeline, windowsPerGroup } = await getPipeline(device, window);
        const { phases, axes, parameters, step } = buildPhases(
            grid.width, grid.height, pitch, window, ratio, maxStride ?? Infinity, tolerance,
            device.limits.minUniformBufferOffsetAlignment, storageLimit,
        );
        if (parameters.byteLength > device.limits.maxBufferSize) {
            throw new RangeError("The grid exceeds this WebGPU device's buffer limits");
        }
        function buffer(size, usage, data) {
            const gpu = device.createBuffer({ size, usage: data ? usage | GPUBufferUsage.COPY_DST : usage });
            buffers.push(gpu);
            if (data) device.queue.writeBuffer(gpu, 0, data);
            return gpu;
        }
        const storage = GPUBufferUsage.STORAGE;
        const pointBuffer = buffer(points.byteLength, storage, points);
        const cells = buffer(occupancy.byteLength, storage | GPUBufferUsage.COPY_SRC, occupancy);
        const axisBuffer = buffer(axes.byteLength, storage, axes);
        const changed = buffer(4, storage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
        const uniforms = buffer(parameters.byteLength, GPUBufferUsage.UNIFORM, parameters);
        const seen = buffer(occupancy.byteLength, storage);
        const flag = buffer(4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        const output = buffer(occupancy.byteLength, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        const bindGroup = device.createBindGroup({
            layout,
            entries: [pointBuffer, cells, axisBuffer, changed, uniforms, seen].map((buffer, binding) => ({
                binding, resource: binding === 4 ? { buffer, size: phaseBytes } : { buffer },
            })),
        });
        const limit = device.limits.maxComputeWorkgroupsPerDimension;
        function dispatch(encoder, start, end) {
            if (start === end) return;
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            for (let i = start; i < end; i++) {
                const groups = Math.ceil(phases[i].windows / windowsPerGroup);
                if (groups > limit ** 2) throw new RangeError("The grid exceeds this WebGPU device's dispatch limits");
                pass.setBindGroup(0, bindGroup, [i * step]);
                const rows = Math.ceil(groups / limit);
                pass.dispatchWorkgroups(Math.ceil(groups / rows), rows);
            }
            pass.end();
        }

        const fine = phases.length - 4;
        const count = points.length / 2;
        let encoder = device.createCommandEncoder();
        let rounds = 0;
        let converged = false;
        function snapshot(stride) {
            const xy = new Int32Array(points.length);
            for (let i = 0; i < occupancy.length; i++) {
                const point = occupancy[i];
                if (point < 0) continue;
                xy[2 * point] = i % grid.width;
                xy[2 * point + 1] = Math.floor(i / grid.width);
            }
            onStage({ xy, stride, round: rounds });
        }
        async function readCells() {
            encoder.copyBufferToBuffer(cells, 0, output, 0, occupancy.byteLength);
            device.queue.submit([encoder.finish()]);
            await output.mapAsync(GPUMapMode.READ);
            occupancy.set(new Int32Array(output.getMappedRange()));
            output.unmap();
        }
        if (onStage) {
            snapshot(null);
            for (let start = 0; start < fine; start += 4) {
                dispatch(encoder, start, start + 4);
                await readCells();
                snapshot(phases[start].integers.slice(4, 6));
                encoder = device.createCommandEncoder();
            }
        } else {
            dispatch(encoder, 0, fine);
        }
        while (finalRounds === undefined || rounds < finalRounds) {
            encoder.clearBuffer(changed);
            dispatch(encoder, fine, phases.length);
            encoder.copyBufferToBuffer(changed, 0, flag, 0, 4);
            if (onStage) await readCells();
            else device.queue.submit([encoder.finish()]);
            await flag.mapAsync(GPUMapMode.READ);
            converged = new Uint32Array(flag.getMappedRange())[0] === 0;
            flag.unmap();
            rounds++;
            if (onStage) snapshot([1, 1]);
            encoder = device.createCommandEncoder();
            if (converged) break;
        }
        if (!onStage) await readCells();

        const cell = new Int32Array(count).fill(-1);
        const coordinates = new Int32Array(points.length);
        let cost = 0;
        let cellIndex = 0;
        let assigned = 0;
        for (let i = 0; i < occupancy.length; i++) {
            const point = occupancy[i];
            if (point === -2) continue;
            if (point !== -1) {
                if (point < 0 || point >= count || cell[point] !== -1) {
                    throw new Error("WebGPU returned an invalid ShuffleSnap assignment");
                }
                const x = i % grid.width;
                const y = Math.floor(i / grid.width);
                cell[point] = cellIndex;
                coordinates[2 * point] = x;
                coordinates[2 * point + 1] = y;
                cost += (points[2 * point] - x * pitch[0]) ** 2 + (points[2 * point + 1] - y * pitch[1]) ** 2;
                assigned++;
            }
            cellIndex++;
        }
        if (assigned !== count) throw new Error("WebGPU did not assign every point");
        return { cell, xy: coordinates, cost, width: grid.width, height: grid.height, rounds, converged };
    } finally {
        for (const resource of buffers) resource.destroy();
        if (ownsDevice) device.destroy();
    }
}
