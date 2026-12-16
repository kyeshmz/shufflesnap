const lanes = 64u;
const capacity = 145u; // 12 × 12 plus the augmenting path's sentinel column

struct Phase {
    xOffset: u32,
    yOffset: u32,
    xCount: u32,
    count: u32,
    xStride: u32,
    yStride: u32,
    width: u32,
    tolerance: f32,
    pitch: vec2f,
}

@group(0) @binding(0) var<storage, read> points: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> occupancy: array<i32>;
@group(0) @binding(2) var<storage, read> axes: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> changed: atomic<u32>;
@group(0) @binding(4) var<uniform> phase: Phase;

var<workgroup> cells: array<u32, capacity>;
var<workgroup> centers: array<vec2f, capacity>;
var<workgroup> occupants: array<i32, capacity>;
var<workgroup> sourceColumns: array<u32, capacity>;
var<workgroup> cellCount: u32;
var<workgroup> pointCount: u32;
var<workgroup> origin: vec2f;

var<workgroup> rowPotential: array<f32, capacity>;
var<workgroup> colPotential: array<f32, capacity>;
var<workgroup> slack: array<f32, capacity>;
var<workgroup> used: array<u32, capacity>;
var<workgroup> matched: array<u32, capacity>;
var<workgroup> predecessor: array<u32, capacity>;
var<workgroup> minimum: array<f32, lanes>;
var<workgroup> candidate: array<u32, lanes>;
var<workgroup> winningColumn: u32;

@compute @workgroup_size(lanes)
fn solveWindow(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) lane: u32,
) {
    let window = group.y * groups.x + group.x;
    if window >= phase.count {
        return;
    }
    let x = axes[phase.xOffset + window % phase.xCount];
    let y = axes[phase.yOffset + window / phase.xCount];

    if lane == 0 {
        cellCount = 0;
        pointCount = 0;
        origin = vec2f(f32(x.x), f32(y.x)) * phase.pitch;
        for (var row = 0u; row < y.y; row++) {
            for (var col = 0u; col < x.y; col++) {
                let index = (y.x + row * phase.yStride) * phase.width + x.x + col * phase.xStride;
                let occupant = occupancy[index];
                if occupant == -2 {
                    continue;
                }
                cellCount++;
                cells[cellCount] = index;
                centers[cellCount] = vec2f(f32(col * phase.xStride), f32(row * phase.yStride)) * phase.pitch;
                if occupant >= 0 {
                    pointCount++;
                    occupants[pointCount] = occupant;
                    sourceColumns[pointCount] = cellCount;
                }
            }
        }
    }
    let columns = workgroupUniformLoad(&cellCount);
    let rows = workgroupUniformLoad(&pointCount);
    if columns < 2 || rows == 0 {
        return;
    }
    for (var j = lane; j <= columns; j += lanes) {
        rowPotential[j] = 0;
        colPotential[j] = 0;
        matched[j] = 0;
    }
    workgroupBarrier();

    // Rectangular Hungarian algorithm. Each lane tracks the cheapest path
    // to its columns; the workgroup picks the next column together.
    for (var row = 1u; row <= rows; row++) {
        for (var j = lane; j <= columns; j += lanes) {
            used[j] = 0;
            slack[j] = 3.0e38;
        }
        if lane == 0 {
            matched[0] = row;
        }
        workgroupBarrier();
        var current = 0u;
        loop {
            let source = matched[current];
            let p = points[u32(occupants[source])] - origin;
            if lane == 0 {
                used[current] = 1;
            }
            workgroupBarrier();

            var best = 3.0e38;
            var bestColumn = capacity;
            for (var j = lane + 1; j <= columns; j += lanes) {
                if used[j] == 0 {
                    let center = centers[j];
                    // Subtract the row constant |p|² before the dual updates.
                    let cost = dot(center, center - 2.0 * p) - rowPotential[source] - colPotential[j];
                    if cost < slack[j] {
                        slack[j] = cost;
                        predecessor[j] = current;
                    }
                    if slack[j] < best {
                        best = slack[j];
                        bestColumn = j;
                    }
                }
            }
            minimum[lane] = best;
            candidate[lane] = bestColumn;
            workgroupBarrier();
            for (var step = lanes / 2; step > 0; step /= 2) {
                if lane < step {
                    let other = lane + step;
                    if minimum[other] < minimum[lane] ||
                        (minimum[other] == minimum[lane] && candidate[other] < candidate[lane]) {
                        minimum[lane] = minimum[other];
                        candidate[lane] = candidate[other];
                    }
                }
                workgroupBarrier();
            }
            let delta = minimum[0];
            for (var j = lane; j <= columns; j += lanes) {
                if used[j] != 0 {
                    rowPotential[matched[j]] += delta;
                    colPotential[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            if lane == 0 {
                winningColumn = candidate[0];
            }
            current = workgroupUniformLoad(&winningColumn);
            // matched[] is constant during this search, so all lanes exit together.
            if workgroupUniformLoad(&matched[current]) == 0 {
                break;
            }
        }
        if lane == 0 {
            while current != 0 {
                let previous = predecessor[current];
                matched[current] = matched[previous];
                current = previous;
            }
        }
        workgroupBarrier();
    }

    if lane == 0 {
        var gain = 0.0;
        var magnitude = 0.0;
        for (var j = 1u; j <= columns; j++) {
            let row = matched[j];
            if row == 0 || sourceColumns[row] == j {
                continue;
            }
            let p = points[u32(occupants[row])] - origin;
            let old = centers[sourceColumns[row]];
            let next = centers[j];
            let change = (old - next) * (old + next - 2.0 * p);
            gain += change.x + change.y;
            magnitude += abs(change.x) + abs(change.y);
        }
        if gain > phase.tolerance * magnitude {
            for (var j = 1u; j <= columns; j++) {
                let row = matched[j];
                if row == 0 {
                    occupancy[cells[j]] = -1;
                } else {
                    occupancy[cells[j]] = occupants[row];
                }
            }
            atomicStore(&changed, 1u);
        }
    }
}
