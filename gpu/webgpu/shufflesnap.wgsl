override lanes: u32 = 64; // One lane per window cell, rounded up to a multiple of 32.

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
    tiling: u32,
}

@group(0) @binding(0) var<storage, read> points: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> occupancy: array<i32>;
@group(0) @binding(2) var<storage, read> axes: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> changed: atomic<u32>;
@group(0) @binding(4) var<uniform> phase: Phase;
@group(0) @binding(5) var<storage, read_write> seen: array<u32>;

struct Step {
    column: u32,
    row: u32,
    distance: f32,
    price: f32,
}

var<workgroup> ids: array<i32, lanes>;
var<workgroup> positions: array<vec2f, lanes>;
var<workgroup> centers: array<vec2f, lanes>;
var<workgroup> offset: vec2f;
var<workgroup> dirty: atomic<u32>;
var<workgroup> matched: array<u32, lanes>;
var<workgroup> roots: array<u32, lanes>;
var<workgroup> rootCount: u32;
var<workgroup> predecessor: array<u32, lanes>;
var<workgroup> candidates: array<Step, lanes>;
var<workgroup> winner: Step;
var<workgroup> contributions: array<vec2f, lanes>;
var<workgroup> accept: u32;

// Prefer a free column on a tie to avoid long paths through coincident points.
fn better(a: Step, b: Step) -> bool {
    if a.distance != b.distance { return a.distance < b.distance; }
    if (a.row == lanes) != (b.row == lanes) { return a.row == lanes; }
    return a.column < b.column;
}

fn cheapest(lane: u32, candidate: Step) -> Step {
    candidates[lane] = candidate;
    workgroupBarrier();
    let groups = lanes / 8;
    if lane < groups {
        var best = candidate;
        for (var i = lane + groups; i < lanes; i += groups) {
            let other = candidates[i];
            if better(other, best) { best = other; }
        }
        candidates[lane] = best;
    }
    workgroupBarrier();
    if lane == 0 {
        var best = candidates[0];
        for (var i = 1u; i < groups; i++) {
            let other = candidates[i];
            if better(other, best) { best = other; }
        }
        winner = best;
    }
    return workgroupUniformLoad(&winner);
}

@compute @workgroup_size(lanes)
fn solveWindow(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) lane: u32,
) {
    let window = group.y * groups.x + group.x;
    if window >= phase.count { return; }
    let x = axes[phase.xOffset + window % phase.xCount];
    let y = axes[phase.yOffset + window / phase.xCount];
    let count = x.y * y.y;
    let delta = vec2u(lane % x.y * phase.xStride, lane / x.y * phase.yStride);
    let index = (y.x + delta.y) * phase.width + x.x + delta.x;
    var id = -2;
    if lane < count { id = occupancy[index]; }
    let usable = id != -2;
    if phase.tiling != 0 {
        // Windows within a dispatch are disjoint. A move invalidates all four
        // shifted tilings at its cell; unchanged cells keep their solved bits.
        if usable && (seen[index] & phase.tiling) == 0 {
            atomicStore(&dirty, 1u);
            seen[index] |= phase.tiling;
        }
        workgroupBarrier();
        if lane == 0 { rootCount = atomicLoad(&dirty); }
        if workgroupUniformLoad(&rootCount) == 0 { return; }
    }

    ids[lane] = id;
    let center = vec2f(delta) * phase.pitch;
    centers[lane] = center;
    var point = vec2f(0);
    if id >= 0 {
        point = points[u32(id)] - vec2f(f32(x.x), f32(y.x)) * phase.pitch;
    }
    positions[lane] = point;
    workgroupBarrier();

    // With every usable cell occupied, a common translation changes the cost
    // by a constant. Centering the displacement field gives better initial duals.
    if lane == 0 {
        var total = vec2f(0);
        var rows = 0u;
        for (var j = 0u; j < count; j++) {
            if ids[j] == -1 { rows = 0; break; }
            if ids[j] >= 0 {
                total += positions[j] - centers[j];
                rows++;
            }
        }
        if rows > 0 { offset = total / f32(rows); }
    }
    workgroupBarrier();

    // Rows already on a cheapest column form a feasible partial matching.
    // Only the remaining rows need shortest augmenting paths.
    var own = id >= 0;
    if own {
        let p = point - offset;
        let cost = dot(center, center - 2.0 * p);
        for (var j = 0u; j < count; j++) {
            let other = centers[j];
            if ids[j] != -2 && dot(other, other - 2.0 * p) < cost {
                own = false;
                break;
            }
        }
    }
    matched[lane] = select(lanes, lane, own);
    workgroupBarrier();
    if lane == 0 {
        rootCount = 0;
        for (var j = 0u; j < count; j++) {
            if ids[j] >= 0 && matched[j] == lanes {
                roots[rootCount] = j;
                rootCount++;
            }
        }
    }
    let searches = workgroupUniformLoad(&rootCount);
    if searches == 0 { return; }

    var price = 0.0;
    for (var k = 0u; k < searches; k++) {
        let root = roots[k];
        let p = positions[root] - offset;
        var distance = dot(center, center - 2.0 * p) - price;
        var visited = false;
        var previous = lanes;
        var last: Step;
        loop {
            let value = select(3.0e38, distance, usable && !visited);
            last = cheapest(lane, Step(lane, matched[lane], value, price));
            if last.row == lanes { break; }
            visited = visited || lane == last.column;
            // The matched edge is tight. Subtract its reduced cost instead of
            // maintaining a separate row potential at every step.
            let q = positions[last.row] - offset;
            let base = centers[last.column];
            let baseCost = dot(base, base - 2.0 * q) - last.price;
            let cost = dot(center, center - 2.0 * q) - price;
            let path = last.distance + (cost - baseCost);
            if !visited && path < distance {
                distance = path;
                previous = last.column;
            }
        }
        if visited { price += distance - last.distance; }
        predecessor[lane] = previous;
        workgroupBarrier();
        if lane == 0 {
            var j = last.column;
            while predecessor[j] != lanes {
                matched[j] = matched[predecessor[j]];
                j = predecessor[j];
            }
            matched[j] = root;
        }
        workgroupBarrier();
    }

    let row = matched[lane];
    var next = -1;
    if row != lanes {
        next = ids[row];
        let old = centers[row];
        let gain = (old - center) * (old + center - 2.0 * positions[row]);
        contributions[lane] = vec2f(gain.x + gain.y, abs(gain.x) + abs(gain.y));
    }
    workgroupBarrier();
    if lane == 0 {
        var sum = vec2f(0);
        for (var j = 0u; j < count; j++) { sum += contributions[j]; }
        if sum.x > phase.tolerance * sum.y {
            accept = 1;
            if phase.tiling != 0 { atomicStore(&changed, 1u); }
        }
    }
    workgroupBarrier();
    if accept != 0 && usable && next != id {
        occupancy[index] = next;
        if phase.tiling != 0 { seen[index] = 0; }
    }
}

// On software adapters, emulating barriers costs more than the arithmetic for
// 5x5 windows. Give each invocation its own window and use a bitset for visits.
const size = 25u;

@compute @workgroup_size(lanes)
fn solveSmall(@builtin(global_invocation_id) thread: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let window = thread.y * groups.x * lanes + thread.x;
    if window >= phase.count { return; }
    let x = axes[phase.xOffset + window % phase.xCount];
    let y = axes[phase.yOffset + window / phase.xCount];
    let origin = vec2f(f32(x.x), f32(y.x)) * phase.pitch;
    var occupants: array<i32, size>;
    var cells: array<u32, size>;
    var pos: array<vec2f, size>;
    var coords: array<vec2f, size>;
    var assignment: array<u32, size>;
    var price: array<f32, size>;
    var shift = vec2f(0);
    var count = 0u;
    var needsSolve = phase.tiling == 0;
    var square = true;
    for (var b = 0u; b < y.y; b++) {
        for (var a = 0u; a < x.y; a++) {
            let index = (y.x + b * phase.yStride) * phase.width + x.x + a * phase.xStride;
            let id = occupancy[index];
            if id == -2 { continue; }
            if phase.tiling != 0 && (seen[index] & phase.tiling) == 0 {
                needsSolve = true;
                seen[index] |= phase.tiling;
            }
            occupants[count] = id;
            cells[count] = index;
            let center = vec2f(f32(a * phase.xStride), f32(b * phase.yStride)) * phase.pitch;
            coords[count] = center;
            if id >= 0 {
                let p = points[u32(id)] - origin;
                pos[count] = p;
                shift += p - center;
            } else {
                square = false;
            }
            assignment[count] = size;
            count++;
        }
    }
    if !needsSolve || count < 2 { return; }
    shift = select(vec2f(0), shift / f32(count), square);

    var previous: array<u32, size>;
    var dist: array<f32, size>;
    for (var root = 0u; root < count; root++) {
        if occupants[root] < 0 { continue; }
        var prev = size;
        var row = root;
        var visited = 0u;
        var extra = 0.0;
        loop {
            let p = pos[row] - shift;
            var best = 3.0e38;
            var col = size;
            for (var i = 0u; i < count; i++) {
                if (visited & (1u << i)) != 0 { continue; }
                let c = coords[i];
                let cost = dot(c, c - 2.0 * p) - price[i] + extra;
                if prev == size || cost < dist[i] {
                    dist[i] = cost;
                    previous[i] = prev;
                }
                if dist[i] < best || (dist[i] == best && assignment[i] == size) {
                    best = dist[i];
                    col = i;
                }
            }
            row = assignment[col];
            if row == size {
                while visited != 0 {
                    let j = firstTrailingBit(visited);
                    visited &= visited - 1;
                    price[j] += dist[j] - best;
                }
                while previous[col] != size {
                    assignment[col] = assignment[previous[col]];
                    col = previous[col];
                }
                assignment[col] = root;
                break;
            }
            visited |= 1u << col;
            prev = col;
            let c = coords[col];
            extra = best - (dot(c, c - 2.0 * (pos[row] - shift)) - price[col]);
        }
    }
    var sum = vec2f(0);
    for (var j = 0u; j < count; j++) {
        let row = assignment[j];
        if row == size || row == j { continue; }
        let old = coords[row];
        let gain = (old - coords[j]) * (old + coords[j] - 2.0 * pos[row]);
        sum += vec2f(gain.x + gain.y, abs(gain.x) + abs(gain.y));
    }
    if sum.x > phase.tolerance * sum.y {
        for (var j = 0u; j < count; j++) {
            if assignment[j] == j { continue; }
            var id = -1;
            if assignment[j] != size { id = occupants[assignment[j]]; }
            occupancy[cells[j]] = id;
            if phase.tiling != 0 { seen[cells[j]] = 0; }
        }
        if phase.tiling != 0 { atomicStore(&changed, 1u); }
    }
}
