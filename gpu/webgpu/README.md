# ShuffleSnap for WebGPU

This browser backend assigns 2D points to distinct grid cells using ShuffleSnap’s
strided windows and shifted tilings. Each workgroup solves one rectangular linear
assignment with a parallel Hungarian shortest-augmenting-path solver. Disjoint
windows run together, and stride-one rounds repeat until a round makes no changes.
This assigns an existing embedding to a grid; compute image features and a 2D
embedding separately.

## Try it

From the repository root:

```sh
python3 -m http.server 4181 --bind 127.0.0.1 --directory gpu/webgpu
```

Visit <http://localhost:4181/> in a browser with WebGPU. The example shows the
input and snapped grid side by side. For up to 50,000 points you can pause
and replay the actual solver stages, interpolated between passes. Automatic
playback respects reduced motion. You can also load a JSON array of `[x, y]`
pairs; the file stays in the browser. [Browser tests](http://localhost:4181/test.html)
compare the solver against the SciPy reference on masked rectangular fixtures,
check one-to-one assignments, and exercise seeded runs sharing one device.

## Use the backend

Serve `shufflesnap.mjs` and `shufflesnap.wgsl` from the same directory over
localhost or HTTPS. There is no build step or runtime package dependency.

```js
import { assign } from "./shufflesnap.mjs";

const points = new Float32Array([0.2, 1.1, -0.3, 0.5, 2.1, 3.7]);
const result = await assign(points);
const [column, row] = result.xy.subarray(0, 2);
```

Options:

| Option | Description |
| --- | --- |
| `width`, `height`, `mask` | Omit for a near-square grid with exactly one usable cell per point. For a custom grid pass both dimensions, and optionally a flat row-major mask (`true`/nonzero = usable). Extra usable cells may remain empty. |
| `pitch` | Distance between cell centers, `[x, y]`. Defaults to `[1, 1]`. |
| `normalize` | `"bbox"` (default) maps each input axis to the usable grid bounds. `"fit"` preserves aspect ratio. `"none"` uses the coordinates as given. |
| `preset` | `"fast"`, `"balanced"` (default), or `"quality"` use 5×5, 8×8, or 12×12 windows. |
| `ratio` | Geometric stride divisor (default `Math.SQRT2`, minimum `1.01`). |
| `seed`, `init` | Seed for a repeatable browser-side shuffle (default `0`), or explicit distinct initial indices into the row-major usable cells, one per point. |
| `maxStride` | Optional positive integer for warm starts with `init`. Skip coarse stages whose x or y stride exceeds this limit. `1` runs only the final stage. |
| `finalRounds` | Limit stride-one rounds; `0` runs only the coarse stages. When omitted, the final stage runs until it stops moving points. |
| `tolerance` | Ignore gains below this fraction of the sum of absolute move contributions (default `1e-6`). |
| `device` | Optional WebGPU device to reuse between calls. Without one, the backend creates and destroys its own device. |
| `onStage` | Optional synchronous callback receiving `{xy, stride, round}` at the initial shuffle (`stride: null`), after each coarse stride pair, and after each fine round (`round` starts at 1). Each `xy` is a separate interleaved snapshot. This enables animation at the cost of extra GPU readbacks; omit it for benchmarks and large datasets. |

`xy` is an interleaved `Int32Array` of `(column, row)` coordinates in input order.
`cell` is an `Int32Array` of indices into the row-major usable cells (excluding
masked positions). The result also includes `cost` (total squared displacement
in grid units), `width`, `height`, `rounds` (stride-one rounds executed), and
`converged` (a complete stride-one round made no accepted moves).

## Interactive updates

Reuse the device and the previous `cell` array when points move slightly. This
keeps the compiled pipeline and skips long-range searches. The following limits
the work to strides 4, 2 and 1 on large square grids, with up to three final
rounds. Use the full schedule after large changes to the embedding. Keep the
point order and grid fixed when reusing a layout.

```js
const next = await assign(updatedPoints, {
    device, preset: "fast", init: previous.cell,
    maxStride: 4, ratio: 2, finalRounds: 3,
});
```

The solver specializes the workgroup size per preset. Rows already occupying
a cheapest cell start matched in the parallel solver. On software WebGPU
adapters, `fast` solves independent windows per invocation to avoid the cost
of emulating workgroup barriers. In the final rounds the shader tracks which of
the four tilings has solved each cell since it last changed, so it can skip
unchanged windows. This adds four bytes of GPU storage per lattice position.
For timing, measure the awaited `assign` call on the same adapter and dataset;
report the first call separately because it includes shader compilation.

The shader uses 32-bit floats. Local ties and rounding can lead to different
assignments from the Python, CUDA, and Metal implementations. Each window solves
its own assignment; convergence does not certify a globally optimal grid.
The browser reports an error if it cannot obtain a WebGPU device or the problem
exceeds the device’s buffer or dispatch limits.
