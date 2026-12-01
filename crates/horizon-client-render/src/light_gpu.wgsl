// One relaxation pass of `light.rs`'s flood fill: a cell keeps the maximum of
// its own level and what each open neighbour passes to it, the neighbour's
// level less the dampening of the cell entered (at least 1). The CPU's queue
// walk reaches the maximum over all paths, so passes to the fixed point give
// the same light whatever order they run in; 15 passes settle it, the most a
// level-15 source travels (it loses at least 1 per entry).

struct Params {
    h: u32,
    types: u32,
    // 48 * 48, the cells of one layer.
    columns: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<u32>;
@group(0) @binding(2) var<storage, read> present: array<u32>;
@group(0) @binding(3) var<storage, read> masks: array<u32>;
@group(0) @binding(4) var<storage, read> l_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> l_out: array<u32>;

const W: u32 = 48u;

// `block_masks[a * types + b]`, bit `dir` (`light.rs` `packed_blocked`): set
// when no light crosses from cell type `a` into cell type `b`.
fn blocked(a: u32, b: u32, dir: u32) -> bool {
    return (masks[(a >> 4u) * params.types + (b >> 4u)] & (1u << dir)) != 0u;
}

// What `p` takes from its neighbour `q` across `dir` (the direction q -> p).
fn from_neighbour(p: u32, q: u32, dir: u32) -> u32 {
    let level = l_in[q];
    if level <= 1u {
        return 0u;
    }
    let damp = max(states[p] & 15u, 1u);
    if level <= damp || blocked(states[q], states[p], dir) {
        return 0u;
    }
    return level - damp;
}

@compute @workgroup_size(8, 8, 2)
fn relax(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let z = id.y;
    let y = id.z;
    if x >= W || z >= W || y >= params.h {
        return;
    }
    let col = z * W + x;
    let p = y * params.columns + col;
    var level = l_in[p];
    // Down and up cross any column. The direction is the one from the
    // neighbour to this cell: 0 down, 1 up, 2 north, 3 south, 4 west, 5 east.
    if y > 0u {
        level = max(level, from_neighbour(p, p - params.columns, 1u));
    }
    if y + 1u < params.h {
        level = max(level, from_neighbour(p, p + params.columns, 0u));
    }
    // The sides cross only into lit columns (`present`, checked on the
    // destination as the CPU does).
    if z > 0u && present[col - W] != 0u {
        level = max(level, from_neighbour(p, p - W, 3u));
    }
    if z + 1u < W && present[col + W] != 0u {
        level = max(level, from_neighbour(p, p + W, 2u));
    }
    if x > 0u && present[col - 1u] != 0u {
        level = max(level, from_neighbour(p, p - 1u, 5u));
    }
    if x + 1u < W && present[col + 1u] != 0u {
        level = max(level, from_neighbour(p, p + 1u, 4u));
    }
    l_out[p] = level;
}
