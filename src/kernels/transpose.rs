//! The two passes weight tying needs: `lm_head.val = transpose(embed.val)` after every update, and
//! `embed.grad += transpose(lm_head.grad)` before the optimizer reads it.
//!
//! Both are 16x16 tiled transposes over `f32`, one workgroup per tile of the source. The tile is
//! staged through `TILE + 1` floats of LDS per row, so the read is coalesced along the source row
//! and the write along the destination row: a naive `dst[j][i] = src[i][j]` would make one of the
//! two sides a stride-`rows` walk, which on this card costs more than the whole 393k-float pass.
//!
//! The element type is scalar on purpose. `hidden_dim` is a multiple of 4 and `vocab_size` is too,
//! so vec4 would fit today's shapes, but the transpose has nothing to gain from wider loads and the
//! scalar form applies to any `rows x cols` the tying of two tables can produce.
//!
//! `TRANSPOSE_WGSL` overwrites `dst`; `TRANSPOSE_ADD_WGSL` accumulates into it. The fold needs the
//! accumulating form because `embed.grad` already holds the rows the embedding scatter wrote for
//! the tokens in the batch, and the head's gradient has to land on top of them, not replace them.

/// Tile width both kernels are compiled at, in lanes per side. `transpose_grid` in the registry
/// derives the launch from this, so the two cannot drift apart silently.
pub(crate) const TRANSPOSE_TILE: usize = 16;

/// `dst[cols x rows] = src[rows x cols]`, `src` being a `rows x cols` row-major matrix.
pub(crate) const TRANSPOSE_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

const TILE: u32 = 16u;
// One float wider than a tile row: the extra float skews the row stride, so reading the tile by
// column walks different banks instead of the same one 16 times. A separate constant, because naga
// takes only a name in an array length, not an expression.
const TILE_STRIDE: u32 = 17u;

var<workgroup> tile: array<array<f32, TILE_STRIDE>, TILE>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let src_col = group_id.x * TILE + local_id.x;
    let src_row = group_id.y * TILE + local_id.y;
    if (src_row < u.rows && src_col < u.cols) {
        tile[local_id.y][local_id.x] = src[src_row * u.cols + src_col];
    }
    workgroupBarrier();

    // The write swaps the tile coordinates: a lane now owns one destination row, so consecutive
    // lanes write consecutive floats of `dst` while the read above was the coalesced side.
    let dst_row = group_id.x * TILE + local_id.y;
    let dst_col = group_id.y * TILE + local_id.x;
    if (dst_row < u.cols && dst_col < u.rows) {
        dst[dst_row * u.rows + dst_col] = tile[local_id.x][local_id.y];
    }
}
"#;

/// `dst[cols x rows] += src[rows x cols]`: the same pass, accumulating into the destination.
pub(crate) const TRANSPOSE_ADD_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

const TILE: u32 = 16u;
// One float wider than a tile row, skewed so a column read of the tile walks different banks.
const TILE_STRIDE: u32 = 17u;

var<workgroup> tile: array<array<f32, TILE_STRIDE>, TILE>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let src_col = group_id.x * TILE + local_id.x;
    let src_row = group_id.y * TILE + local_id.y;
    if (src_row < u.rows && src_col < u.cols) {
        tile[local_id.y][local_id.x] = src[src_row * u.cols + src_col];
    }
    workgroupBarrier();

    // One lane per destination element, so the read-modify-write of `dst` is never shared: the
    // scatter runs once per optimizer step, next to a full backward, and an atomic here would buy
    // nothing and lose the coalesced store.
    let dst_row = group_id.x * TILE + local_id.y;
    let dst_col = group_id.y * TILE + local_id.x;
    if (dst_row < u.cols && dst_col < u.rows) {
        let at = dst_row * u.rows + dst_col;
        dst[at] = dst[at] + tile[local_id.x][local_id.y];
    }
}
"#;
