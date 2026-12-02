//! Bit costs for rate-distortion decisions, in 1/256 bits.

use crate::consts::*;
use crate::transform::MAX_LEVEL;
use std::sync::OnceLock;

/// `-log2(p / 256) x 256` rounded, for p = 0 to 256 (p = 0 costs as 1).
/// Generated once from that formula; `bit_cost_table_is_the_formula`
/// checks it.
#[rustfmt::skip]
const BIT_COST_TABLE: [u32; 257] = [
    2048, 2048, 1792, 1642, 1536, 1454, 1386, 1329, 1280, 1236, 1198, 1162, 1130, 1101, 1073, 1048,
    1024, 1002, 980, 961, 942, 924, 906, 890, 874, 859, 845, 831, 817, 804, 792, 780,
    768, 757, 746, 735, 724, 714, 705, 695, 686, 676, 668, 659, 650, 642, 634, 626,
    618, 611, 603, 596, 589, 582, 575, 568, 561, 555, 548, 542, 536, 530, 524, 518,
    512, 506, 501, 495, 490, 484, 479, 474, 468, 463, 458, 453, 449, 444, 439, 434,
    430, 425, 420, 416, 412, 407, 403, 399, 394, 390, 386, 382, 378, 374, 370, 366,
    362, 358, 355, 351, 347, 343, 340, 336, 333, 329, 326, 322, 319, 315, 312, 309,
    305, 302, 299, 296, 292, 289, 286, 283, 280, 277, 274, 271, 268, 265, 262, 259,
    256, 253, 250, 247, 245, 242, 239, 236, 234, 231, 228, 226, 223, 220, 218, 215,
    212, 210, 207, 205, 202, 200, 197, 195, 193, 190, 188, 185, 183, 181, 178, 176,
    174, 171, 169, 167, 164, 162, 160, 158, 156, 153, 151, 149, 147, 145, 143, 140,
    138, 136, 134, 132, 130, 128, 126, 124, 122, 120, 118, 116, 114, 112, 110, 108,
    106, 104, 102, 101, 99, 97, 95, 93, 91, 89, 87, 86, 84, 82, 80, 78,
    77, 75, 73, 71, 70, 68, 66, 64, 63, 61, 59, 58, 56, 54, 53, 51,
    49, 48, 46, 44, 43, 41, 40, 38, 36, 35, 33, 32, 30, 28, 27, 25,
    24, 22, 21, 19, 18, 16, 15, 13, 12, 10, 9, 7, 6, 4, 3, 1,
    0,
];

/// [`BIT_COST_TABLE`] as a static: one copy, read at run time.
static BIT_COST: [u32; 257] = BIT_COST_TABLE;

/// The cost of a bool with probability `prob / 256` of being zero.
#[inline]
pub(crate) fn bit_cost(prob: u8, bit: bool) -> u32 {
    BIT_COST[if bit { 256 - prob as usize } else { prob as usize }]
}

/// The cost of tree-coded `value`.
pub(crate) fn tree_cost(tree: &[i8], probs: &[u8], value: u8) -> u32 {
    let mut path = [(0usize, false); 16];
    let n = crate::bool_encoder::tree_path(tree, value, &mut path);
    path[..n]
        .iter()
        .map(|&(node, bit)| bit_cost(probs[node >> 1], bit))
        .sum()
}

/// The token of a coefficient level (absolute value): 0 to 4 are DCT_0 to
/// DCT_4, 5 to 10 are dct_cat1 to dct_cat6.
#[inline]
pub(crate) fn token_of(level: u32) -> usize {
    match level {
        0..=4 => level as usize,
        5..=6 => 5,
        7..=10 => 6,
        11..=18 => 7,
        19..=34 => 8,
        35..=66 => 9,
        _ => 10,
    }
}

/// The end-of-block token's index in the cost tables.
pub(crate) const EOB: usize = 11;

/// Costs of the extra bits of each level (0 below 5), plus the sign bit for
/// every non-zero level.
const fn extra_and_sign(level: u32) -> u32 {
    if level == 0 {
        return 0;
    }
    let (probs, base): (&[u8], u32) = match level {
        0..=4 => (&[], level),
        5..=6 => (&PCAT1, 5),
        7..=10 => (&PCAT2, 7),
        11..=18 => (&PCAT3, 11),
        19..=34 => (&PCAT4, 19),
        35..=66 => (&PCAT5, 35),
        _ => (&PCAT6, 67),
    };
    let v = level - base;
    let n = probs.len();
    let mut extra = 0;
    let mut i = 0;
    while i < n {
        let bit = (v >> (n - 1 - i)) & 1 == 1;
        let p = probs[i] as usize;
        extra += BIT_COST_TABLE[if bit { 256 - p } else { p }];
        i += 1;
    }
    extra + 256
}

/// [`extra_and_sign`] of every level up to [`MAX_LEVEL`].
static EXTRA: [u16; MAX_LEVEL as usize + 1] = {
    let mut t = [0u16; MAX_LEVEL as usize + 1];
    let mut l = 0;
    while l <= MAX_LEVEL as usize {
        t[l] = extra_and_sign(l as u32) as u16;
        l += 1;
    }
    t
};

/// The extra-bits table, as the slice `TokenCosts` keeps.
fn extra_table() -> &'static [u16] {
    &EXTRA
}

/// The token-tree costs for one frame's coefficient probabilities.
pub(crate) struct TokenCosts {
    /// `[plane][band][ctx][token]`, the end of block allowed (token 11 is
    /// the end of block itself).
    with_eob: Box<[[[[u16; 12]; 3]; 8]; 4]>,
    /// The same after a zero, where the end-of-block branch is skipped.
    no_eob: Box<[[[[u16; 12]; 3]; 8]; 4]>,
    extra: &'static [u16],
    /// `[plane][band][ctx][level]` for levels below [`ROW_LEVELS`]: the
    /// level's cost after a zero (token, extra bits and sign), so a level
    /// costs one load in the trellis.
    rows: Box<[[[[u16; ROW_LEVELS]; 3]; 8]; 4]>,
    /// `[plane][band][ctx]`: the "not the end of block" branch, which a
    /// level pays unless it follows a zero.
    not_eob: [[[u16; 3]; 8]; 4],
}

/// Levels with a precomputed row (0 to 66: up to dct_cat5; dct_cat6 and
/// above take the token path). Every cost is at most 12 bools of at most
/// 2048 (1/256 bits) plus the sign, so the sums fit a u16.
const ROW_LEVELS: usize = 67;

impl TokenCosts {
    pub(crate) fn new(probs: &CoeffProbs) -> Self {
        let mut with_eob = Box::new([[[[0u16; 12]; 3]; 8]; 4]);
        let mut no_eob = Box::new([[[[0u16; 12]; 3]; 8]; 4]);
        for plane in 0..4 {
            for band in 0..8 {
                for ctx in 0..3 {
                    let p = &probs[plane][band][ctx];
                    let c = |n: usize, b: bool| bit_cost(p[n], b);
                    // Costs below the zero/non-zero node.
                    let mut rest = [0u32; 11];
                    rest[0] = c(1, false);
                    let nz = c(1, true);
                    rest[1] = nz + c(2, false);
                    let big = nz + c(2, true);
                    rest[2] = big + c(3, false) + c(4, false);
                    rest[3] = big + c(3, false) + c(4, true) + c(5, false);
                    rest[4] = big + c(3, false) + c(4, true) + c(5, true);
                    let cat = big + c(3, true);
                    rest[5] = cat + c(6, false) + c(7, false);
                    rest[6] = cat + c(6, false) + c(7, true);
                    rest[7] = cat + c(6, true) + c(8, false) + c(9, false);
                    rest[8] = cat + c(6, true) + c(8, false) + c(9, true);
                    rest[9] = cat + c(6, true) + c(8, true) + c(10, false);
                    rest[10] = cat + c(6, true) + c(8, true) + c(10, true);
                    for t in 0..11 {
                        no_eob[plane][band][ctx][t] = rest[t].min(u16::MAX as u32) as u16;
                        with_eob[plane][band][ctx][t] = (rest[t] + c(0, true)).min(u16::MAX as u32) as u16;
                    }
                    with_eob[plane][band][ctx][EOB] = c(0, false) as u16;
                    no_eob[plane][band][ctx][EOB] = u16::MAX;
                }
            }
        }
        let extra = extra_table();
        let mut rows = Box::new([[[[0u16; ROW_LEVELS]; 3]; 8]; 4]);
        let mut not_eob = [[[0u16; 3]; 8]; 4];
        for plane in 0..4 {
            for band in 0..8 {
                for ctx in 0..3 {
                    let w = &with_eob[plane][band][ctx];
                    let z = &no_eob[plane][band][ctx];
                    let branch = w[0] - z[0];
                    for t in 0..11 {
                        // No table saturates (see ROW_LEVELS), so the
                        // branch is the same for every token.
                        assert_eq!(w[t], z[t] + branch, "token costs saturated");
                    }
                    not_eob[plane][band][ctx] = branch;
                    for (l, r) in rows[plane][band][ctx].iter_mut().enumerate() {
                        let v = z[token_of(l as u32)] as u32 + extra[l] as u32;
                        *r = u16::try_from(v).expect("a level's cost fits a u16");
                    }
                }
            }
        }
        TokenCosts {
            with_eob,
            no_eob,
            extra,
            rows,
            not_eob,
        }
    }

    /// The cost of a coefficient of `level` (absolute) at scan position `n`.
    #[inline]
    pub(crate) fn level(&self, plane: usize, n: usize, ctx: usize, after_zero: bool, level: u32) -> u32 {
        let band = COEFF_BANDS[n];
        let base = match self.rows[plane][band][ctx].get(level as usize) {
            Some(&r) => r as u32,
            None => {
                self.no_eob[plane][band][ctx][token_of(level)] as u32
                    + self.extra[level.min(MAX_LEVEL as u32) as usize] as u32
            }
        };
        if after_zero {
            base
        } else {
            base + self.not_eob[plane][band][ctx] as u32
        }
    }

    /// [`Self::level`] the long way (token tables and extra bits): the
    /// whole-block cost uses it, the trellis uses the rows (A2 refined).
    #[inline]
    fn level_by_token(&self, plane: usize, n: usize, ctx: usize, after_zero: bool, level: u32) -> u32 {
        let band = COEFF_BANDS[n];
        let t = token_of(level);
        let table = if after_zero { &self.no_eob } else { &self.with_eob };
        table[plane][band][ctx][t] as u32 + self.extra[level.min(MAX_LEVEL as u32) as usize] as u32
    }

    /// The cost of the end of block at scan position `n` (after a non-zero,
    /// or at the first position).
    #[inline]
    pub(crate) fn eob(&self, plane: usize, n: usize, ctx: usize) -> u32 {
        self.with_eob[plane][COEFF_BANDS[n]][ctx][EOB] as u32
    }

    /// The cost of a block's levels (natural order) from position `first`,
    /// with the neighbour context `ctx`.
    #[cfg_attr(webp_profiling, inline(never))]
    /// The block's cost from its levels alone (tests and profiling; the
    /// encoder passes the quantizers' mask to [`Self::block_masked`]).
    #[cfg(any(test, webp_profiling))]
    pub(crate) fn block(&self, plane: usize, ctx: usize, first: usize, levels: &[i16]) -> u32 {
        let mut mask = 0u32;
        for (n, &z) in ZIGZAG.iter().enumerate() {
            mask |= ((levels[z] != 0) as u32) << n;
        }
        self.block_masked(plane, ctx, first, levels, mask)
    }

    /// [`Self::block`] given the mask of the levels' non-zero scan
    /// positions, which the quantizers carry out (A9): the last non-zero
    /// comes from the mask instead of a backwards search that mispredicts.
    pub(crate) fn block_masked(&self, plane: usize, ctx: usize, first: usize, levels: &[i16], mask: u32) -> u32 {
        debug_assert_eq!(
            mask & !((1u32 << first) - 1),
            (first..16).fold(0, |m, n| m | (((levels[ZIGZAG[n]] != 0) as u32) << n))
        );
        let mask = mask & !((1u32 << first) - 1);
        if mask == 0 {
            return self.eob(plane, first, ctx);
        }
        let last = 31 - mask.leading_zeros() as usize;
        let mut cost = 0;
        let mut ctx = ctx;
        let mut after_zero = false;
        for n in first..=last {
            let l = levels[ZIGZAG[n]].unsigned_abs() as u32;
            cost += self.level_by_token(plane, n, ctx, after_zero, l);
            ctx = (l as usize).min(2);
            after_zero = l == 0;
        }
        if last < 15 {
            cost += self.eob(plane, last + 1, ctx);
        }
        cost
    }
}

/// Mode and flag costs of a key frame.
pub(crate) struct ModeCosts {
    pub(crate) ymode: [u32; 5],
    /// `[above][left][mode]`.
    pub(crate) bmode: Box<[[[u32; NUM_BMODES]; NUM_BMODES]; NUM_BMODES]>,
    pub(crate) uv_mode: [u32; 4],
}

impl ModeCosts {
    pub(crate) fn get() -> &'static ModeCosts {
        static M: OnceLock<ModeCosts> = OnceLock::new();
        M.get_or_init(|| {
            let mut bmode = Box::new([[[0u32; NUM_BMODES]; NUM_BMODES]; NUM_BMODES]);
            for a in 0..NUM_BMODES {
                for l in 0..NUM_BMODES {
                    for m in 0..NUM_BMODES {
                        bmode[a][l][m] = tree_cost(&BMODE_TREE, &crate::tables::KF_BMODE_PROBS[a][l], m as u8);
                    }
                }
            }
            ModeCosts {
                ymode: std::array::from_fn(|m| tree_cost(&KF_YMODE_TREE, &KF_YMODE_PROBS, m as u8)),
                bmode,
                uv_mode: std::array::from_fn(|m| tree_cost(&UV_MODE_TREE, &KF_UV_MODE_PROBS, m as u8)),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_encoder::BoolEncoder;
    use crate::tables::DEFAULT_COEFF_PROBS;
    use crate::tokens::{write_block, Writer};

    #[test]
    fn bit_cost_table_is_the_formula() {
        for (p, &got) in BIT_COST.iter().enumerate().skip(1) {
            let want = (-(p as f64 / 256.0).log2() * 256.0).round() as u32;
            assert_eq!(got, want, "p {p}");
        }
        assert_eq!(BIT_COST[0], BIT_COST[1]);
    }

    #[test]
    fn level_rows_equal_the_token_path() {
        // The default probabilities, and extreme ones (every node 1 or 255).
        let mut tables = vec![DEFAULT_COEFF_PROBS];
        for v in [1u8, 255, 128] {
            let mut p = DEFAULT_COEFF_PROBS;
            for a in p.iter_mut().flatten().flatten().flatten() {
                *a = v;
            }
            tables.push(p);
        }
        for probs in &tables {
            let costs = TokenCosts::new(probs);
            for plane in 0..4 {
                for n in 0..16 {
                    for ctx in 0..3 {
                        for after_zero in [false, true] {
                            for level in (0..=80).chain([200, 2114, 5000]) {
                                assert_eq!(
                                    costs.level(plane, n, ctx, after_zero, level),
                                    costs.level_by_token(plane, n, ctx, after_zero, level),
                                    "plane {plane} n {n} ctx {ctx} after_zero {after_zero} level {level}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn token_costs_follow_coeff_tree() {
        let probs = DEFAULT_COEFF_PROBS;
        let costs = TokenCosts::new(&probs);
        let p = &probs[2][3][1];
        for (tok, level) in [
            (0usize, 0u32),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (5, 5),
            (6, 7),
            (7, 11),
            (8, 19),
            (9, 35),
            (10, 67),
        ] {
            let tree = tree_cost(&COEFF_TREE, p, tok as u8);
            let got = costs.level(2, 3, 1, false, level) - extra_and_sign(level);
            assert_eq!(got, tree, "token {tok}");
        }
        assert_eq!(costs.eob(2, 3, 1), tree_cost(&COEFF_TREE, p, 11));
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn block_cost_matches_the_written_size() {
        // Many random blocks: the estimated cost is close to the bits written.
        let costs = TokenCosts::new(&DEFAULT_COEFF_PROBS);
        let mut seed = 5u32;
        let mut est = 0u64;
        let mut e = BoolEncoder::new();
        for i in 0..4000 {
            let mut lv = [0i16; 16];
            for k in 0..16 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let r = seed % 100;
                lv[k] = match r {
                    0..=59 => 0,
                    60..=79 => 1,
                    80..=89 => -2,
                    90..=97 => (seed % 30) as i16 - 15,
                    _ => (seed % 3000) as i16 - 1500,
                };
                if k > 6 && r < 80 {
                    lv[k] = 0;
                }
            }
            let plane = i % 4;
            let first = if plane == 0 { 1 } else { 0 };
            let ctx = i % 3;
            est += costs.block(plane, ctx, first, &lv) as u64;
            let eob = crate::tokens::eob_of(&lv, first);
            let mut w = Writer {
                enc: &mut e,
                probs: &DEFAULT_COEFF_PROBS,
            };
            write_block(&mut w, plane, ctx, first, &lv, eob);
        }
        let real = e.finish().len() as u64 * 8 * 256;
        let ratio = est as f64 / real as f64;
        assert!((0.97..1.03).contains(&ratio), "estimate {est}, written {real}");
    }
}
