//! The boolean entropy encoder of RFC 6386 Section 7.
//!
//! Written from the RFC's description of the coder (Sections 7.1 to 7.3):
//! the interval `[bottom, bottom + range)` is split in proportion to the
//! probability of a zero, `range` is kept in 128..=255 by doubling, and
//! the bits shifted out of `bottom` become output bytes, with a carry
//! propagated back into bytes already written.

/// Writes bools at given probabilities into one partition.
pub(crate) struct BoolEncoder {
    out: Vec<u8>,
    range: u32,
    /// `bottom` of the RFC, in 64 bits: nothing is shifted out of it, so a
    /// carry stays in it (as the bit above the byte being completed) until
    /// that byte is written.
    low: u64,
    /// Shifts left before the next byte of `low` is complete (at most zero
    /// once it is, until it is written).
    bit_count: i32,
}

impl BoolEncoder {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_capacity(0)
    }

    pub(crate) fn with_capacity(bytes: usize) -> Self {
        BoolEncoder {
            out: Vec::with_capacity(bytes),
            range: 255,
            low: 0,
            bit_count: 24,
        }
    }

    /// Adds one to the bytes already written (a carry out of `bottom`).
    fn carry(&mut self) {
        for b in self.out.iter_mut().rev() {
            if *b == 255 {
                *b = 0;
            } else {
                *b += 1;
                return;
            }
        }
    }

    /// Writes `bit`, whose probability of being zero is `prob / 256`.
    #[inline]
    pub(crate) fn write(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        if bit {
            self.low += split as u64;
            self.range -= split;
        } else {
            self.range = split;
        }
        // Renormalise in one shift (the range's leading zeros below 8
        // bits: 0 to 7). With `bit_count` at least 1 before it, at most one
        // byte completes.
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.low <<= shift;
        self.bit_count -= shift as i32;
        if self.bit_count <= 0 {
            self.put_byte();
        }
    }

    /// Writes the completed byte of `low`. It sits `-bit_count` bits above
    /// where the RFC's encoder has it when its count reaches zero; the bit
    /// above it is a carry into the bytes already written. (The interval
    /// never reaches past one carry: `low + range` stays below twice the
    /// byte's place.)
    #[inline]
    fn put_byte(&mut self) {
        let at = 24 + (-self.bit_count) as u32;
        let v = self.low >> at;
        debug_assert!(v <= 0x1ff, "at most one carry");
        if v > 0xff {
            self.carry();
        }
        self.out.push(v as u8);
        self.low &= (1u64 << at) - 1;
        self.bit_count += 8;
    }

    /// Writes a bit at probability 1/2.
    #[inline]
    pub(crate) fn write_bit(&mut self, bit: bool) {
        self.write(128, bit);
    }

    /// Writes the low `bits` bits of `value`, most significant first, each at
    /// probability 1/2 (the RFC's `L(n)`).
    pub(crate) fn write_literal(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.write_bit((value >> i) & 1 == 1);
        }
    }

    /// Writes a magnitude of `bits` bits followed by a sign bit (1 for
    /// negative), the form of the header's signed fields.
    pub(crate) fn write_signed(&mut self, value: i32, bits: u32) {
        self.write_literal(value.unsigned_abs(), bits);
        self.write_bit(value < 0);
    }

    /// Writes `value` as a leaf of `tree` (RFC 6386 Section 8.1's layout:
    /// pairs of branches, a positive entry is the index of the next pair, a
    /// non-positive entry `-v` is the leaf `v`), with one probability per
    /// pair.
    pub(crate) fn write_tree(&mut self, tree: &[i8], probs: &[u8], value: u8) {
        let mut path = [(0usize, false); 16];
        let n = tree_path(tree, value, &mut path);
        for &(node, bit) in &path[..n] {
            self.write(probs[node >> 1], bit);
        }
    }

    /// Ends the partition and returns its bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        // Write out the pending bits, padded with zeros, as four more
        // bytes (as the RFC's flush does), so that a decoder reading ahead
        // always finds bytes within the partition.
        for _ in 0..4 {
            self.low <<= self.bit_count;
            self.bit_count = 0;
            self.put_byte();
        }
        self.out
    }

    /// Bytes written so far (the partition grows by about this much).
    pub(crate) fn len(&self) -> usize {
        self.out.len()
    }
}

/// The branch decisions from the root of `tree` to the leaf `value`:
/// `(node index, bit)` pairs written into `path`; returns how many.
pub(crate) fn tree_path(tree: &[i8], value: u8, path: &mut [(usize, bool); 16]) -> usize {
    fn walk(tree: &[i8], node: usize, value: u8, depth: usize, path: &mut [(usize, bool); 16]) -> Option<usize> {
        for bit in [false, true] {
            path[depth] = (node, bit);
            let next = tree[node + bit as usize];
            if next <= 0 {
                if (-next) as u8 == value {
                    return Some(depth + 1);
                }
            } else if let Some(n) = walk(tree, next as usize, value, depth + 1, path) {
                return Some(n);
            }
        }
        None
    }
    walk(tree, 0, value, 0, path).expect("value is a leaf of the tree")
}

#[cfg(test)]
pub(crate) mod test_decoder {
    //! A boolean decoder for the tests, written from RFC 6386 Section 7.3's
    //! description of the decoder (the exact parallel of the encoder).

    pub(crate) struct BoolDecoder<'a> {
        data: &'a [u8],
        pos: usize,
        value: u32,
        range: u32,
        bit_count: u32,
    }

    impl<'a> BoolDecoder<'a> {
        pub(crate) fn new(data: &'a [u8]) -> Self {
            let mut d = BoolDecoder {
                data,
                pos: 0,
                value: 0,
                range: 255,
                bit_count: 0,
            };
            for _ in 0..2 {
                d.value = (d.value << 8) | d.next_byte();
            }
            d
        }

        fn next_byte(&mut self) -> u32 {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            b as u32
        }

        pub(crate) fn read(&mut self, prob: u8) -> bool {
            let split = 1 + (((self.range - 1) * prob as u32) >> 8);
            let big_split = split << 8;
            let bit = if self.value >= big_split {
                self.range -= split;
                self.value -= big_split;
                true
            } else {
                self.range = split;
                false
            };
            while self.range < 128 {
                self.value <<= 1;
                self.range <<= 1;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.bit_count = 0;
                    self.value |= self.next_byte();
                }
            }
            bit
        }

        pub(crate) fn read_literal(&mut self, bits: u32) -> u32 {
            let mut v = 0;
            for _ in 0..bits {
                v = (v << 1) | self.read(128) as u32;
            }
            v
        }

        pub(crate) fn read_tree(&mut self, tree: &[i8], probs: &[u8]) -> u8 {
            let mut i = 0usize;
            loop {
                let next = tree[i + self.read(probs[i >> 1]) as usize];
                if next <= 0 {
                    return (-next) as u8;
                }
                i = next as usize;
            }
        }

        /// Bytes consumed so far, counting the two read ahead.
        pub(crate) fn position(&self) -> usize {
            self.pos
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_decoder::BoolDecoder;
    use super::*;

    fn rnd(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    /// The RFC's bit-at-a-time encoder (32-bit `bottom`, a carry taken as
    /// each set bit leaves bit 31): the reference.
    struct Reference {
        out: Vec<u8>,
        range: u32,
        bottom: u32,
        bit_count: i32,
    }

    impl Reference {
        fn new() -> Self {
            Reference {
                out: Vec::new(),
                range: 255,
                bottom: 0,
                bit_count: 24,
            }
        }

        fn carry(&mut self) {
            for b in self.out.iter_mut().rev() {
                if *b == 255 {
                    *b = 0;
                } else {
                    *b += 1;
                    return;
                }
            }
        }

        fn shift(&mut self) {
            if self.bottom & (1 << 31) != 0 {
                self.carry();
            }
            self.bottom <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.out.push((self.bottom >> 24) as u8);
                self.bottom &= (1 << 24) - 1;
                self.bit_count = 8;
            }
        }

        fn write(&mut self, prob: u8, bit: bool) {
            let split = 1 + (((self.range - 1) * prob as u32) >> 8);
            if bit {
                self.bottom = self.bottom.wrapping_add(split);
                self.range -= split;
            } else {
                self.range = split;
            }
            while self.range < 128 {
                self.range <<= 1;
                self.shift();
            }
        }

        fn finish(mut self) -> Vec<u8> {
            let target = self.out.len() + 4;
            while self.out.len() < target {
                self.shift();
            }
            self.out
        }
    }

    fn same_bytes(items: &[(u8, bool)]) {
        let mut a = BoolEncoder::new();
        let mut b = Reference::new();
        for (i, &(p, bit)) in items.iter().enumerate() {
            a.write(p, bit);
            b.write(p, bit);
            // The same range, count and length; `low`'s low 32 bits are
            // the RFC's `bottom` (a carry the RFC has already added to the
            // bytes sits above them in `low` until its byte is written).
            assert_eq!(
                (a.range, a.bit_count, a.out.len(), a.low as u32),
                (b.range, b.bit_count, b.out.len(), b.bottom),
                "state after bool {i}"
            );
        }
        assert_eq!(a.finish(), b.finish());
    }

    #[test]
    fn whole_shifts_equal_the_bit_at_a_time_encoder() {
        let mut seed = 2024u32;
        // Random probabilities and bits, mostly following the probability.
        for len in [1usize, 2, 9, 1000, 100_000] {
            let items: Vec<(u8, bool)> = (0..len)
                .map(|_| {
                    let p = ((rnd(&mut seed) % 256) as u8).max(1);
                    (p, (rnd(&mut seed) % 256) as u8 >= p)
                })
                .collect();
            same_bytes(&items);
        }
        // Probabilities 1 and 255 with the unlikely bit now and then: long
        // runs of 0xff bytes, then a carry through all of them.
        for every in [3usize, 17, 97, 1000] {
            let items: Vec<(u8, bool)> = (0..200_000)
                .flat_map(|i| [(255u8, i % every != 0), (1u8, i % (every + 2) == 0)])
                .collect();
            same_bytes(&items);
        }
        // A carry right after a long run of ones at probability 1/2.
        let mut items: Vec<(u8, bool)> = vec![(128, true); 5000];
        items.extend((0..5000).map(|i| (255, i % 2 == 0)));
        same_bytes(&items);
        // Shifts of every size (1 to 7) at every bit_count, crossing bytes.
        for p in 1..=255u8 {
            let items: Vec<(u8, bool)> = (0..2000).map(|i| (p, (rnd(&mut seed) as usize + i) % 3 == 0)).collect();
            same_bytes(&items);
        }
    }

    #[test]
    fn random_bools_round_trip() {
        let mut seed = 12345u32;
        for len in [0usize, 1, 2, 7, 100, 10_000] {
            let items: Vec<(u8, bool)> = (0..len)
                .map(|_| {
                    let p = (rnd(&mut seed) % 256) as u8;
                    let p = p.max(1);
                    // Mostly follow the probability, so long runs of carries happen too.
                    let bit = (rnd(&mut seed) % 256) as u8 >= p;
                    (p, bit)
                })
                .collect();
            let mut e = BoolEncoder::new();
            for &(p, b) in &items {
                e.write(p, b);
            }
            let data = e.finish();
            let mut d = BoolDecoder::new(&data);
            for (i, &(p, b)) in items.iter().enumerate() {
                assert_eq!(d.read(p), b, "bool {i} of {len}");
            }
            assert!(d.position() <= data.len() + 2);
            assert!(data.len() >= 4, "a partition is at least the four flushed bytes");
        }
    }

    #[test]
    fn extreme_probabilities_round_trip() {
        // Probability 255 with ones and 1 with zeros: long carry chains.
        let mut e = BoolEncoder::new();
        for i in 0..5000 {
            e.write(255, i % 97 != 0);
            e.write(1, i % 89 == 0);
        }
        let data = e.finish();
        let mut d = BoolDecoder::new(&data);
        for i in 0..5000 {
            assert_eq!(d.read(255), i % 97 != 0);
            assert_eq!(d.read(1), i % 89 == 0);
        }
    }

    #[test]
    fn literals_and_trees_round_trip() {
        const TREE: [i8; 8] = [-0, 2, -1, 4, -2, 6, -3, -4];
        let probs = [200u8, 30, 128, 77];
        let mut e = BoolEncoder::new();
        for v in 0..5u8 {
            e.write_tree(&TREE, &probs, v);
            e.write_literal(v as u32 * 25, 7);
        }
        let data = e.finish();
        let mut d = BoolDecoder::new(&data);
        for v in 0..5u8 {
            assert_eq!(d.read_tree(&TREE, &probs), v);
            assert_eq!(d.read_literal(7), v as u32 * 25);
        }
    }
}
