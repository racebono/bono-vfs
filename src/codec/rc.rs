//! An adaptive binary range coder.
//!
//! Encoding and decoding run the same model code: [`Coder::bit`] takes the bit to write and
//! returns it when encoding, and ignores what it is given and returns the bit it read when
//! decoding. So a model written once against [`Coder`] can't disagree with itself.

/// How likely the next bit is to be zero, learned from the bits seen so far.
#[derive(Clone, Copy)]
pub struct Prob {
    /// Chance of a zero, out of 65536.
    p: u16,
    /// Bits seen, up to the limit that sets the slowest learning rate.
    n: u8,
}

/// Bits a probability keeps learning quickly for.
const LIMIT: u8 = 40;

impl Default for Prob {
    fn default() -> Self {
        Prob { p: 32768, n: 0 }
    }
}

impl Prob {
    #[inline]
    fn p15(&self) -> u32 {
        ((self.p >> 1) as u32).clamp(1, 32767)
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        let target: i32 = if bit { 0 } else { 65535 };
        let p = self.p as i32;
        // The first bits move the estimate a long way, later ones less and less
        self.p = (p + (target - p) * 2 / (2 * self.n as i32 + 3)) as u16;
        if self.n < LIMIT {
            self.n += 1;
        }
    }

    /// Bits it would take to code `bit` now, for estimating sizes without coding.
    pub fn cost(&self, bit: bool) -> f32 {
        let p = self.p15() as f32 / 32768.0;
        -(if bit { 1.0 - p } else { p }).log2()
    }
}

pub trait Coder {
    /// Codes one bit with a learned probability.
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool;

    /// Codes the low `count` bits of `value` as they are.
    fn raw(&mut self, value: u64, count: u32) -> u64;

    /// True for the side that reads.
    fn decoding(&self) -> bool;

    /// Bits coded so far, for coders that keep count.
    fn spent(&self) -> f64 {
        0.0
    }

    /// A number below `1 << bits` through a tree of probabilities: `probs` holds `1 << bits`.
    fn tree(&mut self, probs: &mut [Prob], bits: u32, value: u32) -> u32 {
        let mut node = 1usize;
        for shift in (0..bits).rev() {
            let bit = self.bit(&mut probs[node], (value >> shift) & 1 != 0);
            node = node * 2 + bit as usize;
        }
        node as u32 - (1 << bits)
    }

    /// A number of any size, small ones in few bits: seven bits at a time.
    fn varint(&mut self, value: u64) -> u64 {
        let mut out = 0u64;
        let mut shift = 0;
        loop {
            let rest = if shift < 64 { value >> shift } else { 0 };
            let group = self.raw(rest & 0x7F, 7);
            out |= group << shift;
            shift += 7;
            let more = self.raw((shift < 64 && (value >> shift) != 0) as u64, 1);
            if more == 0 || shift >= 64 {
                return out;
            }
        }
    }
}

pub struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    pending: u64,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Encoder { low: 0, range: u32::MAX, cache: 0, pending: 1, out: Vec::new() }
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self::default()
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut byte = self.cache;
            loop {
                self.out.push(byte.wrapping_add(carry));
                byte = 0xFF;
                self.pending -= 1;
                if self.pending == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.pending += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    #[inline]
    fn normalize(&mut self) {
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }

    /// Bytes written so far, give or take the few still held back.
    pub fn len(&self) -> usize {
        self.out.len() + self.pending as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Coder for Encoder {
    #[inline]
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool {
        let bound = (self.range >> 15) * prob.p15();
        if bit {
            self.low += bound as u64;
            self.range -= bound;
        } else {
            self.range = bound;
        }
        prob.update(bit);
        self.normalize();
        bit
    }

    fn raw(&mut self, value: u64, count: u32) -> u64 {
        debug_assert!(count <= 64);
        for shift in (0..count).rev() {
            self.range >>= 1;
            if (value >> shift) & 1 != 0 {
                self.low += self.range as u64;
            }
            self.normalize();
        }
        if count == 64 { value } else { value & ((1u64 << count) - 1) }
    }

    fn decoding(&self) -> bool {
        false
    }
}

pub struct Decoder<'a> {
    range: u32,
    code: u32,
    input: &'a [u8],
    pos: usize,
    /// Bytes asked for past the end of the input.
    overrun: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut decoder = Decoder { range: u32::MAX, code: 0, input, pos: 1, overrun: 0 };
        for _ in 0..4 {
            decoder.code = (decoder.code << 8) | decoder.next() as u32;
        }
        decoder
    }

    #[inline]
    fn next(&mut self) -> u8 {
        match self.input.get(self.pos) {
            Some(byte) => {
                self.pos += 1;
                *byte
            }
            None => {
                self.overrun += 1;
                0
            }
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
    }

    /// False once more has been read than a matching encoder could have written: the input
    /// was cut short or isn't what it should be.
    pub fn sound(&self) -> bool {
        self.overrun <= 8
    }
}

impl Coder for Decoder<'_> {
    #[inline]
    fn bit(&mut self, prob: &mut Prob, _: bool) -> bool {
        let bound = (self.range >> 15) * prob.p15();
        let bit = if self.code < bound {
            self.range = bound;
            false
        } else {
            self.code -= bound;
            self.range -= bound;
            true
        };
        prob.update(bit);
        self.normalize();
        bit
    }

    fn raw(&mut self, _: u64, count: u32) -> u64 {
        let mut value = 0u64;
        for _ in 0..count {
            self.range >>= 1;
            let bit = self.code >= self.range;
            if bit {
                self.code -= self.range;
            }
            value = (value << 1) | bit as u64;
            self.normalize();
        }
        value
    }

    fn decoding(&self) -> bool {
        true
    }
}

/// A coder that also adds up what each bit cost, to see where a chunk's bytes go.
pub struct Counting<C> {
    pub inner: C,
    pub bits: f64,
}

impl<C: Coder> Coder for Counting<C> {
    #[inline]
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool {
        self.bits += prob.cost(bit) as f64;
        self.inner.bit(prob, bit)
    }

    fn raw(&mut self, value: u64, count: u32) -> u64 {
        self.bits += count as f64;
        self.inner.raw(value, count)
    }

    fn decoding(&self) -> bool {
        self.inner.decoding()
    }

    fn spent(&self) -> f64 {
        self.bits
    }
}

/// Counts bits instead of writing them, to compare ways of coding the same thing.
#[derive(Default)]
pub struct Meter {
    pub bits: f64,
}

impl Coder for Meter {
    #[inline]
    fn bit(&mut self, prob: &mut Prob, bit: bool) -> bool {
        self.bits += prob.cost(bit) as f64;
        prob.update(bit);
        bit
    }

    fn raw(&mut self, value: u64, count: u32) -> u64 {
        self.bits += count as f64;
        if count == 64 { value } else { value & ((1u64 << count) - 1) }
    }

    fn decoding(&self) -> bool {
        false
    }

    fn spent(&self) -> f64 {
        self.bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// One model, run by whichever coder: a few skewed bits, tree symbols, raw runs and varints.
    fn run<C: Coder>(coder: &mut C, script: &[(u8, u64, u32)]) -> Vec<u64> {
        let mut probs = vec![Prob::default(); 8];
        let mut tree = vec![Prob::default(); 64];
        script
            .iter()
            .map(|&(what, value, arg)| match what {
                0 => coder.bit(&mut probs[arg as usize], value != 0) as u64,
                1 => coder.tree(&mut tree, 6, value as u32) as u64,
                2 => coder.raw(value, arg),
                _ => coder.varint(value),
            })
            .collect()
    }

    #[test]
    fn what_goes_in_comes_out() {
        let mut rng = StdRng::seed_from_u64(7);
        for round in 0..200 {
            let len = rng.random_range(0..400);
            let script: Vec<(u8, u64, u32)> = (0..len)
                .map(|_| match rng.random_range(0..4u8) {
                    0 => {
                        let ctx = rng.random_range(0..8u32);
                        // Context `ctx` is a one `ctx` times in eight
                        (0, (rng.random_range(0..8u32) < ctx) as u64, ctx)
                    }
                    1 => (1, rng.random_range(0..64u64).min(rng.random_range(0..64)), 0),
                    2 => {
                        let count = rng.random_range(0..=64u32);
                        let value = rng.random::<u64>();
                        (2, if count == 64 { value } else { value & ((1u64 << count) - 1) }, count)
                    }
                    _ => (3, rng.random::<u64>() >> rng.random_range(0..64u32), 0),
                })
                .collect();
            let mut encoder = Encoder::new();
            let written = run(&mut encoder, &script);
            let bytes = encoder.finish();
            let mut decoder = Decoder::new(&bytes);
            let read = run(&mut decoder, &script.iter().map(|&(what, _, arg)| (what, 0, arg)).collect::<Vec<_>>());
            assert_eq!(written, read, "round {round}");
            assert_eq!(read, script.iter().map(|s| s.1).collect::<Vec<_>>(), "round {round}");
            assert!(decoder.sound());
        }
    }

    #[test]
    fn skewed_bits_cost_little() {
        let mut encoder = Encoder::new();
        let mut prob = Prob::default();
        for i in 0..100_000 {
            encoder.bit(&mut prob, i % 1000 == 0);
        }
        // A one in a thousand is 0.0114 bits a go: 143 bytes for these
        let len = encoder.finish().len();
        assert!(len < 260, "{len}");
    }

    #[test]
    fn a_cut_stream_is_noticed() {
        let mut encoder = Encoder::new();
        for i in 0..4000u64 {
            encoder.raw(i * 0x9E37_79B9, 32);
        }
        let bytes = encoder.finish();
        let mut decoder = Decoder::new(&bytes[..bytes.len() / 2]);
        for _ in 0..4000 {
            decoder.raw(0, 32);
        }
        assert!(!decoder.sound());
    }
}
