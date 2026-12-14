//! How the rows of one kind of page are coded.
//!
//! Rows are split into streams by their key columns (the car, the wheel), and each number is
//! predicted from the stream's earlier rows and from columns of the same row coded before it.
//! What is coded is how far the number is from its prediction. The description of how a class
//! is coded ([`ClassDesc`]) travels with the chunk, so reading needs nothing but the chunk.
//!
//! [`code_rows`] is both the writer and the reader, depending on the [`Coder`] it is given.

use std::collections::HashMap;

use super::page::{INDEX_INTERIOR, INDEX_LEAF, TABLE_INTERIOR, TABLE_LEAF, Val, kind};
use super::rc::{Coder, Prob};
use crate::error::{Error, Result};

/// Predictions a column can choose between.
pub const MAX_CANDS: usize = 6;

/// Exact decimal/sim tick grids `(freq, step)`: `k * step` when `Some`, `k / freq` when `None`.
const TICKS: &[(f64, Option<f64>)] = &[
    (50.0, Some(0.02)),
    (50.0, None),
    (100.0, Some(0.01)),
    (100.0, None),
    (200.0, Some(0.005)),
    (200.0, None),
    (400.0, Some(0.0025)),
    (400.0, None),
    (60.0, None),
    (120.0, None),
    (1000.0, Some(0.001)),
    (1000.0, None),
];

/// The integers a column's numbers are turned into, so that close numbers give close integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// Integers, stored as integers.
    Int,
    /// Multiples of `2^-j`, stored the way `REAL` columns are.
    Grid(u8),
    /// Any floats: their bits in order of size, without the low `s` bits, which are all zero.
    Bits(u8),
    /// Multiples of a tick grid from [`TICKS`], stored as `REAL`.
    Tick(u8),
}

fn pow2(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

fn round(x: f64) -> f64 {
    (x + 0.5).floor()
}

impl Domain {
    fn scale(&self) -> f64 {
        match self {
            Domain::Grid(j) => pow2(*j as i32),
            Domain::Tick(p) => TICKS[*p as usize].0,
            _ => 1.0,
        }
    }

    /// The integer for a stored value. Only meaningful for values the domain was chosen for.
    pub fn key(&self, val: &Val) -> i64 {
        match self {
            Domain::Int => val.bits as i64,
            Domain::Grid(j) => (val.number().unwrap_or(0.0) * pow2(*j as i32)) as i64,
            Domain::Bits(s) => Self::ordered(val.number().unwrap_or(0.0), *s),
            Domain::Tick(p) => round(val.number().unwrap_or(0.0) * TICKS[*p as usize].0) as i64,
        }
    }

    fn ordered(value: f64, shift: u8) -> i64 {
        let bits = value.to_bits();
        let mag = ((bits & (u64::MAX >> 1)) >> shift) as i64;
        if bits >> 63 != 0 { -mag - 1 } else { mag }
    }

    /// The stored value and its number for an integer.
    pub fn value(&self, key: i64) -> (Val, f64) {
        match self {
            Domain::Int => (Val::int(key), key as f64),
            Domain::Grid(j) => {
                let number = key as f64 * pow2(-(*j as i32));
                (Val::real(number), number)
            }
            Domain::Bits(s) => {
                let (mag, sign) = if key >= 0 { (key as u64, 0) } else { ((-(key + 1)) as u64, 1u64 << 63) };
                let number = f64::from_bits((mag.wrapping_shl(*s as u32) & (u64::MAX >> 1)) | sign);
                (Val::real(number), number)
            }
            Domain::Tick(p) => {
                let (freq, step) = TICKS[*p as usize];
                let number = match step {
                    Some(step) => key as f64 * step,
                    None => key as f64 / freq,
                };
                (Val::real(number), number)
            }
        }
    }

    /// The integer nearest a predicted number, and how far above it the prediction was, in
    /// integers.
    fn nearest(&self, number: f64) -> (i64, f64) {
        match self {
            Domain::Bits(s) => (Self::ordered(number, *s), 0.0),
            _ => {
                let x = number * self.scale();
                let k = round(x);
                (k as i64, if k.abs() < 9.0e15 { x - k } else { 0.0 })
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cand {
    /// The stream's last value.
    Prev,
    /// The line through the stream's last two values.
    Line,
    /// The curve through the stream's last three values.
    Quad,
    /// The class's last value, whichever stream it was in.
    Last,
    /// The last value plus the time gone by times another column times a factor: that column
    /// is this one's rate of change, in some unit.
    Rate(u16, f32),
    /// The last value plus a factor times what another column changed by.
    Delta(u16, f32),
    /// Another column's value.
    Copy(u16),
    /// The length of the arrow three other columns make: a speed from its parts.
    Norm([u16; 3]),
    /// One column plus the angle two others make (`y` over `x`), or minus it: where a car is
    /// going, from where it points and how it slides. `positive` says the angles are kept
    /// from zero to a full turn, not from minus half a turn to half a turn.
    Angle { base: u16, y: u16, x: u16, back: bool, positive: bool },
    /// The last value plus the time gone by times the speed along and across a heading,
    /// turned into this column's axis by four factors: a position from a heading and a
    /// velocity.
    Track { heading: u16, along: u16, across: u16, gains: [f32; 4] },
    /// The opposite of what another stream last had in a column, whichever of them comes
    /// nearest to where this stream's own line points: a car's gap to the car behind is that
    /// car's gap to the car ahead.
    Mirror(u16),
    /// Period-2 step: last value plus the change two rows back (alternating steps or half-rate updates).
    Alt,
    /// Last value plus the change in the stream whose key is one less for the same parent row.
    Twin,
    /// Last value plus a factor times the change of a column in the parent row.
    Up(u16, f32),
    /// Wheel rotation predicted from the parent row's engine speed and gear (alone or paired with twin).
    Drive { speed: u16, gear: u16, pair: bool },
}

const RATE: u8 = 3;
const DELTA: u8 = 4;
const COPY: u8 = 5;

impl Cand {
    /// The columns of the same row that a prediction is made from.
    fn needs(&self) -> [Option<u16>; 3] {
        match *self {
            Cand::Rate(col, _) | Cand::Delta(col, _) | Cand::Copy(col) => [Some(col), None, None],
            Cand::Norm(parts) => parts.map(Some),
            Cand::Angle { base, y, x, .. } => [Some(base), Some(y), Some(x)],
            Cand::Track { heading, along, across, .. } => [Some(heading), Some(along), Some(across)],
            _ => [None; 3],
        }
    }

    fn refs(&self) -> impl Iterator<Item = usize> + use<> {
        self.needs().into_iter().flatten().map(|col| col as usize)
    }

    fn far(&self) -> bool {
        matches!(self, Cand::Twin | Cand::Up(..) | Cand::Drive { .. })
    }

    /// The prediction in words, for reports.
    pub fn show(&self, name: &dyn Fn(usize) -> String) -> String {
        let n = |col: u16| name(col as usize);
        match *self {
            Cand::Prev => "prev".into(),
            Cand::Line => "line".into(),
            Cand::Quad => "quad".into(),
            Cand::Last => "last".into(),
            Cand::Rate(col, gain) => format!("rate({} x{gain})", n(col)),
            Cand::Delta(col, gain) => format!("delta({} x{gain})", n(col)),
            Cand::Copy(col) => format!("copy({})", n(col)),
            Cand::Norm(parts) => format!("norm({}, {}, {})", n(parts[0]), n(parts[1]), n(parts[2])),
            Cand::Angle { base, y, x, back, .. } => format!("{} {} angle({}, {})", n(base), if back { '-' } else { '+' }, n(y), n(x)),
            Cand::Track { heading, along, across, gains } => format!("track({}, {}, {} x{gains:?})", n(heading), n(along), n(across)),
            Cand::Mirror(col) => format!("mirror({})", n(col)),
            Cand::Alt => "alt".into(),
            Cand::Twin => "twin".into(),
            Cand::Up(col, gain) => format!("up(^{col} x{gain})"),
            Cand::Drive { speed, gear, pair } => format!("drive(^{speed} in ^{gear}{})", if pair { ", pair" } else { "" }),
        }
    }
}

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

/// An angle's sine and cosine, from sums and products alone, so that every machine gets the
/// same bits. Right to a dozen digits, which is more than a prediction needs.
fn sin_cos(angle: f64) -> Option<(f64, f64)> {
    if !(angle.abs() < 1.0e6) {
        return None;
    }
    let quarter = (angle / (PI / 2.0) + 0.5).floor();
    let r = angle - quarter * (PI / 2.0);
    let s = r * r;
    let sin = r * (1.0 + s * (-1.0 / 6.0 + s * (1.0 / 120.0 + s * (-1.0 / 5040.0 + s * (1.0 / 362880.0 + s * (-1.0 / 39916800.0 + s * (1.0 / 6227020800.0)))))));
    let cos = 1.0 + s * (-0.5 + s * (1.0 / 24.0 + s * (-1.0 / 720.0 + s * (1.0 / 40320.0 + s * (-1.0 / 3628800.0 + s * (1.0 / 479001600.0))))));
    Some(match quarter as i64 & 3 {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    })
}

/// The angle of the point `(x, y)` from the x axis, between minus half a turn and half a
/// turn, likewise. None for the point that has no direction.
fn atan2(y: f64, x: f64) -> Option<f64> {
    let (ay, ax) = (y.abs(), x.abs());
    let (small, big) = if ay <= ax { (ay, ax) } else { (ax, ay) };
    if !(big > 0.0 && big.is_finite()) {
        return None;
    }
    // Halving the angle twice leaves one the series settles on quickly
    let mut t = small / big;
    t = t / (1.0 + (1.0 + t * t).sqrt());
    t = t / (1.0 + (1.0 + t * t).sqrt());
    let s = t * t;
    let mut angle = 4.0 * t * (1.0 + s * (-1.0 / 3.0 + s * (1.0 / 5.0 + s * (-1.0 / 7.0 + s * (1.0 / 9.0 + s * (-1.0 / 11.0 + s * (1.0 / 13.0)))))));
    if ay > ax {
        angle = PI / 2.0 - angle;
    }
    if x < 0.0 {
        angle = PI - angle;
    }
    Some(if y < 0.0 { -angle } else { angle })
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    /// Every row has this value. Text and blob bytes are in [`ClassDesc::arena`].
    Const(Val),
    /// A small integer that says which stream the row belongs to.
    Key,
    Num { domain: Domain, nullable: bool, cands: Vec<Cand> },
    /// Anything: each value says what it is.
    Generic,
}

impl Mode {
    /// The mode in words, for reports.
    pub fn show(&self, name: &dyn Fn(usize) -> String) -> String {
        match self {
            Mode::Const(_) => "constant".into(),
            Mode::Key => "key".into(),
            Mode::Num { domain, cands, .. } => {
                let cands: Vec<String> = cands.iter().map(|cand| cand.show(name)).collect();
                format!("{domain:?}: {}", cands.join(", "))
            }
            Mode::Generic => "anything".into(),
        }
    }
}

/// A column that holds the row id of a row of another class in the chunk, a table whose rows
/// are coded before these: a row here then also goes by the stream that row was in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub col: u16,
    /// Which of the chunk's classes the other table is.
    pub parent: u16,
}

/// How a class's rows are coded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClassDesc {
    pub keys: Vec<u16>,
    pub link: Option<Link>,
    /// The column that says when a row was taken.
    pub time: Option<u16>,
    pub cols: Vec<Mode>,
    pub arena: Vec<u8>,
}

impl ClassDesc {
    /// The order columns are coded in, after the keys: time first, then the rest so that a
    /// column comes after the ones it is predicted from.
    fn order(&self) -> Result<Vec<usize>> {
        let n = self.cols.len();
        let mut done = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for key in &self.keys {
            done[*key as usize] = true;
        }
        if let Some(link) = self.link {
            done[link.col as usize] = true;
            order.push(link.col as usize);
        }
        if let Some(time) = self.time {
            done[time as usize] = true;
            order.push(time as usize);
        }
        loop {
            let before = order.len();
            for col in 0..n {
                if done[col] {
                    continue;
                }
                let ready = match &self.cols[col] {
                    Mode::Num { cands, .. } => cands.iter().flat_map(Cand::refs).all(|r| done[r]),
                    _ => true,
                };
                if ready {
                    done[col] = true;
                    order.push(col);
                }
            }
            if done.iter().all(|d| *d) {
                return Ok(order);
            }
            if order.len() == before {
                return Err(Error::corrupt("a chunk's columns are predicted from each other in a circle"));
            }
        }
    }

    pub fn write<C: Coder>(&self, c: &mut C) {
        c.raw(self.keys.len() as u64, 2);
        for key in &self.keys {
            c.raw(*key as u64, 16);
        }
        c.raw(self.time.is_some() as u64, 1);
        if let Some(time) = self.time {
            c.raw(time as u64, 16);
        }
        c.raw(self.link.is_some() as u64, 1);
        if let Some(link) = self.link {
            c.raw(link.col as u64, 16);
            c.raw(link.parent as u64, 16);
        }
        for mode in &self.cols {
            match mode {
                Mode::Const(val) => {
                    c.raw(0, 2);
                    c.raw(val.kind as u64, 4);
                    match val.kind {
                        kind::NULL | kind::ZERO | kind::ONE => {}
                        kind::TEXT | kind::BLOB => {
                            c.varint(val.span().len() as u64);
                            for byte in &self.arena[val.span()] {
                                c.raw(*byte as u64, 8);
                            }
                        }
                        _ => {
                            c.raw(val.bits, 64);
                        }
                    }
                }
                Mode::Key => {
                    c.raw(1, 2);
                }
                Mode::Num { domain, nullable, cands } => {
                    c.raw(2, 2);
                    let (tag, param) = match domain {
                        Domain::Int => (0, 0),
                        Domain::Grid(j) => (1, *j),
                        Domain::Bits(s) => (2, *s),
                        Domain::Tick(p) => (3, *p),
                    };
                    c.raw(tag, 2);
                    c.raw(param as u64, 6);
                    c.raw(*nullable as u64, 1);
                    c.raw(cands.len() as u64, 3);
                    for cand in cands {
                        let tag = match cand {
                            Cand::Prev => 0,
                            Cand::Line => 1,
                            Cand::Last => 2,
                            Cand::Rate(..) => RATE,
                            Cand::Delta(..) => DELTA,
                            Cand::Copy(_) => COPY,
                            Cand::Quad => 6,
                            Cand::Norm(_) => 7,
                            Cand::Angle { .. } => 8,
                            Cand::Track { .. } => 9,
                            Cand::Mirror(_) => 10,
                            Cand::Twin => 11,
                            Cand::Up(..) => 12,
                            Cand::Drive { .. } => 13,
                            Cand::Alt => 14,
                        };
                        c.raw(tag as u64, 4);
                        for col in cand.needs().into_iter().flatten() {
                            c.raw(col as u64, 16);
                        }
                        match cand {
                            Cand::Rate(_, gain) | Cand::Delta(_, gain) => {
                                c.raw(gain.to_bits() as u64, 32);
                            }
                            Cand::Angle { back, positive, .. } => {
                                c.raw(*back as u64, 1);
                                c.raw(*positive as u64, 1);
                            }
                            Cand::Track { gains, .. } => {
                                for gain in gains {
                                    c.raw(gain.to_bits() as u64, 32);
                                }
                            }
                            Cand::Mirror(col) => {
                                c.raw(*col as u64, 16);
                            }
                            Cand::Up(col, gain) => {
                                c.raw(*col as u64, 16);
                                c.raw(gain.to_bits() as u64, 32);
                            }
                            Cand::Drive { speed, gear, pair } => {
                                c.raw(*speed as u64, 16);
                                c.raw(*gear as u64, 16);
                                c.raw(*pair as u64, 1);
                            }
                            _ => {}
                        }
                    }
                }
                Mode::Generic => {
                    c.raw(3, 2);
                }
            }
        }
    }

    pub fn read<C: Coder>(c: &mut C, ncols: usize) -> Result<ClassDesc> {
        let bad = || Error::corrupt("a chunk describes its columns wrongly");
        let mut desc = ClassDesc::default();
        for _ in 0..c.raw(0, 2) {
            desc.keys.push(c.raw(0, 16) as u16);
        }
        if c.raw(0, 1) != 0 {
            desc.time = Some(c.raw(0, 16) as u16);
        }
        if c.raw(0, 1) != 0 {
            desc.link = Some(Link { col: c.raw(0, 16) as u16, parent: c.raw(0, 16) as u16 });
        }
        for _ in 0..ncols {
            let mode = match c.raw(0, 2) {
                0 => {
                    let kind = c.raw(0, 4) as u8;
                    Mode::Const(match kind {
                        kind::NULL => Val::NULL,
                        kind::ZERO => Val { kind, bits: 0 },
                        kind::ONE => Val { kind, bits: 1 },
                        kind::TEXT | kind::BLOB => {
                            let len = c.varint(0) as usize;
                            if len > 1 << 20 {
                                return Err(bad());
                            }
                            let at = desc.arena.len();
                            for _ in 0..len {
                                desc.arena.push(c.raw(0, 8) as u8);
                            }
                            Val::bytes(kind, at, len)
                        }
                        kind::INT1..=kind::FLOAT => Val { kind, bits: c.raw(0, 64) },
                        _ => return Err(bad()),
                    })
                }
                1 => Mode::Key,
                2 => {
                    let tag = c.raw(0, 2);
                    let param = c.raw(0, 6) as u8;
                    let domain = match tag {
                        0 => Domain::Int,
                        1 => Domain::Grid(param),
                        2 => Domain::Bits(param),
                        3 if (param as usize) < TICKS.len() => Domain::Tick(param),
                        _ => return Err(bad()),
                    };
                    let nullable = c.raw(0, 1) != 0;
                    let count = c.raw(0, 3) as usize;
                    if count > MAX_CANDS {
                        return Err(bad());
                    }
                    let mut cands = Vec::with_capacity(count);
                    let col = |c: &mut C| c.raw(0, 16) as u16;
                    let gain = |c: &mut C| f32::from_bits(c.raw(0, 32) as u32);
                    for _ in 0..count {
                        cands.push(match c.raw(0, 4) {
                            0 => Cand::Prev,
                            1 => Cand::Line,
                            2 => Cand::Last,
                            3 => Cand::Rate(col(c), gain(c)),
                            4 => Cand::Delta(col(c), gain(c)),
                            5 => Cand::Copy(col(c)),
                            6 => Cand::Quad,
                            7 => Cand::Norm([col(c), col(c), col(c)]),
                            8 => {
                                let (base, y, x) = (col(c), col(c), col(c));
                                let back = c.raw(0, 1) != 0;
                                Cand::Angle { base, y, x, back, positive: c.raw(0, 1) != 0 }
                            }
                            9 => {
                                let (heading, along, across) = (col(c), col(c), col(c));
                                Cand::Track { heading, along, across, gains: [gain(c), gain(c), gain(c), gain(c)] }
                            }
                            10 => Cand::Mirror(col(c)),
                            11 => Cand::Twin,
                            12 => Cand::Up(col(c), gain(c)),
                            13 => {
                                let (speed, gear) = (col(c), col(c));
                                Cand::Drive { speed, gear, pair: c.raw(0, 1) != 0 }
                            }
                            14 => Cand::Alt,
                            _ => return Err(bad()),
                        });
                    }
                    Mode::Num { domain, nullable, cands }
                }
                _ => Mode::Generic,
            };
            desc.cols.push(mode);
        }
        desc.check().then_some(desc).ok_or_else(bad)
    }

    /// True if the description hangs together: keys are keys, references point at numbers.
    fn check(&self) -> bool {
        let n = self.cols.len();
        let is_num = |col: usize| matches!(self.cols.get(col), Some(Mode::Num { .. }));
        let keys_ok = self.keys.iter().all(|key| matches!(self.cols.get(*key as usize), Some(Mode::Key)))
            && self.cols.iter().enumerate().all(|(col, mode)| *mode != Mode::Key || self.keys.contains(&(col as u16)))
            && (self.keys.len() < 2 || self.keys[0] != self.keys[1]);
        let time_ok = self.time.is_none_or(|time| is_num(time as usize));
        // The linking column is a whole number predicted from itself alone, and nothing else
        // is predicted from it: it is coded apart from the rest of its row
        let link = self.link.map(|link| link.col as usize);
        let link_ok = link.is_none_or(|link| {
            self.time != Some(link as u16)
                && match self.cols.get(link) {
                    Some(Mode::Num { domain: Domain::Int, nullable: false, cands }) => {
                        cands.iter().all(|cand| matches!(cand, Cand::Prev | Cand::Line | Cand::Quad | Cand::Last | Cand::Alt))
                    }
                    _ => false,
                }
        });
        let refs_ok = (0..n).all(|col| match &self.cols[col] {
            Mode::Num { domain, cands, .. } => cands.iter().all(|cand| {
                let mirror_ok = match cand {
                    Cand::Mirror(other) => {
                        Some(*other as usize) != link
                            && matches!(self.cols.get(*other as usize), Some(Mode::Num { domain: theirs, .. }) if theirs == domain)
                    }
                    _ => true,
                };
                mirror_ok && cand.refs().all(|r| r != col && Some(r) != link && is_num(r))
            }),
            _ => true,
        });
        // Only rows that belong to another table's rows are predicted from beyond their stream
        let far_ok = self.link.is_some() || self.fars().next().is_none();
        keys_ok && time_ok && link_ok && refs_ok && far_ok && self.order().is_ok()
    }

    /// The predictions that look beyond a row's own stream.
    fn fars(&self) -> impl Iterator<Item = &Cand> {
        fn cands(mode: &Mode) -> &[Cand] {
            match mode {
                Mode::Num { cands, .. } => cands,
                _ => &[],
            }
        }
        self.cols.iter().flat_map(cands).filter(|cand| cand.far())
    }

    /// True if the columns of the table these rows belong to that they are predicted from are
    /// there, and are numbers.
    pub fn check_parent(&self, parent: Option<&ClassDesc>) -> bool {
        let is_num = |col: u16| matches!(parent.and_then(|parent| parent.cols.get(col as usize)), Some(Mode::Num { .. }));
        self.fars().all(|cand| match *cand {
            Cand::Up(col, _) => is_num(col),
            Cand::Drive { speed, gear, .. } => is_num(speed) && is_num(gear),
            _ => true,
        })
    }
}

/// The rows of one class: pages of one kind whose rows have the same number of columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    pub kind: u8,
    pub ncols: usize,
    pub rows: usize,
    /// `rows * ncols` values, row after row.
    pub vals: Vec<Val>,
    /// For table leaves.
    pub rowids: Vec<i64>,
    /// For interior pages: the page below each row.
    pub lefts: Vec<u32>,
    pub arena: Vec<u8>,
    /// Set for an index's leaf rows with the rows of its interior pages put among them where
    /// they belong by key. `inner` then says for each row which interior page it is from,
    /// counting from one, or zero for a leaf row; and `lefts` has an entry for each interior
    /// row only, in the order they come.
    pub folded: bool,
    pub inner: Vec<u16>,
}

impl Table {
    pub fn new(kind: u8, ncols: usize) -> Self {
        Table { kind, ncols, ..Table::default() }
    }

    /// A table of `rows` rows to decode into.
    pub fn blank(kind: u8, ncols: usize, rows: usize) -> Self {
        Table {
            kind,
            ncols,
            rows,
            vals: vec![Val::NULL; rows * ncols],
            rowids: vec![0; if kind == TABLE_LEAF { rows } else { 0 }],
            lefts: vec![0; if matches!(kind, INDEX_INTERIOR | TABLE_INTERIOR) { rows } else { 0 }],
            arena: Vec::new(),
            folded: false,
            inner: Vec::new(),
        }
    }

    /// A table to decode an index's leaf and interior rows into together.
    pub fn blank_folded(ncols: usize, leaf_rows: usize, inner_rows: usize) -> Self {
        let rows = leaf_rows + inner_rows;
        Table {
            kind: INDEX_LEAF,
            ncols,
            rows,
            vals: vec![Val::NULL; rows * ncols],
            rowids: Vec::new(),
            lefts: vec![0; inner_rows],
            arena: Vec::new(),
            folded: true,
            inner: vec![0; rows],
        }
    }

    pub fn row(&self, row: usize) -> &[Val] {
        &self.vals[row * self.ncols..(row + 1) * self.ncols]
    }

    fn col(&self, col: usize) -> impl Iterator<Item = &Val> {
        self.vals.iter().skip(col).step_by(self.ncols.max(1))
    }
}

/// Text and blob bytes, kept apart from the coded numbers: written when encoding, handed back
/// when decoding.
#[derive(Default)]
pub struct Lits {
    pub buf: Vec<u8>,
    pub pos: usize,
}

impl Lits {
    fn take(&mut self, len: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(len).filter(|end| *end <= self.buf.len());
        let end = end.ok_or_else(|| Error::corrupt("a chunk's text runs out"))?;
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }
}

const LEVELS: usize = 27;
/// The level for a stream's first value, which has nothing to be predicted from.
const FIRST: usize = LEVELS - 1;

/// Learned chances for how far a number is from its prediction.
pub(super) struct ResModel {
    zero: [Prob; 20 + LEVELS - 4],
    sign: [Prob; 15],
    /// How many bits the distance has, by level.
    len: Vec<Prob>,
    /// The two bits after the leading one, by how many bits there are.
    top: Vec<Prob>,
    /// All the bits after the leading one, for distances of up to seven bits.
    small: [Prob; 128],
}

impl ResModel {
    pub(super) fn new() -> Self {
        ResModel {
            zero: [Prob::default(); 20 + LEVELS - 4],
            sign: [Prob::default(); 15],
            len: vec![Prob::default(); LEVELS * 64],
            top: vec![Prob::default(); 65 * 3],
            small: [Prob::default(); 128],
        }
    }
}

/// What a stream remembers of a column.
#[derive(Clone, Copy)]
pub(super) struct Hist {
    /// The last three values as integers, latest first.
    k: [i64; 3],
    /// And as numbers.
    v: [f64; 3],
    /// When they were taken.
    t: [f64; 3],
    /// How many values there have been, up to three.
    n: u8,
    was_null: bool,
    /// Sixteen times the usual number of bits in recent distances.
    avg: u16,
    /// Whether the last distance was nothing, up or down.
    sign: u8,
    /// How far off each prediction has been lately.
    err: [f64; MAX_CANDS],
    /// For generic columns: the last kind, and where the last text is.
    kind: u8,
    text: (u32, u32),
    /// Every value so far was a multiple of two to this power; 255 before there are any.
    coarse: u8,
    /// Alternating row parity (0 or 1) within this stream, and bitmask of parities where it moved.
    phase: u8,
    move_phase: u8,
}

impl Default for Hist {
    fn default() -> Self {
        Hist {
            k: [0; 3],
            v: [0.0; 3],
            t: [0.0; 3],
            n: 0,
            was_null: false,
            avg: 0,
            sign: 0,
            err: [0.0; MAX_CANDS],
            kind: 0,
            text: (0, 0),
            coarse: 255,
            phase: 0,
            move_phase: 0,
        }
    }
}

impl Hist {
    /// For a number that always has one before it.
    pub(super) fn started() -> Self {
        Hist { n: 1, ..Hist::default() }
    }

    pub(super) fn level(&self) -> usize {
        let a = (self.avg as usize + 8) >> 4;
        if a <= 12 { a } else { (12 + (a - 9) / 4).min(FIRST - 1) }
    }
}

/// Codes a distance. `fb` says where between two integers the prediction fell (0 to 4, 2 for
/// the middle): just under an integer, the value is more likely the next one up.
pub(super) fn code_residual<C: Coder>(c: &mut C, m: &mut ResModel, h: &mut Hist, level: usize, fb: usize, r: i64) -> i64 {
    let fb = if level <= 3 { fb } else { 2 };
    let zero_ctx = if level <= 3 { level * 5 + fb } else { 20 + level - 4 };
    let learn = level != FIRST;
    if !c.bit(&mut m.zero[zero_ctx], r != 0) {
        if learn {
            h.avg -= h.avg >> 2;
            h.sign = 0;
        }
        return 0;
    }
    let neg = c.bit(&mut m.sign[h.sign as usize * 5 + fb], r < 0);
    let mag = r.unsigned_abs();
    let bits = 64 - mag.leading_zeros();
    let bits = c.tree(&mut m.len[level * 64..(level + 1) * 64], 6, bits.wrapping_sub(1)) + 1;
    let below = bits - 1;
    let mut value = 1u64;
    if (1..=6).contains(&below) {
        let low = c.tree(&mut m.small[1 << below..2 << below], below, (mag & ((1 << below) - 1)) as u32);
        value = value << below | low as u64;
    } else if below >= 1 {
        let b1 = c.bit(&mut m.top[bits as usize * 3], (mag >> (below - 1)) & 1 != 0);
        value = value << 1 | b1 as u64;
        if below >= 2 {
            let b2 = c.bit(&mut m.top[bits as usize * 3 + 1 + b1 as usize], (mag >> (below - 2)) & 1 != 0);
            value = value << 1 | b2 as u64;
            if below > 2 {
                let rest = below - 2;
                value = value << rest | c.raw(mag & ((1u64 << rest) - 1), rest);
            }
        }
    }
    if learn {
        h.avg = h.avg - (h.avg >> 2) + bits as u16 * 4;
        h.sign = 1 + neg as u8;
    }
    if neg { (value as i64).wrapping_neg() } else { value as i64 }
}

/// A prediction: the integer, and how far above it the unrounded prediction was.
#[derive(Clone, Copy)]
struct Pred {
    k: i64,
    frac: f64,
}

/// What a prediction from other columns has to go on.
struct Around {
    /// The stream's last value of the column being predicted.
    own: Option<f64>,
    /// The columns the prediction needs, in this row and in the stream's last one.
    now: [f64; 3],
    before: [Option<f64>; 3],
    /// The time since the stream's last row.
    dt: Option<f64>,
}

/// Predictions that need other columns of the row.
fn cross(cand: &Cand, domain: Domain, a: &Around) -> Option<Pred> {
    let number = match *cand {
        Cand::Rate(_, gain) => a.own? + a.dt? * gain as f64 * a.before[0].map_or(a.now[0], |before| (a.now[0] + before) / 2.0),
        Cand::Delta(_, gain) => a.own? + gain as f64 * (a.now[0] - a.before[0]?),
        Cand::Copy(_) => a.now[0],
        Cand::Norm(_) => (a.now[0] * a.now[0] + a.now[1] * a.now[1] + a.now[2] * a.now[2]).sqrt(),
        Cand::Angle { back, positive, .. } => {
            let turn = atan2(a.now[1], a.now[2])?;
            let angle = a.now[0] + if back { -turn } else { turn };
            let (low, high) = if positive { (0.0, TAU) } else { (-PI, PI) };
            if angle >= high {
                angle - TAU
            } else if angle < low {
                angle + TAU
            } else {
                angle
            }
        }
        Cand::Track { gains, .. } => {
            let rate = |heading: f64, along: f64, across: f64| -> Option<f64> {
                let (sin, cos) = sin_cos(heading)?;
                Some(along * (gains[0] as f64 * sin + gains[1] as f64 * cos) + across * (gains[2] as f64 * sin + gains[3] as f64 * cos))
            };
            let now = rate(a.now[0], a.now[1], a.now[2])?;
            let before = rate(a.before[0]?, a.before[1]?, a.before[2]?)?;
            a.own? + a.dt? * (now + before) / 2.0
        }
        _ => return None,
    };
    if !number.is_finite() {
        return None;
    }
    let (k, frac) = domain.nearest(number);
    Some(Pred { k, frac })
}

/// What a prediction from beyond the row's own stream has to go on.
struct Beyond<'a> {
    own: Option<(i64, f64)>,
    twin: Option<[(i64, f64); 2]>,
    up: Option<(&'a [Val], &'a [Val])>,
}

/// Predictions from beyond the row's own stream.
fn beyond(cand: &Cand, domain: Domain, b: &Beyond) -> Option<Pred> {
    let (own_k, own) = b.own?;
    let step = |col: u16| -> Option<(f64, f64)> {
        let (now, was) = b.up?;
        Some((now.get(col as usize)?.number()?, was.get(col as usize)?.number()?))
    };
    let number = match *cand {
        Cand::Twin => {
            let [now, was] = b.twin?;
            if !matches!(domain, Domain::Bits(_)) {
                return Some(Pred { k: own_k.wrapping_add(now.0.wrapping_sub(was.0)), frac: 0.0 });
            }
            own + (now.1 - was.1)
        }
        Cand::Up(col, gain) => {
            let (now, was) = step(col)?;
            own + gain as f64 * (now - was)
        }
        Cand::Drive { speed, gear, pair } => {
            let (gear, gear_was) = step(gear)?;
            if gear != gear_was {
                return None;
            }
            let (now, was) = step(speed)?;
            if pair {
                let [theirs, theirs_was] = b.twin?;
                (own + theirs_was.1) * (now / was) - theirs.1
            } else {
                own * (now / was)
            }
        }
        _ => return None,
    };
    if !number.is_finite() {
        return None;
    }
    let (k, frac) = domain.nearest(number);
    Some(Pred { k, frac })
}

/// The line through a stream's last two values, `ratio` being how long this step is compared
/// to the last.
fn line(domain: Domain, h: &Hist, ratio: f64) -> Option<Pred> {
    if h.n < 2 || !(0.0..=64.0).contains(&ratio) {
        return None;
    }
    match domain {
        Domain::Bits(_) => {
            let number = h.v[0] + (h.v[0] - h.v[1]) * ratio;
            number.is_finite().then(|| Pred { k: domain.nearest(number).0, frac: 0.0 })
        }
        _ if ratio == 1.0 => Some(Pred { k: h.k[0].wrapping_add(h.k[0].wrapping_sub(h.k[1])), frac: 0.0 }),
        _ => {
            let x = h.k[0].wrapping_sub(h.k[1]) as f64 * ratio;
            let step = round(x);
            Some(Pred { k: h.k[0].wrapping_add(step as i64), frac: if step.abs() < 9.0e15 { x - step } else { 0.0 } })
        }
    }
}

/// The curve through a stream's last three values, for rows evenly spaced in time.
fn quad(domain: Domain, h: &Hist) -> Option<Pred> {
    if h.n < 3 {
        return None;
    }
    match domain {
        Domain::Bits(_) => {
            let number = 3.0 * (h.v[0] - h.v[1]) + h.v[2];
            number.is_finite().then(|| Pred { k: domain.nearest(number).0, frac: 0.0 })
        }
        _ => Some(Pred { k: h.k[0].wrapping_sub(h.k[1]).wrapping_mul(3).wrapping_add(h.k[2]), frac: 0.0 }),
    }
}

/// Period-2 step: last value plus the change two rows back (alternating steps or half-rate updates).
fn alt(domain: Domain, h: &Hist) -> Option<Pred> {
    if h.n < 3 {
        return None;
    }
    match domain {
        Domain::Bits(_) => {
            let number = h.v[0] + (h.v[1] - h.v[2]);
            number.is_finite().then(|| Pred { k: domain.nearest(number).0, frac: 0.0 })
        }
        _ => Some(Pred { k: h.k[0].wrapping_add(h.k[1].wrapping_sub(h.k[2])), frac: 0.0 }),
    }
}

/// True if two steps in time are the same length, or there is no time to go by.
fn even(a: f64, b: f64) -> bool {
    let ratio = a / b;
    ratio.is_nan() || (ratio - 1.0).abs() < 1.0e-6
}

struct ColModel {
    null: [Prob; 2],
    /// Whether a value leaves the coarser grid its stream has kept to.
    finer: Prob,
    /// For half-rate streams (`Cand::Alt`): whether an expected hold row moved after all.
    hold: Prob,
    has_alt: bool,
    res: Option<Box<ResModel>>,
    /// For generic columns: the kind, by the kind before.
    kinds: Vec<Prob>,
    same: Prob,
    /// For key columns: the key, by the key of the row before.
    keys: Vec<Option<Box<[Prob; 256]>>>,
}

impl ColModel {
    fn new(mode: &Mode) -> Self {
        ColModel {
            null: [Prob::default(); 2],
            finer: Prob::default(),
            hold: Prob::default(),
            has_alt: matches!(mode, Mode::Num { cands, .. } if cands.contains(&Cand::Alt)),
            res: (!matches!(mode, Mode::Const(_) | Mode::Key)).then(|| Box::new(ResModel::new())),
            kinds: if *mode == Mode::Generic { vec![Prob::default(); 16 * 16] } else { Vec::new() },
            same: Prob::default(),
            keys: if *mode == Mode::Key { (0..256).map(|_| None).collect() } else { Vec::new() },
        }
    }
}

/// Where the bits of a class went, for tuning.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub cols: Vec<f64>,
    pub ids: f64,
    /// With a key given here, the rows of that stream are also counted on their own.
    pub split: Option<u32>,
    pub split_cols: Vec<f64>,
    pub split_rows: usize,
}

/// Codes a class's rows: writes `table` when `c` encodes, fills it in when `c` decodes (it
/// then has to be [`Table::blank`]).
pub fn code_rows<C: Coder>(
    c: &mut C,
    desc: &ClassDesc,
    table: &mut Table,
    lits: &mut Lits,
    mut tally: Option<&mut Tally>,
    parents: Option<Parents>,
) -> Result<()> {
    let ncols = table.ncols;
    if desc.cols.len() != ncols {
        return Err(Error::corrupt("a chunk's column description doesn't fit its rows"));
    }
    let link_col = desc.link.map(|link| link.col as usize);
    if link_col.is_some() && parents.is_none() {
        return Err(Error::corrupt("a chunk's rows follow a table it doesn't have"));
    }
    if !desc.check_parent(parents.map(|parents| parents.desc)) {
        return Err(Error::corrupt("a chunk's rows are predicted from columns the table they belong to doesn't have"));
    }
    let order = desc.order()?;
    let decoding = c.decoding();
    let mut models: Vec<ColModel> = desc.cols.iter().map(ColModel::new).collect();
    let mut hists: Vec<Hist> = Vec::new();
    let mut streams: HashMap<(bool, u32, u32), usize> = HashMap::new();
    let mut last = vec![(false, 0i64); ncols];
    let mut prev_keys = [0u32; 4];
    let mut numbers = vec![f64::NAN; ncols];
    let mut id_model = ResModel::new();
    let mut id_hist = Hist::started();
    let mut prev_id = 0i64;
    let far = desc.fars().next().is_some();
    let mut owners: Vec<Option<i64>> = Vec::new();
    let mut twin_of: Vec<Option<usize>> = Vec::new();
    let mut last_owner: Option<(i64, Option<Place>)> = None;
    // For folded tables: whether a row is from an interior page, by how many rows it has been
    // since the last one that was; and whether it is from another page than that one
    let mut inner_model = [Prob::default(); 64];
    let mut page_model = Prob::default();
    let (mut since_inner, mut inner_page, mut next_left) = (0usize, 0u16, 0usize);
    if table.folded && table.inner.len() != table.rows {
        return Err(Error::corrupt("a chunk's index rows don't add up"));
    }
    if let Some(tally) = tally.as_deref_mut() {
        tally.cols.resize(ncols, 0.0);
        tally.split_cols.resize(ncols, 0.0);
    }

    // Constants are the same value in every row
    let mut consts = vec![Val::NULL; ncols];
    for (col, mode) in desc.cols.iter().enumerate() {
        if let Mode::Const(val) = mode {
            consts[col] = *val;
            if kind::is_bytes(val.kind) && decoding {
                let bytes = desc.arena.get(val.span()).ok_or_else(|| Error::corrupt("a chunk's constant runs out"))?;
                consts[col] = Val::bytes(val.kind, table.arena.len(), bytes.len());
                table.arena.extend_from_slice(bytes);
            }
        }
    }

    for row in 0..table.rows {
        let mut spent = c.spent();
        let mut inner = false;
        if table.folded {
            let given = table.inner[row];
            inner = c.bit(&mut inner_model[since_inner.min(63)], given != 0);
            if inner {
                if c.bit(&mut page_model, given != inner_page) {
                    inner_page = c.raw(given as u64, 16) as u16;
                }
                if inner_page == 0 || next_left >= table.lefts.len() {
                    return Err(Error::corrupt("a chunk's index rows don't add up"));
                }
                since_inner = 0;
            } else {
                since_inner += 1;
            }
            table.inner[row] = if inner { inner_page } else { 0 };
        }
        // The row's id, or the page below it, is usually one more than the last
        if table.kind != INDEX_LEAF || inner {
            let slot = if table.folded { next_left } else { row };
            next_left += 1;
            let given = if table.kind == TABLE_LEAF { table.rowids[row] } else { table.lefts[slot] as i64 };
            let guess = prev_id.wrapping_add(1);
            let level = id_hist.level();
            let r = code_residual(c, &mut id_model, &mut id_hist, level, 2, given.wrapping_sub(guess));
            prev_id = guess.wrapping_add(r);
            if table.kind == TABLE_LEAF {
                table.rowids[row] = prev_id;
            } else {
                table.lefts[slot] = prev_id as u32;
            }
        }
        if let Some(tally) = tally.as_deref_mut() {
            tally.ids += c.spent() - spent;
            spent = c.spent();
        }

        let vals = &mut table.vals[row * ncols..(row + 1) * ncols];
        numbers.fill(f64::NAN);
        let mut key = 0u32;
        for (i, key_col) in desc.keys.iter().enumerate() {
            let col = *key_col as usize;
            let tree = models[col].keys[prev_keys[i] as usize].get_or_insert_with(|| Box::new([Prob::default(); 256]));
            let value = c.tree(&mut tree[..], 8, vals[col].bits as u32 & 0xFF);
            vals[col] = Val::int(value as i64);
            prev_keys[i] = value;
            key = key << 8 | value;
            numbers[col] = value as f64;
            if let Some(tally) = tally.as_deref_mut() {
                tally.cols[col] += c.spent() - spent;
                spent = c.spent();
            }
        }
        let apart = tally.as_deref().is_some_and(|tally| tally.split == Some(key));
        if let Some(tally) = tally.as_deref_mut() {
            tally.split_rows += apart as usize;
        }
        let mut now = f64::NAN;
        // A linking column is coded first, among the rows with the same keys; the rest of the
        // row then goes by the stream of the row it names as well
        let phases: &[bool] = if link_col.is_some() { &[true, false] } else { &[false] };
        for &first in phases {
        let owner = match (first, link_col, parents) {
            (false, Some(col), Some(parents)) => Some((numbers[col] as i64, parents)),
            _ => None,
        };
        let place = owner.and_then(|(id, parents)| match last_owner {
            Some((prev_id, prev_place)) if prev_id == id => prev_place,
            _ => {
                let p = parents.rows.get(&id).copied();
                last_owner = Some((id, p));
                p
            }
        });
        let parent = if owner.is_some() { place.map_or(u32::MAX, |place| place.stream) } else { 0 };
        let next = streams.len();
        let stream = *streams.entry((first, key, parent)).or_insert(next);
        if stream == next {
            hists.resize(hists.len() + ncols, Hist::default());
            if far {
                owners.push(None);
                let twin = if !first {
                    key.checked_sub(1).and_then(|k| streams.get(&(false, k, parent)).copied())
                } else {
                    None
                };
                twin_of.push(twin);
                if !first && key < u32::MAX {
                    if let Some(&after) = streams.get(&(false, key + 1, parent)) {
                        twin_of[after] = Some(stream);
                    }
                }
            }
        }
        let (mut twin, mut up) = (None, None);
        if let (true, Some((id, parents)), Some(place)) = (far, owner, place) {
            twin = twin_of[stream].filter(|&theirs| owners[theirs] == Some(id));
            owners[stream] = Some(id);
            up = parents.step(place);
        }
        // This stream's memory, and around it the other streams'
        let (earlier, rest) = hists.split_at_mut(stream * ncols);
        let (hs, later) = rest.split_at_mut(ncols);

        for &col in &order {
            if first != (Some(col) == link_col) {
                continue;
            }
            let input = vals[col];
            match &desc.cols[col] {
                Mode::Key => {}
                Mode::Const(_) => {
                    if decoding {
                        vals[col] = consts[col];
                    }
                }
                Mode::Num { domain, nullable, cands } => 'num: {
                    let model = &mut models[col];
                    if *nullable {
                        let null = c.bit(&mut model.null[hs[col].was_null as usize], input.kind == kind::NULL);
                        hs[col].was_null = null;
                        if null {
                            vals[col] = Val::NULL;
                            break 'num;
                        }
                    }
                    let h = hs[col];
                    let given = if decoding { 0 } else { domain.key(&input) };
                    let expect_hold = model.has_alt
                        && h.n >= 2
                        && (h.move_phase == 1 || h.move_phase == 2)
                        && (h.move_phase - 1) != h.phase;
                    if expect_hold && !c.bit(&mut model.hold, given != h.k[0]) {
                        let k = h.k[0];
                        let (val, number) = domain.value(k);
                        vals[col] = val;
                        numbers[col] = number;
                        let h = &mut hs[col];
                        h.k = [k, h.k[0], h.k[1]];
                        h.v = [number, h.v[0], h.v[1]];
                        h.t = [now, h.t[0], h.t[1]];
                        h.n = (h.n + 1).min(3);
                        h.phase ^= 1;
                        last[col] = (true, k);
                        break 'num;
                    }
                    let dt = (now - h.t[0]).is_finite().then_some(now - h.t[0]).filter(|dt| *dt >= 0.0 && h.n > 0);
                    let mut preds = [None; MAX_CANDS];
                    let ratio = if now.is_finite() { (now - h.t[0]) / (h.t[0] - h.t[1]) } else { 1.0 };
                    let ratio = if ratio.is_nan() { 1.0 } else { ratio };
                    for (i, cand) in cands.iter().enumerate() {
                        preds[i] = match cand {
                            Cand::Prev => (h.n > 0).then_some(Pred { k: h.k[0], frac: 0.0 }),
                            Cand::Line => line(*domain, &h, ratio),
                            Cand::Quad => {
                                let steps = [now - h.t[0], h.t[0] - h.t[1], h.t[1] - h.t[2]];
                                if even(steps[0], steps[1]) && even(steps[1], steps[2]) { quad(*domain, &h) } else { None }
                            }
                            Cand::Alt => alt(*domain, &h),
                            Cand::Last => last[col].0.then_some(Pred { k: last[col].1, frac: 0.0 }),
                            Cand::Mirror(other) => {
                                let other = *other as usize;
                                let own = line(*domain, &h, ratio).map(|pred| pred.k).or((h.n > 0).then_some(h.k[0]));
                                own.and_then(|own| {
                                    earlier
                                        .chunks_exact(ncols)
                                        .chain(later.chunks_exact(ncols))
                                        .filter(|theirs| theirs[other].n > 0)
                                        .map(|theirs| theirs[other].k[0].wrapping_neg())
                                        .min_by_key(|k| k.wrapping_sub(own).unsigned_abs())
                                        .map(|k| Pred { k, frac: 0.0 })
                                })
                            }
                            Cand::Twin | Cand::Up(..) | Cand::Drive { .. } => {
                                let theirs = twin.map(|twin| if twin < stream { &earlier[twin * ncols + col] } else { &later[(twin - stream - 1) * ncols + col] });
                                let theirs = theirs.filter(|theirs| theirs.n > 1 && !theirs.was_null);
                                let around = Beyond {
                                    own: (h.n > 0).then_some((h.k[0], h.v[0])),
                                    twin: theirs.map(|theirs| [(theirs.k[0], theirs.v[0]), (theirs.k[1], theirs.v[1])]),
                                    up,
                                };
                                beyond(cand, *domain, &around)
                            }
                            cand => {
                                let mut around = Around { own: (h.n > 0).then_some(h.v[0]), now: [f64::NAN; 3], before: [None; 3], dt };
                                let mut whole = true;
                                for (i, need) in cand.needs().into_iter().enumerate() {
                                    if let Some(need) = need {
                                        // Coded earlier in this row, so its last value is this row's
                                        let other = &hs[need as usize];
                                        around.now[i] = numbers[need as usize];
                                        around.before[i] = (other.n > 1).then_some(other.v[1]);
                                        whole &= around.now[i].is_finite();
                                    }
                                }
                                if whole { cross(cand, *domain, &around) } else { None }
                            }
                        };
                    }
                    // The prediction that has been closest lately
                    let mut best: Option<(Pred, f64)> = None;
                    for (i, pred) in preds.iter().enumerate() {
                        if let Some(pred) = pred {
                            if best.is_none_or(|(_, err)| h.err[i] < err) {
                                best = Some((*pred, h.err[i]));
                            }
                        }
                    }
                    let level = if h.n == 0 { FIRST } else { h.level() };
                    let pred = match best {
                        Some((pred, _)) => pred,
                        None => Pred { k: if last[col].0 { last[col].1 } else { 0 }, frac: 0.0 },
                    };
                    let res = model.res.as_mut().expect("number columns have a model");
                    // A stream whose values have all been multiples of a bigger step (a car
                    // whose data came over the network) is coded in that step
                    let coarse = if matches!(domain, Domain::Bits(_)) || h.coarse >= 64 { 0 } else { h.coarse.min(40) as u32 };
                    let mask = (1i64 << coarse) - 1;
                    let k = if coarse > 0 && !c.bit(&mut model.finer, given & mask != 0) {
                        let base = pred.k.wrapping_add(1i64 << (coarse - 1)) >> coarse;
                        let frac = (pred.k.wrapping_sub(base << coarse) as f64 + pred.frac) / (1i64 << coarse) as f64;
                        let fb = (((frac + 0.5) * 5.0) as usize).min(4);
                        let r = code_residual(c, res, &mut hs[col], level, fb, (given >> coarse).wrapping_sub(base));
                        base.wrapping_add(r) << coarse
                    } else {
                        let fb = (((pred.frac + 0.5) * 5.0) as usize).min(4);
                        let r = code_residual(c, res, &mut hs[col], level, fb, given.wrapping_sub(pred.k));
                        pred.k.wrapping_add(r)
                    };
                    let (val, number) = domain.value(k);
                    vals[col] = val;
                    numbers[col] = number;
                    let h = &mut hs[col];
                    for (i, pred) in preds.iter().enumerate() {
                        if let Some(pred) = pred {
                            let off = k.wrapping_sub(pred.k).unsigned_abs().min(1 << 40) as f64;
                            h.err[i] = h.err[i] * 0.75 + off * 0.25;
                        }
                    }
                    if h.n > 0 && k != h.k[0] {
                        h.move_phase |= 1 << h.phase;
                    }
                    h.phase ^= 1;
                    h.k = [k, h.k[0], h.k[1]];
                    h.v = [number, h.v[0], h.v[1]];
                    h.t = [now, h.t[0], h.t[1]];
                    h.n = (h.n + 1).min(3);
                    h.coarse = if h.coarse == 255 { k.trailing_zeros() as u8 } else { h.coarse.min(k.trailing_zeros() as u8) };
                    last[col] = (true, k);
                }
                Mode::Generic => {
                    let model = &mut models[col];
                    let h = &mut hs[col];
                    let from = h.kind as usize * 16;
                    let kind = c.tree(&mut model.kinds[from..from + 16], 4, input.kind as u32) as u8;
                    let res = model.res.as_mut().expect("generic columns have a model");
                    vals[col] = match kind {
                        kind::NULL => Val::NULL,
                        kind::ZERO => Val { kind, bits: 0 },
                        kind::ONE => Val { kind, bits: 1 },
                        kind::INT1..=kind::FLOAT => {
                            // Floats and integers each follow on from the last of their own
                            let slot = (kind == kind::FLOAT) as usize;
                            let given = if kind == kind::FLOAT {
                                Domain::ordered(f64::from_bits(input.bits), 0)
                            } else {
                                input.bits as i64
                            };
                            let level = h.level();
                            let r = code_residual(c, res, h, level, 2, given.wrapping_sub(h.k[slot]));
                            let k = h.k[slot].wrapping_add(r);
                            h.k[slot] = k;
                            if kind == kind::FLOAT {
                                let mag = if k >= 0 { k as u64 } else { (-(k + 1)) as u64 | 1 << 63 };
                                Val { kind, bits: mag }
                            } else {
                                Val { kind, bits: k as u64 }
                            }
                        }
                        kind::TEXT | kind::BLOB => {
                            let before = h.text.0 as usize..h.text.0 as usize + h.text.1 as usize;
                            let same = !decoding && table.arena.get(input.span()) == table.arena.get(before.clone());
                            if c.bit(&mut model.same, !same) {
                                let len = c.varint(input.span().len() as u64) as usize;
                                if decoding {
                                    let at = table.arena.len();
                                    table.arena.extend_from_slice(lits.take(len)?);
                                    h.text = (at as u32, len as u32);
                                } else {
                                    lits.buf.extend_from_slice(&table.arena[input.span()]);
                                    h.text = (input.span().start as u32, len as u32);
                                }
                            }
                            if decoding { Val::bytes(kind, h.text.0 as usize, h.text.1 as usize) } else { input }
                        }
                        _ => return Err(Error::corrupt("a chunk holds a value of no known kind")),
                    };
                    h.kind = kind;
                }
            }
            if desc.time == Some(col as u16) {
                now = numbers[col];
            }
            if let Some(tally) = tally.as_deref_mut() {
                tally.cols[col] += c.spent() - spent;
                if apart {
                    tally.split_cols[col] += c.spent() - spent;
                }
                spent = c.spent();
            }
        }
        }
    }
    if table.folded && next_left != table.lefts.len() {
        return Err(Error::corrupt("a chunk's index rows don't add up"));
    }
    Ok(())
}

/// Where a row of a table is, for rows of another class that belong to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub stream: u32,
    pub row: u32,
    pub before: u32,
}

/// The table whose rows a class's rows belong to, for coding these.
#[derive(Clone, Copy)]
pub struct Parents<'a> {
    pub rows: &'a HashMap<i64, Place>,
    pub table: &'a Table,
    pub desc: &'a ClassDesc,
    /// The table's column names, where they are known. Only [`plan`] goes by them.
    pub names: &'a [String],
}

impl<'a> Parents<'a> {
    /// The row at a place and the row before it in its stream, if it has one.
    fn step(&self, place: Place) -> Option<(&'a [Val], &'a [Val])> {
        let ncols = self.table.ncols;
        let row = |row: u32| {
            let start = (row as usize).checked_mul(ncols)?;
            self.table.vals.get(start..start.checked_add(ncols)?)
        };
        Some((row(place.row)?, row(place.before)?))
    }
}

/// By row id, where each row of a table is: its stream is its key columns, as [`code_rows`]
/// puts them together.
pub fn stream_keys(desc: &ClassDesc, table: &Table) -> HashMap<i64, Place> {
    let mut keys = HashMap::with_capacity(table.rowids.len());
    let mut latest: HashMap<u32, u32> = HashMap::new();
    for (row, id) in table.rowids.iter().enumerate() {
        let vals = table.row(row);
        let key = desc.keys.iter().fold(0u32, |key, col| key << 8 | (vals[*col as usize].bits as u32 & 0xFF));
        let before = latest.insert(key, row as u32).unwrap_or(u32::MAX);
        keys.insert(*id, Place { stream: key, row: row as u32, before });
    }
    keys
}

/// A way columns hang together that their names give away. [`plan`] goes by one only where
/// the rows bear it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// `of` is the length of the arrow `parts` make.
    Norm { of: u16, parts: [u16; 3] },
    /// `of` is `base` turned by the angle of `y` over `x`.
    Angle { of: u16, base: u16, y: u16, x: u16 },
    /// `of` moves with the speeds `along` and `across` the `heading`.
    Track { of: u16, heading: u16, along: u16, across: u16 },
    /// `of` is the opposite of `other` in some other stream's row.
    Mirror { of: u16, other: u16 },
}

/// What the encoder knows about a class beyond its rows.
#[derive(Clone, Debug, Default)]
pub struct Hint {
    /// Column names, when the table is known.
    pub names: Vec<String>,
    pub relations: Vec<Relation>,
    /// A column that holds row ids of another table, and that table's class.
    pub link: Option<(u16, (u8, usize))>,
}

impl Hint {
    /// A hint for a table with these columns. Columns named the way a car's motion is are
    /// taken to hang together the way motion does.
    pub fn new(names: Vec<String>) -> Hint {
        let at = |name: &str| names.iter().position(|have| have == name).map(|col| col as u16);
        let mut relations = Vec::new();
        let (along, across) = (at("velocity_longitudinal"), at("velocity_lateral"));
        if let (Some(of), Some(along), Some(across), Some(up)) = (at("speed"), along, across, at("velocity_vertical")) {
            relations.push(Relation::Norm { of, parts: [along, across, up] });
        }
        if let (Some(heading), Some(along), Some(across)) = (at("heading"), along, across) {
            if let Some(of) = at("course") {
                relations.push(Relation::Angle { of, base: heading, y: across, x: along });
            }
            for axis in ["position_x", "position_y", "position_z"] {
                if let Some(of) = at(axis) {
                    relations.push(Relation::Track { of, heading, along, across });
                }
            }
        }
        for (ahead, behind) in [("gap_to_car_ahead", "gap_to_car_behind"), ("gap_to_place_ahead", "gap_to_place_behind")] {
            if let (Some(ahead), Some(behind)) = (at(ahead), at(behind)) {
                relations.push(Relation::Mirror { of: ahead, other: behind });
                relations.push(Relation::Mirror { of: behind, other: ahead });
            }
        }
        Hint { names, relations, link: None }
    }
}

/// Bits a distance costs, near enough to compare predictions.
fn bits_of(distance: i64) -> f64 {
    (64 - distance.unsigned_abs().leading_zeros()) as f64 + 1.0
}

/// The domain a column's values fit, if they are all numbers stored the way SQLite stores
/// them. `nullable` is set if some are null.
fn domain_of(table: &Table, col: usize) -> Option<(Domain, bool)> {
    let mut nullable = false;
    let mut all_int = true;
    let mut grid = 0i32;
    let mut grid_ok = true;
    let mut biggest = 0.0f64;
    let mut shift = 63u32;
    for val in table.col(col) {
        if val.kind == kind::NULL {
            nullable = true;
            continue;
        }
        let number = val.number()?;
        all_int &= kind::is_int(val.kind);
        biggest = biggest.max(number.abs());
        let bits = number.to_bits() & (u64::MAX >> 1);
        if bits == 0 {
            continue;
        }
        shift = shift.min(bits.trailing_zeros());
        let exp = (bits >> 52) as i32 - 1023;
        if exp == -1023 || exp == 1024 {
            grid_ok = false;
            continue;
        }
        let lowest = exp - 52 + ((bits & ((1 << 52) - 1)) | 1 << 52).trailing_zeros() as i32;
        grid = grid.max(-lowest);
    }
    let domain = if all_int {
        Domain::Int
    } else if grid_ok && grid <= 40 && biggest * pow2(grid) < pow2(51) {
        Domain::Grid(grid as u8)
    } else {
        if biggest < pow2(40) {
            for p in 0..TICKS.len() {
                let cand = Domain::Tick(p as u8);
                if table.col(col).take(16).all(|val| val.kind == kind::NULL || cand.value(cand.key(val)).0 == *val)
                    && table.col(col).all(|val| val.kind == kind::NULL || cand.value(cand.key(val)).0 == *val)
                {
                    return Some((cand, nullable));
                }
            }
        }
        Domain::Bits(shift.min(52) as u8)
    };
    // Every value has to come back as it is, kind and all
    table
        .col(col)
        .all(|val| val.kind == kind::NULL || domain.value(domain.key(val)).0 == *val)
        .then_some((domain, nullable))
}

/// Predictions from other columns found worth having: for each column, of which kind and from
/// which column. Finding them takes a while, and what holds for one chunk of a table mostly
/// holds for the next, so they are handed on.
pub type Pairs = Vec<Vec<(u8, u16)>>;

/// Decides how to code a class by looking at its rows. `known` is what an earlier chunk of the
/// same class found; what this one used (or found, without `known`) comes back.
///
/// `parent` is for a class whose hint names a linking column: which class the other table is
/// in this chunk, and the stream of each of its rows.
pub fn plan(table: &Table, hint: Option<&Hint>, known: Option<&Pairs>, parent: Option<(u16, Parents)>) -> (ClassDesc, Pairs) {
    let ncols = table.ncols;
    let mut desc = ClassDesc::default();
    if table.rows == 0 {
        desc.cols = vec![Mode::Generic; ncols];
        return (desc, vec![Vec::new(); ncols]);
    }
    let name = |col: usize| hint.and_then(|hint| hint.names.get(col)).map(String::as_str);

    // What each column could be
    let mut domains: Vec<Option<(Domain, bool)>> = Vec::with_capacity(ncols);
    for col in 0..ncols {
        let first = table.vals[col];
        let bytes = |val: &Val| table.arena.get(val.span());
        let constant = table.col(col).all(|val| {
            val.kind == first.kind && if kind::is_bytes(val.kind) { bytes(val) == bytes(&first) } else { val.bits == first.bits }
        });
        if constant {
            let val = if kind::is_bytes(first.kind) {
                let at = desc.arena.len();
                desc.arena.extend_from_slice(&table.arena[first.span()]);
                Val::bytes(first.kind, at, first.span().len())
            } else {
                first
            };
            desc.cols.push(Mode::Const(val));
            domains.push(None);
            continue;
        }
        let domain = domain_of(table, col);
        desc.cols.push(match domain {
            Some((domain, nullable)) => Mode::Num { domain, nullable, cands: Vec::new() },
            None => Mode::Generic,
        });
        domains.push(domain);
    }

    // The time column: named so, or else none
    let time = (0..ncols).find(|col| name(*col) == Some("session_time") && matches!(domains[*col], Some((Domain::Grid(_) | Domain::Tick(_) | Domain::Bits(_), _))));
    desc.time = time.map(|col| col as u16);
    // A few stretches of rows from across the table stand for all of them: `picks` are their
    // rows, and `fresh` marks where a stretch starts, with nothing before it to go by. What
    // follows counts in picks, not in the table's rows.
    const STRETCHES: usize = 4;
    const STRETCH: usize = 1000;
    let mut picks: Vec<usize> = Vec::new();
    let mut fresh: Vec<bool> = Vec::new();
    if table.rows <= STRETCHES * STRETCH {
        picks.extend(0..table.rows);
        fresh.resize(table.rows, false);
    } else {
        for stretch in 0..STRETCHES {
            let start = table.rows / STRETCHES * stretch;
            picks.extend(start..start + STRETCH);
            fresh.extend((0..STRETCH).map(|at| at == 0));
        }
    }
    fresh[0] = true;
    let rows = picks.len();
    let times: Vec<f64> = match time {
        Some(time) => picks.iter().map(|row| table.row(*row)[time].number().unwrap_or(f64::NAN)).collect(),
        None => Vec::new(),
    };
    // The column that says which row of another table a row belongs to, and for each pick the
    // stream of that row
    let link: Option<(usize, u16, Vec<u32>)> = match (hint.and_then(|hint| hint.link), parent) {
        (Some((col, _)), Some((class, parents))) if domains.get(col as usize) == Some(&Some((Domain::Int, false))) => {
            let col = col as usize;
            let theirs = picks.iter().map(|row| parents.rows.get(&(table.row(*row)[col].bits as i64)).map_or(u32::MAX, |place| place.stream));
            Some((col, class, theirs.collect()))
        }
        _ => None,
    };
    let streams_for = |keys: &[usize], linked: bool| -> (Vec<u32>, usize) {
        let mut streams: HashMap<(u32, u32), u32> = HashMap::new();
        let stream_of = picks
            .iter()
            .enumerate()
            .map(|(at, row)| {
                let vals = table.row(*row);
                let key = keys.iter().fold(0u32, |key, col| key << 8 | vals[*col].bits as u32);
                let theirs = match &link {
                    Some((_, _, theirs)) if linked => theirs[at],
                    _ => 0,
                };
                let next = streams.len() as u32;
                *streams.entry((key, theirs)).or_insert(next)
            })
            .collect();
        (stream_of, streams.len())
    };
    // What a column's rows cost with each way of predicting: from the stream's last value,
    // from the line through its last two, from the class's last value, quad, and period-2 alt
    let costs = |col: usize, domain: Domain, stream_of: &[u32], nstreams: usize| -> [f64; 5] {
        let is_time = time == Some(col);
        let mut hists = vec![Hist::default(); nstreams];
        let mut last: Option<i64> = None;
        let mut cost = [0.0f64; 5];
        let mut parity_moves = vec![[0u32; 2]; nstreams];
        let mut alt_hold_rows = vec![0u32; nstreams];
        for (row, pick) in picks.iter().enumerate() {
            if fresh[row] {
                hists.fill(Hist::default());
                last = None;
            }
            let val = &table.row(*pick)[col];
            if val.kind == kind::NULL {
                continue;
            }
            let s = stream_of[row] as usize;
            let h = &mut hists[s];
            let now = if is_time || times.is_empty() { f64::NAN } else { times[row] };
            let k = domain.key(val);
            let ratio = if now.is_finite() { (now - h.t[0]) / (h.t[0] - h.t[1]) } else { 1.0 };
            let fallback = if h.n > 0 { h.k[0] } else { last.unwrap_or(0) };
            let guesses = [
                Some(fallback),
                line(domain, h, if ratio.is_nan() { 1.0 } else { ratio }).map(|pred| pred.k),
                last,
                quad(domain, h).map(|pred| pred.k),
                alt(domain, h).map(|pred| pred.k),
            ];
            let expect_hold = h.n >= 2 && (h.move_phase == 1 || h.move_phase == 2) && (h.move_phase - 1) != h.phase;
            if expect_hold && k == h.k[0] {
                alt_hold_rows[s] += 1;
            }
            for (i, guess) in guesses.iter().enumerate() {
                cost[i] += bits_of(k.wrapping_sub(guess.unwrap_or(fallback)));
            }
            if h.n > 0 && k != h.k[0] {
                h.move_phase |= 1 << h.phase;
                parity_moves[s][h.phase as usize] += 1;
            }
            h.phase ^= 1;
            h.k = [k, h.k[0], h.k[1]];
            h.v = [domain.value(k).1, h.v[0], h.v[1]];
            h.t = [now, h.t[0], h.t[1]];
            h.n = (h.n + 1).min(3);
            last = Some(k);
        }
        // Only credit hold-phase savings for streams that strictly moved on one parity (>= 8 moves, 0 off-parity)
        for s in 0..nstreams {
            let [m0, m1] = parity_moves[s];
            if (m0 >= 8 && m1 == 0) || (m1 >= 8 && m0 == 0) {
                cost[4] -= alt_hold_rows[s] as f64 * 0.85;
            }
        }
        cost
    };

    // Columns a key could be: small whole numbers that are always there
    let keyable: Vec<usize> = (0..ncols)
        .filter(|col| {
            domains[*col] == Some((Domain::Int, false)) && table.col(*col).all(|val| (val.bits as i64) >= 0 && val.bits < 256)
        })
        .collect();
    // Columns that say how well a split into streams predicts
    let probes: Vec<(usize, Domain)> = (0..ncols)
        .filter_map(|col| match domains[col] {
            Some((domain @ (Domain::Grid(1..) | Domain::Tick(_) | Domain::Bits(_)), _)) => Some((col, domain)),
            _ => None,
        })
        .take(24)
        .collect();
    let row_cost = |keys: &[usize], linked: bool| -> (f64, usize) {
        let (stream_of, nstreams) = streams_for(keys, linked);
        let rows: f64 = probes.iter().map(|(col, domain)| costs(*col, *domain, &stream_of, nstreams).into_iter().fold(f64::MAX, f64::min)).sum();
        (rows, nstreams)
    };
    let split_cost = |keys: &[usize], linked: bool| -> f64 {
        let (rows, nstreams) = row_cost(keys, linked);
        // Each stream starts with a row that nothing predicts
        rows + nstreams as f64 * probes.len() as f64 * 24.0
    };
    let mut keys: Vec<usize> = Vec::new();
    let mut linked = false;
    if !probes.is_empty() {
        let mut best = split_cost(&keys, false);
        for _ in 0..2 {
            let mut pick = None;
            for col in keyable.iter().filter(|col| !keys.contains(col)) {
                let mut with = keys.clone();
                with.push(*col);
                let cost = split_cost(&with, false);
                if cost < best * 0.95 && pick.is_none_or(|(_, c)| cost < c) {
                    pick = Some((*col, cost));
                }
            }
            match pick {
                Some((col, cost)) => {
                    keys.push(col);
                    best = cost;
                }
                None => break,
            }
        }
        // Rows that go by another table's streams as well, where that helps or doesn't hurt
        // (even with one dominant parent stream, linking separates sparse streams and unlocks
        // twin and parent-row predictors). Use row_cost here so many sparse cars (each already
        // paying its own first-row residual) don't incur an artificial per-stream penalty.
        if let Some((col, _, theirs)) = &link {
            let may = !keys.contains(col) && time != Some(*col) && theirs.iter().filter(|&&s| s != u32::MAX).count() * 2 >= rows;
            let base_rows = row_cost(&keys, false).0;
            linked = may && row_cost(&keys, true).0 < base_rows * 0.95;
            if may && !linked && keys.len() < 2 {
                // It can take a key of the rows' own as well (which wheel) before either tells
                let mut pick = None;
                for key in keyable.iter().filter(|key| !keys.contains(key) && *key != col) {
                    let mut with = keys.clone();
                    with.push(*key);
                    let (rcost, nstreams) = row_cost(&with, true);
                    let cost = rcost + nstreams as f64 * probes.len() as f64 * 2.0;
                    if cost < base_rows * 0.95 && pick.is_none_or(|(_, c)| cost < c) {
                        pick = Some((*key, cost));
                    }
                }
                if let Some((key, _)) = pick {
                    keys.push(key);
                    linked = true;
                }
            }
            if may && !linked && row_cost(&keys, true).0 <= base_rows * 1.005 {
                linked = true;
            }
        }
    }
    for key in &keys {
        desc.cols[*key] = Mode::Key;
        desc.keys.push(*key as u16);
    }
    let link_col = match &link {
        Some((col, class, _)) if linked => {
            desc.link = Some(Link { col: *col as u16, parent: *class });
            Some(*col)
        }
        _ => None,
    };

    let (stream_of, nstreams) = streams_for(&keys, linked);
    // The linking column is coded apart from the others, and takes no part in what follows
    let nums: Vec<usize> = (0..ncols).filter(|col| matches!(desc.cols[*col], Mode::Num { .. }) && Some(*col) != link_col).collect();
    // Each row's row before it in its stream
    let mut prev_row = vec![u32::MAX; rows];
    let mut last_in = vec![u32::MAX; nstreams];
    for row in 0..rows {
        if fresh[row] {
            last_in.fill(u32::MAX);
        }
        let stream = stream_of[row] as usize;
        prev_row[row] = last_in[stream];
        last_in[stream] = row as u32;
    }
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); ncols];
    for col in &nums {
        values[*col] = picks.iter().map(|row| table.row(*row)[*col].number().unwrap_or(f64::NAN)).collect();
    }
    let time_at = |row: usize| if times.is_empty() { f64::NAN } else { times[row] };
    // For rows that go by another table's rows: each row's twin and parent row pair
    let mut twin_row = vec![u32::MAX; rows];
    let mut ups: Vec<Option<(&[Val], &[Val])>> = vec![None; rows];
    if let (Some(col), Some((_, _, theirs)), Some((_, parents))) = (link_col, &link, parent) {
        let mut latest: HashMap<(u32, u32), u32> = HashMap::new();
        for (at, pick) in picks.iter().enumerate() {
            if fresh[at] {
                latest.clear();
            }
            let vals = table.row(*pick);
            let Some(place) = parents.rows.get(&(vals[col].bits as i64)) else { continue };
            let key = keys.iter().fold(0u32, |key, col| key << 8 | vals[*col].bits as u32);
            let theirs = theirs[at];
            let twin = key.checked_sub(1).and_then(|key| latest.get(&(key, theirs)).copied());
            twin_row[at] = twin.filter(|twin| table.row(picks[*twin as usize])[col].bits == vals[col].bits).unwrap_or(u32::MAX);
            latest.insert((key, theirs), at as u32);
            ups[at] = parents.step(*place);
        }
    }
    let far_at = |cand: &Cand, domain: Domain, c: &[f64], row: usize, before: usize| -> Option<i64> {
        let both = |row: usize| (domain.nearest(c[row]).0, c[row]);
        let twin = Some(twin_row[row] as usize).filter(|twin| *twin != u32::MAX as usize && c[*twin].is_finite());
        let twin = twin.and_then(|twin| {
            let was = prev_row[twin] as usize;
            (was != u32::MAX as usize && c[was].is_finite()).then(|| [both(twin), both(was)])
        });
        beyond(cand, domain, &Beyond { own: Some(both(before)), twin, up: ups[row] }).map(|pred| pred.k)
    };
    // What another column offers for a row, and the change it is to explain
    let pair_at = |tag: u8, c: &[f64], w: &[f64], row: usize| -> Option<(f64, f64)> {
        let before = prev_row[row];
        if before == u32::MAX {
            return None;
        }
        let before = before as usize;
        let y = c[row] - c[before];
        let x = if tag == DELTA { w[row] - w[before] } else { (time_at(row) - time_at(before)) * (w[row] + w[before]) / 2.0 };
        (x.is_finite() && y.is_finite()).then_some((x, y))
    };
    // Changes far beyond the usual (a lap counter going back to zero) say nothing about how
    // two columns go together
    let usual = |c: &[f64]| -> f64 {
        let (mut sum, mut count) = (0.0, 0usize);
        for row in 0..rows {
            let before = prev_row[row];
            if before != u32::MAX && (c[row] - c[before as usize]).is_finite() {
                sum += (c[row] - c[before as usize]).abs();
                count += 1;
            }
        }
        8.0 * sum / count.max(1) as f64
    };
    let sums = |tag: u8, c: &[f64], w: &[f64], clip: f64| -> (f64, f64, f64) {
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for row in 0..rows {
            if let Some((x, y)) = pair_at(tag, c, w, row) {
                if y.abs() <= clip {
                    sxy += x * y;
                    sxx += x * x;
                    syy += y * y;
                }
            }
        }
        (sxy, sxx, syy)
    };
    let make = |tag: u8, col: usize, other: usize| -> Option<Cand> {
        if tag == COPY {
            return Some(Cand::Copy(other as u16));
        }
        let (sxy, sxx, _) = sums(tag, &values[col], &values[other], usual(&values[col]));
        let gain = (sxy / sxx) as f32;
        if !gain.is_finite() || gain == 0.0 {
            return None;
        }
        Some(if tag == DELTA { Cand::Delta(other as u16, gain) } else { Cand::Rate(other as u16, gain) })
    };
    // What a column's rows cost predicted from itself, and with another prediction to choose
    // as well, over the rows that have a row before them. Each stream goes by what suits it,
    // as it does when the rows are coded.
    let try_cross = |col: usize, domain: Domain, cand: &Cand| -> (f64, f64) {
        let c = &values[col];
        let needs = cand.needs();
        let mirror = match cand {
            Cand::Mirror(other) => Some(*other as usize),
            _ => None,
        };
        let mut latest: Vec<Option<i64>> = vec![None; if mirror.is_some() { nstreams } else { 0 }];
        // By stream: from the last value, from the line, and with the prediction
        let mut sums = vec![[0.0f64; 3]; nstreams];
        for row in 0..rows {
            if fresh[row] {
                latest.fill(None);
            }
            let stream = stream_of[row] as usize;
            let before = prev_row[row];
            if before != u32::MAX && c[row].is_finite() && c[before as usize].is_finite() {
                let before = before as usize;
                let k = domain.nearest(c[row]).0;
                let k1 = domain.nearest(c[before]).0;
                let prev_cost = bits_of(k.wrapping_sub(k1));
                let earlier = prev_row[before];
                let line = if earlier != u32::MAX && c[earlier as usize].is_finite() {
                    k1.wrapping_add(k1.wrapping_sub(domain.nearest(c[earlier as usize]).0))
                } else {
                    k1
                };
                let pred = if mirror.is_some() {
                    let theirs = latest.iter().enumerate().filter(|(other, _)| *other != stream);
                    theirs.filter_map(|(_, k)| k.map(i64::wrapping_neg)).min_by_key(|k| k.wrapping_sub(line).unsigned_abs())
                } else if cand.far() {
                    far_at(cand, domain, c, row, before)
                } else {
                    let dt = Some(time_at(row) - time_at(before)).filter(|dt| *dt >= 0.0);
                    let mut around = Around { own: Some(c[before]), now: [f64::NAN; 3], before: [None; 3], dt };
                    let mut whole = true;
                    for (i, need) in needs.iter().enumerate() {
                        if let Some(need) = need {
                            let w = &values[*need as usize];
                            around.now[i] = w[row];
                            around.before[i] = w[before].is_finite().then_some(w[before]);
                            whole &= w[row].is_finite();
                        }
                    }
                    if whole { cross(cand, domain, &around).map(|pred| pred.k) } else { None }
                };
                let sum = &mut sums[stream];
                sum[0] += prev_cost;
                sum[1] += bits_of(k.wrapping_sub(line));
                sum[2] += pred.map_or(prev_cost, |pred| bits_of(k.wrapping_sub(pred)));
            }
            if let Some(other) = mirror {
                let theirs = values[other][row];
                if theirs.is_finite() {
                    latest[stream] = Some(domain.nearest(theirs).0);
                }
            }
        }
        let own: f64 = sums.iter().map(|sum| sum[0].min(sum[1])).sum();
        let with: f64 = sums.iter().map(|sum| sum[0].min(sum[1]).min(sum[2])).sum();
        (own, with)
    };

    // The four factors that turn speeds along and across a heading into a column's steps
    let fit_track = |col: usize, heading: usize, along: usize, across: usize| -> Vec<Cand> {
        let (c, h, a, b) = (&values[col], &values[heading], &values[along], &values[across]);
        let clip = usual(c);
        let parts = |row: usize| -> Option<[f64; 4]> {
            let (sin, cos) = sin_cos(h[row])?;
            Some([a[row] * sin, a[row] * cos, b[row] * sin, b[row] * cos])
        };
        let mut m = [[0.0f64; 5]; 4];
        for row in 0..rows {
            let before = prev_row[row];
            if before == u32::MAX {
                continue;
            }
            let before = before as usize;
            let (dt, y) = (time_at(row) - time_at(before), c[row] - c[before]);
            let (Some(now), Some(then)) = (parts(row), parts(before)) else { continue };
            let x: [f64; 4] = std::array::from_fn(|i| dt * (now[i] + then[i]) / 2.0);
            if !(dt > 0.0) || !(y.abs() <= clip) || x.iter().any(|x| !x.is_finite()) {
                continue;
            }
            for i in 0..4 {
                for j in 0..4 {
                    m[i][j] += x[i] * x[j];
                }
                m[i][4] += x[i] * y;
            }
        }
        // Least squares, by elimination
        let size = (0..4).map(|i| m[i][i]).fold(0.0, f64::max);
        for i in 0..4 {
            let pivot = (i..4).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs())).unwrap_or(i);
            m.swap(i, pivot);
            if !(m[i][i].abs() > size * 1.0e-9) {
                return Vec::new();
            }
            for j in 0..4 {
                if j != i {
                    let factor = m[j][i] / m[i][i];
                    for k in i..5 {
                        m[j][k] -= factor * m[i][k];
                    }
                }
            }
        }
        let gains: [f32; 4] = std::array::from_fn(|i| (m[i][4] / m[i][i]) as f32);
        if gains.iter().any(|gain| !gain.is_finite()) {
            return Vec::new();
        }
        // Axes that line up make the factors whole
        let whole = gains.map(|gain| if (gain - gain.round()).abs() < 0.02 { gain.round() } else { gain });
        let cand = |gains: [f32; 4]| Cand::Track { heading: heading as u16, along: along as u16, across: across as u16, gains };
        if whole == gains { vec![cand(gains)] } else { vec![cand(gains), cand(whole)] }
    };
    let is_num = |col: u16| matches!(desc.cols.get(col as usize), Some(Mode::Num { .. })) && time != Some(col as usize);
    // The predictions the hint's relations offer, and what part of a column's cost is left
    // with each
    let mut named: Vec<Vec<(f64, Cand)>> = vec![Vec::new(); ncols];
    for relation in hint.map_or(&[][..], |hint| &hint.relations[..]) {
        let (of, offers) = match *relation {
            Relation::Norm { of, parts } => (of, vec![Cand::Norm(parts)]),
            Relation::Angle { of, base, y, x } => {
                // Angles are kept either side of zero, or from zero up
                let positive = (of as usize) < ncols
                    && table.col(of as usize).all(|val| val.number().is_none_or(|v| v >= 0.0))
                    && table.col(of as usize).any(|val| val.number().is_some_and(|v| v > PI));
                (of, vec![Cand::Angle { base, y, x, back: false, positive }, Cand::Angle { base, y, x, back: true, positive }])
            }
            Relation::Track { of, heading, along, across } => {
                let fits = if [of, heading, along, across].into_iter().all(is_num) && time.is_some() {
                    fit_track(of as usize, heading as usize, along as usize, across as usize)
                } else {
                    Vec::new()
                };
                (of, fits)
            }
            Relation::Mirror { of, other } => (of, vec![Cand::Mirror(other)]),
        };
        let col = of as usize;
        let Some(Mode::Num { domain, .. }) = desc.cols.get(col) else { continue };
        let domain = *domain;
        let mut best: Option<(f64, Cand)> = None;
        for cand in offers {
            let fine = match cand {
                Cand::Mirror(other) => matches!(desc.cols.get(other as usize), Some(Mode::Num { domain: theirs, .. }) if *theirs == domain),
                _ => true,
            };
            if !fine || time == Some(col) || !cand.refs().all(|r| r != col && is_num(r as u16)) {
                continue;
            }
            let (own, with) = try_cross(col, domain, &cand);
            if with < own * 0.97 - 32.0 && best.is_none_or(|(left, _)| with / own < left) {
                best = Some((with / own, cand));
            }
        }
        named[col].extend(best);
    }

    // No column may end up predicted from itself by way of others. What the names say comes
    // before what is found by looking.
    let circle = |from: &[Vec<usize>], col: usize, cand: &Cand| -> bool {
        let mut stack: Vec<usize> = cand.refs().collect();
        let mut seen = vec![false; ncols];
        while let Some(at) = stack.pop() {
            if at == col {
                return true;
            }
            if !std::mem::replace(&mut seen[at], true) {
                stack.extend(&from[at]);
            }
        }
        false
    };
    let mut from: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    for col in 0..ncols {
        let mut kept = Vec::new();
        for (left, cand) in std::mem::take(&mut named[col]) {
            if !circle(&from, col, &cand) {
                from[col].extend(cand.refs());
                kept.push((left, cand));
            }
        }
        named[col] = kept;
    }

    let pairs: Pairs = match known {
        Some(known) if known.len() == ncols => known.clone(),
        _ => {
            let mut found: Vec<(f64, usize, u8, usize)> = Vec::new();
            for &col in &nums {
                let Mode::Num { domain, .. } = desc.cols[col] else { continue };
                if time == Some(col) {
                    continue;
                }
                let c = &values[col];
                let clip = usual(c);
                let mut short: Vec<(f64, u8, usize)> = Vec::new();
                for &other in &nums {
                    if other == col {
                        continue;
                    }
                    let w = &values[other];
                    let (mut same_nz, mut both_nz) = (0usize, 0usize);
                    for row in 0..rows {
                        if c[row].is_finite() && w[row].is_finite() && (c[row] != 0.0 || w[row] != 0.0) {
                            both_nz += 1;
                            same_nz += (c[row] == w[row]) as usize;
                        }
                    }
                    if both_nz > 0 && same_nz * 3 > both_nz {
                        short.push((2.0 + same_nz as f64 / both_nz as f64, COPY, other));
                    }
                    for tag in [DELTA, RATE] {
                        if tag == RATE && time.is_none() {
                            continue;
                        }
                        let (sxy, sxx, syy) = sums(tag, c, w, clip);
                        let fit = sxy * sxy / (sxx * syy);
                        if fit > 0.2 {
                            short.push((fit, tag, other));
                        }
                    }
                }
                short.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (_, tag, other) in short.into_iter().take(6) {
                    let Some(cand) = make(tag, col, other) else { continue };
                    let (own, with) = try_cross(col, domain, &cand);
                    if with < own * 0.97 - 32.0 {
                        found.push((own - with, col, tag, other));
                    }
                }
            }
            // The biggest savings first, as long as no column ends up predicted from itself
            found.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut pairs: Pairs = vec![Vec::new(); ncols];
            let mut links = from.clone();
            for (_, col, tag, other) in found {
                if pairs[col].len() >= 2 || pairs[col].iter().any(|(_, r)| *r as usize == other) {
                    continue;
                }
                if !circle(&links, col, &Cand::Copy(other as u16)) {
                    links[col].push(other);
                    pairs[col].push((tag, other as u16));
                }
            }
            pairs
        }
    };


    // Which predictions each column gets, the likeliest first: tried on the rows themselves
    let mut chosen: Vec<Vec<(f64, Cand)>> = vec![Vec::new(); ncols];
    let mut owns = vec![0.0f64; ncols];
    for col in 0..ncols {
        let Mode::Num { domain, .. } = desc.cols[col] else { continue };
        let cost = costs(col, domain, &stream_of, nstreams);
        owns[col] = cost[0].min(cost[1]);
        chosen[col].push((cost[0], Cand::Prev));
        if cost[1] < cost[0] * 1.08 {
            chosen[col].push((cost[1], Cand::Line));
        }
        if cost[3] < owns[col] * 0.97 {
            chosen[col].push((cost[3], Cand::Quad));
        }
        if cost[4] < owns[col] * 0.97 {
            chosen[col].push((cost[4], Cand::Alt));
        }
        if cost[2] < cost[0] * 0.9 {
            chosen[col].push((cost[2], Cand::Last));
        }
    }
    for col in 0..ncols {
        for (left, cand) in &named[col] {
            chosen[col].push((owns[col] * left, *cand));
        }
    }
    for col in 0..ncols {
        let Mode::Num { domain, .. } = desc.cols[col] else { continue };
        for (tag, other) in &pairs[col] {
            let other = *other as usize;
            if other == col || !matches!(desc.cols[other], Mode::Num { .. }) || time == Some(col) {
                continue;
            }
            if Some(col) == link_col || Some(other) == link_col {
                continue;
            }
            let Some(cand) = make(*tag, col, other) else { continue };
            if circle(&from, col, &cand) {
                continue;
            }
            let (without, with) = try_cross(col, domain, &cand);
            from[col].push(other);
            chosen[col].push((owns[col] * with / without.max(1.0), cand));
        }
    }
    // Predictions from beyond a row's own stream, for rows that belong to another table's.
    if let (Some(_), Some((_, parents))) = (link_col, parent) {
        let theirs: Vec<usize> = (0..parents.desc.cols.len()).filter(|col| matches!(parents.desc.cols[*col], Mode::Num { .. })).collect();
        let step = |col: usize, up: &Option<(&[Val], &[Val])>| -> Option<f64> {
            let (now, was) = up.as_ref()?;
            Some(now.get(col)?.number()? - was.get(col)?.number()?)
        };
        let steps: Vec<Vec<f64>> = theirs.iter().map(|col| ups.iter().map(|up| step(*col, up).unwrap_or(f64::NAN)).collect()).collect();
        let named = |name: &str| parents.names.iter().position(|have| have == name).filter(|col| theirs.contains(col)).map(|col| col as u16);
        for &col in &nums {
            let Mode::Num { domain, .. } = desc.cols[col] else { continue };
            if time == Some(col) {
                continue;
            }
            let c = &values[col];
            let clip = usual(c);
            let mut short: Vec<(f64, Cand)> = Vec::new();
            for (other, step) in theirs.iter().zip(&steps) {
                let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
                for row in 0..rows {
                    let before = prev_row[row];
                    if before == u32::MAX {
                        continue;
                    }
                    let (x, y) = (step[row], c[row] - c[before as usize]);
                    if x.is_finite() && y.abs() <= clip {
                        sxy += x * y;
                        sxx += x * x;
                        syy += y * y;
                    }
                }
                let gain = (sxy / sxx) as f32;
                if sxy * sxy / (sxx * syy) > 0.2 && gain.is_finite() && gain != 0.0 {
                    short.push((sxy * sxy / (sxx * syy), Cand::Up(*other as u16, gain)));
                }
            }
            short.sort_by(|a, b| b.0.total_cmp(&a.0));
            let pays = |cand: &Cand| -> Option<f64> {
                let (own, with) = try_cross(col, domain, cand);
                (with < own * 0.97 - 32.0).then_some(with / own)
            };
            let up = short.iter().take(3).filter_map(|(_, cand)| Some((pays(cand)?, *cand))).min_by(|a, b| a.0.total_cmp(&b.0));
            let mut offers = vec![Cand::Twin];
            if let (Some("rotation_speed"), Some(speed), Some(gear)) = (name(col), named("engine_rpm"), named("gear")) {
                offers.push(Cand::Drive { speed, gear, pair: true });
                offers.push(Cand::Drive { speed, gear, pair: false });
            }
            let offers = offers.into_iter().filter_map(|cand| Some((pays(&cand)?, cand)));
            for (left, cand) in up.into_iter().chain(offers) {
                chosen[col].push((owns[col] * left, cand));
            }
        }
    }
    for (col, mut ranked) in chosen.into_iter().enumerate() {
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranked.truncate(MAX_CANDS);
        if let Mode::Num { cands, .. } = &mut desc.cols[col] {
            *cands = ranked.into_iter().map(|(_, cand)| cand).collect();
            if Some(col) == link_col {
                // Among rows with the same keys it goes up evenly, or stays as it was
                *cands = vec![Cand::Line, Cand::Last, Cand::Prev];
            }
        }
    }
    debug_assert!(desc.check());
    debug_assert!(desc.check_parent(parent.map(|(_, parents)| parents.desc)));
    (desc, pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::rc::{Decoder, Encoder};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn round_trip(table: &Table) -> usize {
        let desc = plan(table, None, None, None).0;
        let mut encoder = Encoder::new();
        desc.write(&mut encoder);
        let mut lits = Lits::default();
        let mut source = table.clone();
        code_rows(&mut encoder, &desc, &mut source, &mut lits, None, None).unwrap();
        assert_eq!(&source, table, "encoding changed the rows");
        let bytes = encoder.finish();

        let mut decoder = Decoder::new(&bytes);
        let read = ClassDesc::read(&mut decoder, table.ncols).unwrap();
        assert_eq!(read, desc);
        let mut back = Table::blank(table.kind, table.ncols, table.rows);
        lits.pos = 0;
        code_rows(&mut decoder, &read, &mut back, &mut lits, None, None).unwrap();
        assert!(decoder.sound());
        assert_eq!(back.rowids, table.rowids);
        assert_eq!(back.lefts, table.lefts);
        for row in 0..table.rows {
            for col in 0..table.ncols {
                let (a, b) = (table.row(row)[col], back.row(row)[col]);
                assert_eq!(a.kind, b.kind, "row {row} col {col}");
                if kind::is_bytes(a.kind) {
                    assert_eq!(table.arena[a.span()], back.arena[b.span()], "row {row} col {col}");
                } else {
                    assert_eq!(a.bits, b.bits, "row {row} col {col}");
                }
            }
        }
        bytes.len() + lits.buf.len()
    }

    /// Cars going round: an id, a car, a time, a position, a speed, a gear, and odd columns.
    fn telemetry(rng: &mut StdRng, rows: usize, grid: Option<u8>) -> Table {
        let mut table = Table::new(TABLE_LEAF, 12);
        // Each car somewhere else on the track, at its own speed
        let mut pos: [f64; 8] = std::array::from_fn(|car| car as f64 * 700.0);
        let mut speed: [f64; 8] = std::array::from_fn(|car| 30.0 + car as f64 * 4.0);
        for row in 0..rows {
            let car = row % 8;
            let t = (row / 8) as f64 * 0.05;
            speed[car] += rng.random_range(-0.4..0.4);
            pos[car] += speed[car] * 0.05;
            let q = |x: f64| match grid {
                Some(j) => (x * pow2(j as i32)).round() / pow2(j as i32),
                None => x,
            };
            let text = if rng.random_range(0..40) == 0 { format!("driver {}", rng.random_range(0..5)) } else { format!("driver {car}") };
            let at = table.arena.len();
            table.arena.extend_from_slice(text.as_bytes());
            table.rowids.push(1000 + row as i64);
            table.vals.extend_from_slice(&[
                Val::NULL,
                Val::int(1_796_991_900_347_958),
                Val::int(car as i64),
                Val::real(t),
                Val::real(q(pos[car])),
                Val::real(q(speed[car])),
                Val::int((speed[car] / 10.0) as i64),
                if rng.random_range(0..10) == 0 { Val::NULL } else { Val::real(q(speed[car] * 3.6)) },
                Val::bytes(kind::TEXT, at, text.len()),
                // Not how SQLite would store it: a whole number kept as a float
                Val { kind: kind::FLOAT, bits: 2.0f64.to_bits() },
                match rng.random_range(0..4) {
                    0 => Val::NULL,
                    1 => Val::int(rng.random_range(-70000..70000)),
                    2 => Val { kind: kind::FLOAT, bits: rng.random::<u64>() },
                    _ => Val { kind: kind::INT4, bits: 3 },
                },
                Val::real(if row % 3 == 0 { 0.0 } else { rng.random_range(-1.0..1.0f64) as f32 as f64 }),
            ]);
            table.rows += 1;
        }
        table
    }

    #[test]
    fn rows_come_back_as_they_were() {
        let mut rng = StdRng::seed_from_u64(11);
        for rows in [0usize, 1, 2, 9, 300, 3000] {
            for grid in [None, Some(7), Some(0)] {
                let table = telemetry(&mut rng, rows, grid);
                round_trip(&table);
            }
        }
    }

    #[test]
    fn the_car_is_found_as_the_key_and_rounded_numbers_are_small() {
        let mut rng = StdRng::seed_from_u64(12);
        let table = telemetry(&mut rng, 4000, Some(7));
        let desc = plan(&table, None, None, None).0;
        assert_eq!(desc.keys, vec![2]);
        assert!(matches!(desc.cols[4], Mode::Num { domain: Domain::Grid(7), nullable: false, .. }));
        assert!(matches!(desc.cols[7], Mode::Num { domain: Domain::Grid(7), nullable: true, .. }));
        assert_eq!(desc.cols[9], Mode::Const(Val { kind: kind::FLOAT, bits: 2.0f64.to_bits() }));
        assert_eq!(desc.cols[10], Mode::Generic);
        let exact = round_trip(&telemetry(&mut StdRng::seed_from_u64(12), 4000, None));
        let rounded = round_trip(&table);
        assert!(rounded * 2 < exact, "{rounded} against {exact}");
    }

    #[test]
    fn index_rows_and_odd_values_come_back() {
        let mut rng = StdRng::seed_from_u64(13);
        for page_kind in [crate::codec::page::INDEX_LEAF, INDEX_INTERIOR] {
            let mut table = Table::new(page_kind, 5);
            for row in 0..500 {
                if page_kind == INDEX_INTERIOR {
                    table.lefts.push(rng.random_range(2..100_000));
                }
                table.vals.extend_from_slice(&[
                    Val::int(row as i64 / 4 * 7),
                    Val::int(row as i64 % 4),
                    Val::real([f64::INFINITY, -1.0e300, 5.0e-324, 0.1, 1.0e17][rng.random_range(0..5)]),
                    Val::int([i64::MIN, i64::MAX, 0, -1, 1 << 50][rng.random_range(0..5)]),
                    Val::real(rng.random_range(-4.0..4.0f64)),
                ]);
                table.rows += 1;
            }
            round_trip(&table);
        }
    }

    /// Wheels of cars: each row names a row of the cars' table, and has the wheel, and two
    /// readings that drift for each wheel of each car on their own.
    fn wheels(rng: &mut StdRng, cars: usize, ticks: usize) -> (Table, HashMap<i64, Place>) {
        let mut table = Table::new(crate::codec::page::INDEX_LEAF, 4);
        let mut streams = HashMap::new();
        let mut level: Vec<f64> = (0..cars * 4).map(|_| rng.random_range(0.0..2000.0)).collect();
        let mut id = 5000i64;
        for _ in 0..ticks {
            for car in 0..cars {
                id += 1;
                streams.insert(id, Place { stream: car as u32, row: u32::MAX, before: u32::MAX });
                for wheel in 0..4 {
                    let at = &mut level[car * 4 + wheel];
                    *at += rng.random_range(-0.05..0.05);
                    let q = |x: f64| (x * 128.0).round() / 128.0;
                    table.vals.extend_from_slice(&[Val::int(id), Val::int(wheel as i64), Val::real(q(*at)), Val::real(q(*at * 0.5 + 3.0))]);
                    table.rows += 1;
                }
            }
        }
        (table, streams)
    }

    #[test]
    fn rows_go_by_the_streams_of_the_rows_they_belong_to() {
        let mut rng = StdRng::seed_from_u64(14);
        let (table, streams) = wheels(&mut rng, 12, 400);
        let empty_table = Table::default();
        let empty_desc = ClassDesc::default();
        let p_all = Parents { rows: &streams, table: &empty_table, desc: &empty_desc, names: &[] };
        let mut hint = Hint::new(vec!["car_row".into(), "wheel".into(), "height".into(), "load".into()]);
        hint.link = Some((0, (TABLE_LEAF, 9)));
        let code = |desc: &ClassDesc, parents: Option<Parents>| -> Vec<u8> {
            let mut encoder = Encoder::new();
            desc.write(&mut encoder);
            let (mut lits, mut source) = (Lits::default(), table.clone());
            code_rows(&mut encoder, desc, &mut source, &mut lits, None, parents).unwrap();
            assert_eq!(source, table, "encoding changed the rows");
            encoder.finish()
        };
        let alone = plan(&table, Some(&hint), None, None).0;
        assert_eq!(alone.link, None);
        let linked = plan(&table, Some(&hint), None, Some((3, p_all))).0;
        assert_eq!(linked.link, Some(Link { col: 0, parent: 3 }));
        assert_eq!(linked.keys, vec![1]);
        let (without, with) = (code(&alone, None), code(&linked, Some(p_all)));
        assert!(with.len() * 2 < without.len(), "{} against {}", with.len(), without.len());

        let mut decoder = Decoder::new(&with);
        let read = ClassDesc::read(&mut decoder, 4).unwrap();
        assert_eq!(read, linked);
        let mut back = Table::blank(table.kind, 4, table.rows);
        code_rows(&mut decoder, &read, &mut back, &mut Lits::default(), None, Some(p_all)).unwrap();
        assert!(decoder.sound());
        assert_eq!(back.vals, table.vals);
        // Without the table the rows belong to, they can't be read
        let mut decoder = Decoder::new(&with);
        let read = ClassDesc::read(&mut decoder, 4).unwrap();
        let mut back = Table::blank(table.kind, 4, table.rows);
        assert!(code_rows(&mut decoder, &read, &mut back, &mut Lits::default(), None, None).is_err());
        // Rows of a table that isn't in the chunk are in a stream of their own, and come back
        let few: HashMap<i64, Place> = streams.iter().filter(|(id, _)| *id % 3 != 0).map(|(id, car)| (*id, *car)).collect();
        let p_few = Parents { rows: &few, table: &empty_table, desc: &empty_desc, names: &[] };
        let partly = plan(&table, Some(&hint), None, Some((3, p_few))).0;
        let bytes = code(&partly, Some(p_few));
        let mut decoder = Decoder::new(&bytes);
        let read = ClassDesc::read(&mut decoder, 4).unwrap();
        let mut back = Table::blank(table.kind, 4, table.rows);
        code_rows(&mut decoder, &read, &mut back, &mut Lits::default(), None, Some(p_few)).unwrap();
        assert_eq!(back.vals, table.vals);
    }
}
