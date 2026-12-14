//! Storing some floating point columns to a fixed step instead of all 53 bits.
//!
//! Nothing here runs unless a [`Profile`] is asked for, and a profile only ever names columns
//! one by one, each with its step. A value in such a column is replaced by the nearest
//! multiple of `2^-bits`; applying a profile twice changes nothing more. Everything else in the
//! database stays as it is: other columns, integers, text, keys, times, rows and their order.
//!
//! A page's table is told by what kind of page it is and how many columns its rows have, so
//! [`Profile::build`] only takes a table on if no other table or index in the database could
//! have rows that look the same, and leaves out any column that an index or a constraint
//! depends on.

use std::collections::{HashMap, HashSet};

use crate::codec::page::{INDEX_LEAF, PageBuilder, TABLE_INTERIOR, TABLE_LEAF, Val, build_record, kind, parse, parse_record};
use crate::container::cache::Blocks;
use crate::schema::Schema;

/// Columns of one table that are stored to the same step, and why that step is enough.
pub struct Group {
    pub table: &'static str,
    pub what: &'static str,
    /// The step is `2^-bits` of `unit`: below zero for steps of more than one.
    pub bits: i8,
    pub unit: &'static str,
    pub why: &'static str,
    pub columns: &'static [&'static str],
}

/// The steps for bono's telemetry tables. Times, ids, counters, flags, text and every column
/// not listed here stay exact.
pub const BONO: &[Group] = &[
    Group {
        table: "telemetry",
        what: "position on track",
        bits: 7,
        unit: "m",
        why: "7.8 mm steps: a car moves 0.3 to 0.9 m between 100 Hz samples, and track maps and racing lines are read to centimetres at best",
        columns: &["position_x", "position_y", "position_z", "lap_distance"],
    },
    Group {
        table: "telemetry",
        what: "heading and course",
        bits: 13,
        unit: "rad",
        why: "0.007 degrees: 1.2 cm sideways over 100 m",
        columns: &["heading", "course"],
    },
    Group {
        table: "telemetry",
        what: "pitch and roll",
        bits: 14,
        unit: "rad",
        why: "0.0035 degrees: the whole range is +-0.1 rad, so 3000 steps across it",
        columns: &["pitch", "roll"],
    },
    Group {
        table: "telemetry",
        what: "speeds",
        bits: 7,
        unit: "m/s",
        why: "0.028 km/h, where displays and comparisons use 0.1 to 1 km/h",
        columns: &["speed", "velocity_longitudinal", "velocity_lateral", "velocity_vertical"],
    },
    Group {
        table: "telemetry",
        what: "accelerations",
        bits: 3,
        unit: "m/s^2",
        why: "0.0127 g, matching 0.01 g g-force traces; the value moves 0.4 m/s^2 between 100 Hz samples and 0.6-1.3 m/s^2 on opponents",
        columns: &["acceleration_longitudinal", "acceleration_lateral", "acceleration_vertical"],
    },
    Group {
        table: "telemetry",
        what: "rotation rates",
        bits: 9,
        unit: "rad/s",
        why: "0.11 degrees a second; opponents jump 0.02-0.03 rad/s (10-15 steps) between ticks",
        columns: &["pitch_rate", "yaw_rate", "roll_rate"],
    },
    Group {
        table: "telemetry",
        what: "rotation accelerations",
        bits: 2,
        unit: "rad/s^2",
        why: "0.25 rad/s^2 (14.3 degrees/s^2) on noisy angular acceleration that jumps 0.9-3.4 rad/s^2 between opponent ticks",
        columns: &["pitch_acceleration", "yaw_acceleration", "roll_acceleration"],
    },
    Group {
        table: "telemetry",
        what: "pedals",
        bits: 10,
        unit: "of full travel",
        why: "0.1 % of travel: pedal sensors resolve 10 to 12 bits",
        columns: &["throttle", "brake", "clutch", "throttle_filtered", "brake_filtered", "clutch_filtered"],
    },
    Group {
        table: "telemetry",
        what: "steering",
        bits: 11,
        unit: "rad",
        why: "0.028 degrees of wheel angle, 35x finer than a degree",
        columns: &["steering", "steering_filtered"],
    },
    Group {
        table: "telemetry",
        what: "torques",
        bits: 3,
        unit: "Nm",
        why: "0.125 Nm on values of tens to hundreds of Nm; the steering torque moves 3 Nm between one 100 Hz sample and the next",
        columns: &["steering_shaft_torque", "engine_torque", "electric_motor_torque"],
    },
    Group {
        table: "telemetry",
        what: "engine and motor speed",
        bits: 1,
        unit: "rpm",
        why: "0.5 rpm on thousands; the value moves 3.5 rpm between one 100 Hz sample and the next, seven steps",
        columns: &["engine_rpm", "clutch_rpm", "electric_motor_rpm"],
    },
    Group {
        table: "telemetry",
        what: "temperatures",
        bits: 5,
        unit: "K",
        why: "0.03 K, well under what a temperature sensor or the tyre model resolves",
        columns: &[
            "engine_water_temperature",
            "engine_oil_temperature",
            "electric_motor_temperature",
            "electric_motor_water_temperature",
        ],
    },
    Group {
        table: "telemetry",
        what: "boost pressure",
        bits: 0,
        unit: "Pa",
        why: "1 Pa on a hundred thousand",
        columns: &["turbo_boost_pressure"],
    },
    Group {
        table: "telemetry",
        what: "fuel and energy",
        bits: 10,
        unit: "l (or share)",
        why: "1 ml of fuel; a lap uses litres",
        columns: &["fuel", "virtual_energy", "battery_charge", "state_of_charge"],
    },
    Group {
        table: "telemetry",
        what: "regeneration power",
        bits: 0,
        unit: "W",
        why: "1 W on kilowatts",
        columns: &["regeneration_power"],
    },
    Group {
        table: "telemetry",
        what: "gaps and delta",
        bits: 12,
        unit: "s",
        why: "0.24 ms, four times finer than the millisecond timing is shown to",
        columns: &["delta_best", "gap_to_car_ahead", "gap_to_car_behind", "gap_to_place_ahead", "gap_to_place_behind"],
    },
    Group {
        table: "telemetry",
        what: "push-to-pass timers",
        bits: 10,
        unit: "s",
        why: "1 ms",
        columns: &["push_to_pass_active_time_left", "push_to_pass_cooldown_left"],
    },
    Group {
        table: "telemetry",
        what: "heights and spring travel",
        bits: 14,
        unit: "m",
        why: "0.06 mm, on ride heights of 10 to 70 mm",
        columns: &[
            "front_third_spring_deflection",
            "rear_third_spring_deflection",
            "front_wing_height",
            "front_ride_height",
            "rear_ride_height",
        ],
    },
    Group {
        table: "telemetry",
        what: "aerodynamic forces",
        bits: 1,
        unit: "N",
        why: "0.5 N on thousands",
        columns: &["drag", "total_downforce", "front_downforce", "rear_downforce"],
    },
    Group {
        table: "telemetry_wheel",
        what: "suspension and tyre travel",
        bits: 12,
        unit: "m",
        why: "0.24 mm, matching damper sensor resolution on travel of tens of mm",
        columns: &["suspension_deflection", "ride_height", "wheel_vertical_position"],
    },
    Group {
        table: "telemetry_wheel",
        what: "tyre deflection",
        bits: 11,
        unit: "m",
        why: "0.49 mm on 20 to 30 mm; the value moves ~1 mm between 100 Hz samples",
        columns: &["tire_vertical_deflection"],
    },
    Group {
        table: "telemetry_wheel",
        what: "camber and toe",
        bits: 14,
        unit: "rad",
        why: "0.0035 degrees, where alignment is set to 0.05 degrees",
        columns: &["camber", "toe"],
    },
    Group {
        table: "telemetry_wheel",
        what: "forces",
        bits: -2,
        unit: "N",
        why: "4 N on 3 to 15 kN of tyre force (still twice as fine as tire_load)",
        columns: &["lateral_force", "longitudinal_force"],
    },
    Group {
        table: "telemetry_wheel",
        what: "loads",
        bits: -3,
        unit: "N",
        why: "8 N on 3 to 9 kN; the suspension force moves 300 N between one 100 Hz sample and the next, and one step of tyre deflection is worth 30 N",
        columns: &["suspension_force", "tire_load"],
    },
    Group {
        table: "telemetry_wheel",
        what: "temperatures",
        bits: 3,
        unit: "K",
        why: "0.125 K, 8x finer than 1 C displays and well under sensor noise",
        columns: &[
            "brake_temperature",
            "brake_optimal_temperature",
            "tire_surface_temperature_left",
            "tire_surface_temperature_center",
            "tire_surface_temperature_right",
            "tire_inner_temperature_left",
            "tire_inner_temperature_center",
            "tire_inner_temperature_right",
            "tire_carcass_temperature",
            "tire_optimal_temperature",
        ],
    },
    Group {
        table: "telemetry_wheel",
        what: "brake pressure and sliding",
        bits: 10,
        unit: "of full",
        why: "0.1 % of full scale, matching pedals",
        columns: &["brake_pressure", "sliding_fraction"],
    },
    Group {
        table: "telemetry_wheel",
        what: "wheel speed",
        bits: 4,
        unit: "rad/s",
        why: "0.60 rpm of the wheel on 100 to 200 rad/s (matching engine_rpm's 0.5 rpm)",
        columns: &["rotation_speed"],
    },
    Group {
        table: "telemetry_wheel",
        what: "contact patch speeds",
        bits: 7,
        unit: "m/s",
        why: "0.028 km/h, as for the car's own speeds",
        columns: &[
            "lateral_patch_velocity",
            "longitudinal_patch_velocity",
            "lateral_ground_velocity",
            "longitudinal_ground_velocity",
        ],
    },
    Group {
        table: "telemetry_wheel",
        what: "tyre pressure",
        bits: 6,
        unit: "kPa",
        why: "16 Pa (0.002 psi), where pressures are set and read to 0.1 psi",
        columns: &["tire_pressure", "tire_cold_pressure"],
    },
    Group {
        table: "telemetry_wheel",
        what: "tyre wear",
        bits: 16,
        unit: "of the tyre",
        why: "0.0015 % of the tyre; a lap wears around 0.1 %",
        columns: &["tire_wear"],
    },
];

/// Which columns to store to which step: table, column, bits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spec {
    pub columns: Vec<(String, String, i8)>,
    /// Extra bit shift applied only to opponent rows (`is_player == 0`) and child rows linked to
    /// them (negative = coarser than player rows). Zero keeps player and opponent steps the same.
    pub opponent_shift: i8,
}

impl Spec {
    /// The steps for bono's tables, each `shift` bits finer (or coarser, below zero) than
    /// [`BONO`] says.
    pub fn bono(shift: i8) -> Spec {
        Self::bono_split(shift, 0)
    }

    /// The steps for bono's tables, with `shift` for player rows and `shift + opponent_shift`
    /// for opponent rows (`is_player == 0`) and their linked wheel rows.
    pub fn bono_split(shift: i8, opponent_shift: i8) -> Spec {
        let mut spec = Spec { columns: Vec::new(), opponent_shift };
        for group in BONO {
            let bits = (group.bits as i16 + shift as i16).clamp(-20, 40) as i8;
            for column in group.columns {
                spec.columns.push((group.table.to_string(), column.to_string(), bits));
            }
        }
        spec
    }
}

#[derive(Clone, Debug)]
struct ClassSteps {
    steps: Vec<Option<i8>>,
    opp_steps: Option<Vec<Option<i8>>>,
    /// Index of the `is_player` column in this table, if any.
    player_flag: Option<usize>,
    /// Index of the foreign-key column pointing to a parent table's rowid, if any.
    parent_id: Option<usize>,
}

/// A [`Spec`] made ready for one database: which pages it applies to, and what was left out.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    /// By page family ([`TABLE_LEAF`], or [`INDEX_LEAF`] for index pages of both kinds) and
    /// columns in a row: the bits for each column, where it has any.
    classes: HashMap<(u8, usize), ClassSteps>,
    /// Whether the interior pages of tables are packed as well. They hold row ids and page
    /// numbers, so nothing in them changes but where their cells lie.
    tidy: bool,
    /// Extra shift applied to opponent rows (`is_player == 0`).
    pub opponent_shift: i8,
    /// What is stored to a step: table, column, bits.
    pub applied: Vec<(String, String, i8)>,
    /// What was asked for and isn't done, with the reason.
    pub skipped: Vec<String>,
}

/// Buffers [`Profile::apply`] reuses from page to page.
#[derive(Default)]
pub struct Work {
    vals: Vec<Val>,
    arena: Vec<u8>,
    record: Vec<u8>,
    page: Vec<u8>,
}

/// The nearest multiple of `2^-bits`.
pub fn quantize(value: f64, bits: i8) -> f64 {
    let scale = f64::from_bits(((1023 + bits as i64) as u64) << 52);
    let scaled = value * scale;
    // Past here every float is a multiple already (and so are infinities and NaN left alone)
    if !(scaled.abs() < 4_503_599_627_370_496.0) {
        return value;
    }
    scaled.round() / scale
}

impl Profile {
    /// Works out where `spec` can be applied in a database with this schema. `header` is the
    /// first 100 bytes of the database file and `pages` how many pages it has.
    pub fn build(schema: &Schema, spec: &Spec, header: &[u8], pages: u64) -> Profile {
        let mut profile = Profile::default();
        let whole = |reason: &str| Profile { skipped: vec![format!("nothing is stored to a step: {reason}")], ..Profile::default() };
        if header.len() < 100 || &header[..16] != b"SQLite format 3\0" {
            return whole("the file doesn't start as a database does");
        }
        if header[20] != 0 {
            return whole("pages have reserved bytes at their end");
        }
        if header[52..56] != [0; 4] {
            return whole("the database is auto-vacuumed, so it has pages that aren't b-tree pages or overflow");
        }
        if pages >= 1 << 25 {
            return whole("the database has too many pages for overflow pages to be told from rows by their first byte");
        }
        if header[40..44] != schema.cookie.to_be_bytes() {
            return whole("the schema in the file isn't the one that was read");
        }
        profile.tidy = true;
        profile.opponent_shift = spec.opponent_shift;

        // Track tables that have an `is_player` flag so linked child tables can inherit it
        let mut flagged_parents: HashMap<String, String> = HashMap::new();
        let mut tables: Vec<&str> = Vec::new();
        for (table, _, _) in &spec.columns {
            if !tables.contains(&table.as_str()) {
                tables.push(table);
            }
        }
        let mut built: Vec<(&str, (u8, usize), ClassSteps)> = Vec::new();
        for name in tables {
            let skip = |reason: String| format!("{name} is left exact: {reason}");
            let Some(table) = schema.tables.iter().find(|table| table.name == *name) else { continue };
            let Some(cols) = table.stored() else {
                profile.skipped.push(skip("its rows aren't stored in the order its columns are declared".into()));
                continue;
            };
            if table.strict {
                profile.skipped.push(skip("it is a STRICT table".into()));
                continue;
            }
            if table.sql.to_ascii_lowercase().contains("check") {
                profile.skipped.push(skip("it may have CHECK constraints".into()));
                continue;
            }
            if let Some(index) = table.indexes.iter().find(|index| index.opaque) {
                profile.skipped.push(skip(format!("index {} is partial or over expressions", index.name)));
                continue;
            }
            // No other b-tree of the same family may have rows this wide
            let width = cols.len();
            let clash = schema.tables.iter().find_map(|other| {
                let same_table = other.name == table.name;
                if !table.without_rowid {
                    return (!same_table && !other.without_rowid && other.cols.len() >= width).then(|| other.name.clone());
                }
                if !same_table && other.without_rowid && other.cols.len() >= width {
                    return Some(other.name.clone());
                }
                other.indexes.iter().find(|index| !(same_table && index.is_table) && index.width >= width).map(|index| index.name.clone())
            });
            if let Some(clash) = clash {
                profile.skipped.push(skip(format!("{clash} could have rows of as many columns, so pages can't be told apart")));
                continue;
            }
            let mut steps = vec![None; width];
            for (_, column, bits) in spec.columns.iter().filter(|(t, _, _)| t == name) {
                let skip = |reason: &str| format!("{name}.{column} is left exact: {reason}");
                let Some(at) = cols.iter().position(|col| col.name == *column) else { continue };
                if cols[at].decl != "REAL" {
                    profile.skipped.push(skip("it isn't declared REAL"));
                } else if cols[at].pk != 0 || table.indexes.iter().any(|index| !index.is_table && index.cols.contains(column)) {
                    profile.skipped.push(skip("it is in a key or an index"));
                } else if table.foreign.contains(column) {
                    profile.skipped.push(skip("it refers to another table"));
                } else if *bits > 40 {
                    profile.skipped.push(skip("the step asked for is finer than is supported"));
                } else {
                    steps[at] = Some(*bits);
                    profile.applied.push((name.to_string(), column.clone(), *bits));
                }
            }
            if steps.iter().any(Option::is_some) {
                let player_flag = if spec.opponent_shift != 0 {
                    cols.iter().position(|col| col.name == "is_player" && col.decl == "INTEGER")
                } else {
                    None
                };
                if player_flag.is_some() && !table.without_rowid {
                    let mut pks = cols.iter().filter(|col| col.pk > 0);
                    if let (Some(id), None) = (pks.next(), pks.next()) {
                        if id.decl == "INTEGER" {
                            flagged_parents.insert(table.name.to_ascii_lowercase(), id.name.clone());
                        }
                    }
                }
                let opp_steps = if player_flag.is_some() {
                    Some(steps.iter().map(|b| b.map(|b| (b as i16 + spec.opponent_shift as i16).clamp(-20, 40) as i8)).collect())
                } else {
                    None
                };
                built.push((
                    name,
                    (if table.without_rowid { INDEX_LEAF } else { TABLE_LEAF }, width),
                    ClassSteps { steps, opp_steps, player_flag, parent_id: None },
                ));
            }
        }
        // Attach child tables (e.g. `telemetry_wheel`) that link by FK to a flagged parent table
        for (name, key, mut cs) in built {
            if spec.opponent_shift != 0 && cs.player_flag.is_none() {
                if let Some(table) = schema.tables.iter().find(|t| t.name == name) {
                    if let Some(cols) = table.stored() {
                        let fk = table.refs.iter().find_map(|(from, to_table, to)| {
                            let pk_name = flagged_parents.get(&to_table.to_ascii_lowercase())?;
                            if to.as_ref().is_some_and(|to| !to.eq_ignore_ascii_case(pk_name)) {
                                return None;
                            }
                            cols.iter().position(|col| col.name.eq_ignore_ascii_case(from))
                        });
                        if let Some(fk) = fk {
                            cs.parent_id = Some(fk);
                            cs.opp_steps = Some(
                                cs.steps
                                    .iter()
                                    .map(|b| b.map(|b| (b as i16 + spec.opponent_shift as i16).clamp(-20, 40) as i8))
                                    .collect(),
                            );
                        }
                    }
                }
            }
            profile.classes.insert(key, cs);
        }
        profile
    }

    /// True if [`Profile::apply`] leaves every page as it is.
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty() && !self.tidy
    }

    fn has_parent_split(&self) -> bool {
        self.classes.values().any(|cs| cs.parent_id.is_some())
    }

    /// Applies the profile across all blocks of a chunk, propagating `is_player == 0` rowids
    /// from parent tables to linked child tables within the chunk. Returns the number of pages
    /// modified.
    pub fn apply_chunk(&self, blocks: &mut Blocks) -> u64 {
        let mut work = Work::default();
        let cb = blocks.chunk_blocks();
        let bs = blocks.block_size();
        let mut opponents = HashSet::new();
        if self.has_parent_split() {
            for index in 0..cb {
                let Some(block) = blocks.get(index) else { continue };
                self.collect_opponents(block, &mut work, &mut opponents);
            }
        }
        let mut stepped = 0u64;
        let mut page = vec![0u8; bs];
        for index in 0..cb {
            let Some(block) = blocks.get(index) else { continue };
            page.copy_from_slice(block);
            if self.apply_with(&mut page, &mut work, Some(&opponents)) {
                blocks.set(index, &page);
                stepped += 1;
            }
        }
        stepped
    }

    fn collect_opponents(&self, page: &[u8], work: &mut Work, opponents: &mut HashSet<i64>) {
        let Some(parsed) = parse(page) else { return };
        if parsed.kind != TABLE_LEAF || parsed.cells.is_empty() {
            return;
        }
        work.vals.clear();
        work.arena.clear();
        let mut ncols = 0;
        for (i, cell) in parsed.cells.iter().enumerate() {
            let Some(count) = parse_record(&page[cell.payload.clone()], &mut work.vals, &mut work.arena) else { return };
            if count == 0 || (i > 0 && count != ncols) {
                return;
            }
            ncols = count;
        }
        let Some(cs) = self.classes.get(&(TABLE_LEAF, ncols)) else { return };
        let Some(flag_col) = cs.player_flag else { return };
        for (cell, row) in parsed.cells.iter().zip(work.vals.chunks(ncols)) {
            if is_zero_int(&row[flag_col]) {
                opponents.insert(cell.rowid);
            }
        }
    }

    /// Rewrites a page if it holds rows of a table the profile covers: values moved to their
    /// steps and the rows packed against the page's end. Returns whether the page changed.
    pub fn apply(&self, page: &mut [u8], work: &mut Work) -> bool {
        self.apply_with(page, work, None)
    }

    fn apply_with(&self, page: &mut [u8], work: &mut Work, opponents: Option<&HashSet<i64>>) -> bool {
        let Some(parsed) = parse(page) else { return false };
        if parsed.cells.is_empty() {
            return false;
        }
        if parsed.kind == TABLE_INTERIOR {
            // Row ids and page numbers only: nothing to step, but packed they code far smaller
            if !self.tidy || parsed.packed {
                return false;
            }
            let mut builder = PageBuilder::new(TABLE_INTERIOR, page.len(), parsed.right_child);
            for cell in &parsed.cells {
                if !builder.add(cell.left_child, cell.rowid, &[]) {
                    return false;
                }
            }
            work.page.resize(page.len(), 0);
            builder.finish(&mut work.page);
            page.copy_from_slice(&work.page);
            return true;
        }
        work.vals.clear();
        work.arena.clear();
        let mut ncols = 0;
        for (i, cell) in parsed.cells.iter().enumerate() {
            let Some(count) = parse_record(&page[cell.payload.clone()], &mut work.vals, &mut work.arena) else { return false };
            if count == 0 || (i > 0 && count != ncols) {
                return false;
            }
            ncols = count;
        }
        let family = if parsed.kind == TABLE_LEAF { TABLE_LEAF } else { INDEX_LEAF };
        let Some(cs) = self.classes.get(&(family, ncols)) else { return false };
        let mut changed = !parsed.packed;
        for row in work.vals.chunks_mut(ncols) {
            let is_opp = match (cs.player_flag, cs.parent_id, opponents) {
                (Some(flag_col), _, _) => is_zero_int(&row[flag_col]),
                (None, Some(fk_col), Some(opps)) => kind::is_int(row[fk_col].kind) && opps.contains(&(row[fk_col].bits as i64)),
                _ => false,
            };
            let steps = if is_opp { cs.opp_steps.as_deref().unwrap_or(&cs.steps) } else { &cs.steps };
            for (val, bits) in row.iter_mut().zip(steps) {
                let Some(bits) = bits else { continue };
                if val.kind != kind::FLOAT {
                    continue;
                }
                let stepped = Val::real(quantize(f64::from_bits(val.bits), *bits));
                changed |= stepped != *val;
                *val = stepped;
            }
        }
        if !changed {
            return false;
        }
        let mut builder = PageBuilder::new(parsed.kind, page.len(), parsed.right_child);
        for (cell, vals) in parsed.cells.iter().zip(work.vals.chunks(ncols)) {
            work.record.clear();
            build_record(vals, &work.arena, &mut work.record);
            if !builder.add(cell.left_child, cell.rowid, &work.record) {
                // Rows only ever get shorter, so this isn't reached; if it were, the page stays
                return false;
            }
        }
        work.page.resize(page.len(), 0);
        builder.finish(&mut work.page);
        page.copy_from_slice(&work.page);
        true
    }
}

fn is_zero_int(val: &Val) -> bool {
    val.kind == kind::ZERO || (kind::is_int(val.kind) && val.bits == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::page::INDEX_INTERIOR;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn profile(family: u8, steps: Vec<Option<i8>>) -> Profile {
        let mut profile = Profile::default();
        profile.classes.insert(
            (family, steps.len()),
            ClassSteps { steps, opp_steps: None, player_flag: None, parent_id: None },
        );
        profile
    }

    #[test]
    fn values_go_to_the_nearest_step_and_stay_there() {
        let mut rng = StdRng::seed_from_u64(31);
        for _ in 0..100_000 {
            let bits = rng.random_range(-12..=40i8);
            let value = match rng.random_range(0..4) {
                0 => rng.random_range(-1.0e6..1.0e6),
                1 => rng.random_range(-1.0..1.0f64) * 1.0e-9,
                2 => f64::from_bits(rng.random()),
                _ => (rng.random_range(-100_000..100_000) as f64 + 0.5) / 64.0,
            };
            let stepped = quantize(value, bits);
            if !value.is_finite() {
                assert_eq!(stepped.to_bits(), value.to_bits());
                continue;
            }
            let step = f64::from_bits(((1023 - bits as i64) as u64) << 52);
            assert!((stepped - value).abs() <= step / 2.0, "{value} to {stepped} at {bits}");
            assert_eq!(quantize(stepped, bits).to_bits(), stepped.to_bits(), "{value} at {bits}");
            assert!(stepped == 0.0 || stepped.is_sign_negative() == value.is_sign_negative());
        }
        assert_eq!(quantize(0.3, 2), 0.25);
        assert_eq!(quantize(-0.3, 2), -0.25);
        assert_eq!(quantize(4711.0, -3), 4712.0);
        assert_eq!(quantize(-3.9, -3), -0.0);
        assert_eq!(quantize(1.0e300, 7), 1.0e300);
        assert_eq!(quantize(f64::INFINITY, 7), f64::INFINITY);
    }

    #[test]
    fn only_the_named_columns_of_the_right_pages_change() {
        let mut rng = StdRng::seed_from_u64(32);
        for page_kind in [TABLE_LEAF, INDEX_LEAF, INDEX_INTERIOR] {
            let family = if page_kind == TABLE_LEAF { TABLE_LEAF } else { INDEX_LEAF };
            let rows: Vec<Vec<Val>> = (0..9)
                .map(|i| {
                    vec![
                        Val::int(i),
                        Val::real(rng.random_range(-50.0..50.0)),
                        Val::real(rng.random_range(-50.0..50.0)),
                        Val::bytes(kind::TEXT, 0, 3),
                        if i % 3 == 0 { Val::NULL } else { Val::real(0.999_999) },
                    ]
                })
                .collect();
            let mut builder = PageBuilder::new(page_kind, 1024, 5);
            let mut record = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                record.clear();
                build_record(row, b"abc", &mut record);
                assert!(builder.add(100 + i as u32, 7 + i as i64, &record));
            }
            let mut page = vec![0u8; 1024];
            builder.finish(&mut page);
            let original = page.clone();
            let mut work = Work::default();

            // A page of another table, by its column count or its family, isn't touched
            assert!(!profile(family, vec![Some(3); 4]).apply(&mut page, &mut work));
            assert!(!profile(family ^ 0x07, vec![Some(3); 5]).apply(&mut page, &mut work));
            assert_eq!(page, original);

            let profile = profile(family, vec![None, Some(4), None, None, Some(8)]);
            assert!(profile.apply(&mut page, &mut work));
            let parsed = parse(&page).unwrap();
            assert!(parsed.packed);
            assert_eq!(parsed.right_child, if page_kind == INDEX_INTERIOR { 5 } else { 0 });
            for (i, cell) in parsed.cells.iter().enumerate() {
                let (mut vals, mut arena) = (Vec::new(), Vec::new());
                assert_eq!(parse_record(&page[cell.payload.clone()], &mut vals, &mut arena), Some(5));
                assert_eq!(vals[0], rows[i][0]);
                assert_eq!(vals[2], rows[i][2]);
                assert_eq!(&arena[vals[3].span()], b"abc");
                let was = rows[i][1].number().unwrap();
                let now = vals[1].number().unwrap();
                assert!((was - now).abs() <= 1.0 / 32.0 && now * 16.0 == (now * 16.0).round());
                // 0.999999 becomes the integer one, which SQLite stores without any bytes
                assert_eq!(vals[4], if i % 3 == 0 { Val::NULL } else { Val { kind: kind::ONE, bits: 1 } });
                if page_kind == TABLE_LEAF {
                    assert_eq!(cell.rowid, 7 + i as i64);
                }
                if page_kind == INDEX_INTERIOR {
                    assert_eq!(cell.left_child, 100 + i as u32);
                }
            }
            // Doing it again changes nothing
            let once = page.clone();
            assert!(!profile.apply(&mut page, &mut work));
            assert_eq!(page, once);
        }
    }

    #[test]
    fn a_page_with_its_rows_out_of_place_is_packed() {
        let mut builder = PageBuilder::new(TABLE_LEAF, 512, 0);
        let mut record = Vec::new();
        for i in 0..3 {
            record.clear();
            build_record(&[Val::int(i), Val::real(0.5)], &[], &mut record);
            assert!(builder.add(0, i, &record));
        }
        let mut page = vec![0u8; 512];
        builder.finish(&mut page);
        // Bytes SQLite left behind in the unused middle
        page[200] = 9;
        let profile = profile(TABLE_LEAF, vec![None, Some(3)]);
        assert!(profile.apply(&mut page, &mut Work::default()));
        assert_eq!(page[200], 0);
        assert!(parse(&page).unwrap().packed);
    }

    #[test]
    fn opponent_shift_coarsens_opponents_and_linked_children_only() {
        let mut prof = Profile { tidy: true, opponent_shift: -2, ..Profile::default() };
        prof.classes.insert(
            (TABLE_LEAF, 3),
            ClassSteps {
                steps: vec![None, None, Some(4)],
                opp_steps: Some(vec![None, None, Some(2)]),
                player_flag: Some(1),
                parent_id: None,
            },
        );
        prof.classes.insert(
            (INDEX_LEAF, 2),
            ClassSteps {
                steps: vec![None, Some(4)],
                opp_steps: Some(vec![None, Some(2)]),
                player_flag: None,
                parent_id: Some(0),
            },
        );

        let val = 1.1875f64; // exact at bits=4 (19/16), rounds to 1.25 at bits=2 (5/4)
        let mut t_page = vec![0u8; 512];
        let mut tb = PageBuilder::new(TABLE_LEAF, 512, 0);
        let mut rec = Vec::new();
        // rowid 10 = player (is_player=1), rowid 11 = opponent (is_player=0)
        for (rowid, is_player) in [(10i64, 1i64), (11i64, 0i64)] {
            rec.clear();
            build_record(&[Val::NULL, Val::int(is_player), Val::real(val)], &[], &mut rec);
            assert!(tb.add(0, rowid, &rec));
        }
        tb.finish(&mut t_page);

        let mut w_page = vec![0u8; 512];
        let mut wb = PageBuilder::new(INDEX_LEAF, 512, 0);
        for parent_id in [10i64, 11i64, 99i64] {
            rec.clear();
            build_record(&[Val::int(parent_id), Val::real(val)], &[], &mut rec);
            assert!(wb.add(0, 0, &rec));
        }
        wb.finish(&mut w_page);

        let mut blocks = Blocks::new(4, 512);
        blocks.set(0, &t_page);
        blocks.set(1, &w_page);
        assert_eq!(prof.apply_chunk(&mut blocks), 2);
        // Idempotent: second pass changes nothing
        assert_eq!(prof.apply_chunk(&mut blocks), 0);

        // Verify telemetry rows: player kept 1.1875, opponent moved to 1.25
        let tp = parse(blocks.get(0).unwrap()).unwrap();
        let (mut vals, mut arena) = (Vec::new(), Vec::new());
        for (cell, expected) in tp.cells.iter().zip([1.1875, 1.25]) {
            vals.clear();
            parse_record(&blocks.get(0).unwrap()[cell.payload.clone()], &mut vals, &mut arena).unwrap();
            assert_eq!(vals[2].number(), Some(expected));
        }
        // Verify wheel rows: parent 10 (player) -> 1.1875, parent 11 (opponent) -> 1.25, parent 99 (unknown boundary) -> 1.1875
        let wp = parse(blocks.get(1).unwrap()).unwrap();
        for (cell, expected) in wp.cells.iter().zip([1.1875, 1.25, 1.1875]) {
            vals.clear();
            parse_record(&blocks.get(1).unwrap()[cell.payload.clone()], &mut vals, &mut arena).unwrap();
            assert_eq!(vals[1].number(), Some(expected));
        }
    }
}
