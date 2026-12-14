# bono-vfs

A SQLite VFS, `bvfs`, that keeps a bono telemetry database compressed on disk. SQLite reads and
writes it like any other database file; what lands on disk is a container that is written
quickly while a session is recorded and re-encoded in the background by a codec that knows
what SQLite pages and telemetry rows look like.

The size target is 1 GiB per 24 hours of session time (12,428 bytes per recorded second).

## Results

Full-session container measurement (`bvfs import` → `bvfs optimize --profile bono --opp-shift -2` → `bvfs stat` → `bvfs verify --integrity --values`, 8 MiB chunks):

| Session | Plain SQLite | On disk (`bvfs`) | Ratio | Optimize time | Rate on disk | Verified |
|---|---|---|---|---|---|---|
| LMU `v2-9` (full, 2,807 s) | 1,046.7 MiB | 23.12 MiB | 45.27× | 7.3 s | **0.695 GiB / 24 h** (8.44 KiB/s) | `integrity_check: ok`; 3.43M rows / 236.9M values |

Standalone codec benchmarks (`bvfs codec`, 8 MiB chunks, byte-exact round-trip decode verified; GiB / 24 h projected from each window's compression ratio and raw capture rate):

| Workload | Input | `--opp-shift 0` | `--opp-shift -2` | `--opp-shift -3` | Decode / thread |
|---|---|---|---|---|---|
| LMU `stops02` (24-car LMP2, 256 MiB window) | 256.0 MiB | 5.05 MiB (50.7×, ~1.01 GiB/24 h) | 3.75 MiB (68.3×, ~0.75 GiB/24 h) | 3.20 MiB (80.1×, ~0.64 GiB/24 h) | 49–50 MiB/s |
| LMU `v2-9` (256 MiB window) | 256.0 MiB | 6.47 MiB (39.6×, ~0.80 GiB/24 h) | 5.27 MiB (48.6×, ~0.65 GiB/24 h) | 4.78 MiB (53.6×, ~0.59 GiB/24 h) | 40–41 MiB/s |
| LMU `v2-4` (mid-race, 256 MiB window) | 256.0 MiB | 8.08 MiB (31.7×, ~1.62 GiB/24 h) | 5.98 MiB (42.8×, ~1.20 GiB/24 h) | 5.10 MiB (50.2×, ~1.02 GiB/24 h) | 41–44 MiB/s |
| LMU `v2-5` (Hypercar, 256 MiB window) | 256.0 MiB | 9.71 MiB (26.4×, ~1.42 GiB/24 h) | 7.85 MiB (32.6×, ~1.15 GiB/24 h) | 7.04 MiB (36.4×, ~1.03 GiB/24 h) | 41–45 MiB/s |
| iRacing live (single car, full session) | 117.6 MiB | 2.11 MiB (55.7×, ~0.097 GiB/24 h) | 2.11 MiB (55.7×, ~0.097 GiB/24 h) | 2.11 MiB (55.7×, ~0.097 GiB/24 h) | 55–58 MiB/s |
| LMU `stops02` exact lossless (128 MiB window) | 128.0 MiB | 31.75 MiB (4.03×) | — | — | 75–79 MiB/s |

Paced live recording benchmark (`bvfs bench` on `stops02`, 2,500 commits of 60 `telemetry` rows and 240 `telemetry_wheel` rows each = 750,000 rows / 169.0 MiB DB, WAL, `synchronous=NORMAL`, 4× recording speed):

| Mode | Wall time | Write rate | On disk at writer stop | After closing pass |
|---|---|---|---|---|
| Plain SQLite | 51.34 s | 14,607 rows/s (3.3 MiB/s) | 169.0 MiB | 169.0 MiB |
| `bvfs` + background optimizer (`--profile bono --opp-shift -2`, 24 MiB live compaction threshold) | 51.68 s | 14,511 rows/s (3.3 MiB/s) | 35.1 MiB (40.6 MiB at last row; 22 chunks coded beside writer) | 2.88 MiB in 0.9 s (58.63×) |

## How it is put together

| Part | File | What it does |
|---|---|---|
| VFS shim | `src/vfs.rs` | Registers `bvfs` on top of SQLite's default VFS. A main database file becomes a container; rollback journals, the WAL, shared memory and temporary files are the default VFS's, untouched. SQLite's own locking is used as it is, on the container file. |
| Container | `src/container/` | One file, log-structured. Page writes are appended to a log (zstd level 1) and return at once; full chunks of 8 MiB are sealed with zstd level 3. A sync is a two-phase barrier (data, then one of two superblocks). Readers take no lock and read into `MaybeUninit<u8>` buffers. Space freed by re-encoding is reused only after the sync that made it unreachable. |
| Page codec | `src/codec/` | Re-encodes a chunk as rows: pages are parsed, rows are grouped by table, split into streams (one per car, and per wheel of a car via FK linking), each column is predicted from the stream's past (including decimal tick grids, period-2 cadence, twin wheels, parent-row and drivetrain links) and from other columns, and the distance to the prediction goes through an adaptive binary range coder. Decoding gives the pages back byte for byte. |
| Optimizer | `src/optimize.rs` | Runs the page codec over a container, on a closed file or beside a recorder that is still writing (with throttled live compaction when dead space exceeds both 24 MiB and live data). Every chunk is decoded again and compared before it replaces what was there. |
| Precision | `src/precision.rs` | Optional. The `bono` profile lists float columns and the fixed step each is stored to, with an optional extra shift for opponent rows (`is_player == 0` and their FK-linked `telemetry_wheel` rows) that leaves player rows at full profile precision. Nothing else in the database changes. |

## Using it

```rust
use std::time::Duration;
use bono_vfs::optimize::{optimize, Background, Settings};
use bono_vfs::precision::Spec;
use rusqlite::{Connection, OpenFlags};

bono_vfs::register(false)?;                       // once, before opening
let path = "session.db";
let db = Connection::open_with_flags_and_vfs(
    path,
    OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    bono_vfs::VFS_NAME,                           // "bvfs"
)?;
db.pragma_update(None, "journal_mode", "WAL")?;

// While recording: re-encode finished chunks every 30 s on two threads.
// Spec::bono_split(0, -2) keeps player rows at default steps and coarsens opponent rows by 4x.
let spec = Some(Spec::bono_split(0, -2));         // None keeps every byte
let background = Background::start(path, Settings::recording(spec.clone()), Duration::from_secs(30));
// ... record ...
drop(background);
drop(db);

// Once the session is over: encode what is left and give free space back.
let outcome = optimize(path, &Settings::finished(spec))?;
println!("{} -> {} bytes", outcome.before, outcome.after);
```

A container is an ordinary database to every SQLite connection that opens it with the VFS
`bvfs` (`register(true)` makes it the default VFS of the process). A file that is already a
plain SQLite database is opened as it is.

| URI parameter | Meaning |
|---|---|
| `bvfs=off` | Create or keep this database as a plain SQLite file. |
| `bvfs_chunk_kib=N` | Chunk size of a container this open creates, 64 to 16384; default 8192. |

| Pragma | Meaning |
|---|---|
| `PRAGMA bvfs_stats` | Sizes, chunk counts by codec, free bytes, log segments. |
| `PRAGMA bvfs_seal` | Move everything from the log into chunks. |
| `PRAGMA bvfs_compact` | Seal, then give free space back to the file system. |

## Command line

```
bvfs import <plain.db> <container> [--chunk-mib N]     copy a plain SQLite file into a new container
bvfs optimize <container> [--profile bono [--shift N] [--opp-shift N]] [--redo] [--threads N]
bvfs stat <container>                                  sizes, codecs, GiB per 24 hours
bvfs verify <container> <plain.db> [--profile bono [--shift N] [--opp-shift N]] [--integrity] [--values]
bvfs export <container> <plain.db>                     back to a plain SQLite file
bvfs bench <plain.db> --dir <dir> [--rows N] [--speed X] [--optimize [--profile bono [--opp-shift N]]]
bvfs steps [--shift N]                                 the precision table below
bvfs codec <plain.db> [--chunk-mib N] [--skip-mib N] [--mib N] [--columns] [--profile bono [--opp-shift N]]
```

`verify` without a profile compares every page with the original file. With a profile it
compares every value of every table: a value may differ only if it is a float in a column the
profile lists, and then it has to be exactly the nearest multiple of that column's step (or the
opponent step for `is_player == 0` rows and their FK-linked children when `--opp-shift` is used).

## Precision

Without a profile nothing changes: the database that comes back is the one that went in,
byte for byte.

With `--profile bono` (`Spec::bono(0)`) the float columns below are stored to the nearest
multiple of a fixed step. Session time, ids, counters, flags, text, anything that is part of
an index, a key or a foreign key, and every column not listed stay exact. No row and no
column is dropped. Storing a value twice gives the same value, so optimizing again changes
nothing further.

| table | columns | step | why |
|---|---|---|---|
| `telemetry` | `position_x`, `position_y`, `position_z`, `lap_distance` | 0.0078125 m | 7.8 mm steps: a car moves 0.3 to 0.9 m between 100 Hz samples, and track maps and racing lines are read to centimetres at best |
| `telemetry` | `heading`, `course` | 0.0001220703125 rad | 0.007 degrees: 1.2 cm sideways over 100 m |
| `telemetry` | `pitch`, `roll` | 0.00006103515625 rad | 0.0035 degrees: the whole range is +-0.1 rad, so 3000 steps across it |
| `telemetry` | `speed`, `velocity_longitudinal`, `velocity_lateral`, `velocity_vertical` | 0.0078125 m/s | 0.028 km/h, where displays and comparisons use 0.1 to 1 km/h |
| `telemetry` | `acceleration_longitudinal`, `acceleration_lateral`, `acceleration_vertical` | 0.125 m/s^2 | 0.0127 g, matching 0.01 g g-force traces; the value moves 0.4 m/s^2 between 100 Hz samples and 0.6-1.3 m/s^2 on opponents |
| `telemetry` | `pitch_rate`, `yaw_rate`, `roll_rate` | 0.001953125 rad/s | 0.11 degrees a second; opponents jump 0.02-0.03 rad/s (10-15 steps) between ticks |
| `telemetry` | `pitch_acceleration`, `yaw_acceleration`, `roll_acceleration` | 0.25 rad/s^2 | 0.25 rad/s^2 (14.3 degrees/s^2) on noisy angular acceleration that jumps 0.9-3.4 rad/s^2 between opponent ticks |
| `telemetry` | `throttle`, `brake`, `clutch`, `throttle_filtered`, `brake_filtered`, `clutch_filtered` | 0.0009765625 of full travel | 0.1 % of travel: pedal sensors resolve 10 to 12 bits |
| `telemetry` | `steering`, `steering_filtered` | 0.00048828125 rad | 0.028 degrees of wheel angle, 35x finer than a degree |
| `telemetry` | `steering_shaft_torque`, `engine_torque`, `electric_motor_torque` | 0.125 Nm | 0.125 Nm on values of tens to hundreds of Nm; the steering torque moves 3 Nm between one 100 Hz sample and the next |
| `telemetry` | `engine_rpm`, `clutch_rpm`, `electric_motor_rpm` | 0.5 rpm | 0.5 rpm on thousands; the value moves 3.5 rpm between one 100 Hz sample and the next, seven steps |
| `telemetry` | `engine_water_temperature`, `engine_oil_temperature`, `electric_motor_temperature`, `electric_motor_water_temperature` | 0.03125 K | 0.03 K, well under what a temperature sensor or the tyre model resolves |
| `telemetry` | `turbo_boost_pressure` | 1 Pa | 1 Pa on a hundred thousand |
| `telemetry` | `fuel`, `virtual_energy`, `battery_charge`, `state_of_charge` | 0.0009765625 l (or share) | 1 ml of fuel; a lap uses litres |
| `telemetry` | `regeneration_power` | 1 W | 1 W on kilowatts |
| `telemetry` | `delta_best`, `gap_to_car_ahead`, `gap_to_car_behind`, `gap_to_place_ahead`, `gap_to_place_behind` | 0.000244140625 s | 0.24 ms, four times finer than the millisecond timing is shown to |
| `telemetry` | `push_to_pass_active_time_left`, `push_to_pass_cooldown_left` | 0.0009765625 s | 1 ms |
| `telemetry` | `front_third_spring_deflection`, `rear_third_spring_deflection`, `front_wing_height`, `front_ride_height`, `rear_ride_height` | 0.00006103515625 m | 0.06 mm, on ride heights of 10 to 70 mm |
| `telemetry` | `drag`, `total_downforce`, `front_downforce`, `rear_downforce` | 0.5 N | 0.5 N on thousands |
| `telemetry_wheel` | `suspension_deflection`, `ride_height`, `wheel_vertical_position` | 0.000244140625 m | 0.24 mm, matching damper sensor resolution on travel of tens of mm |
| `telemetry_wheel` | `tire_vertical_deflection` | 0.00048828125 m | 0.49 mm on 20 to 30 mm; the value moves ~1 mm between 100 Hz samples |
| `telemetry_wheel` | `camber`, `toe` | 0.00006103515625 rad | 0.0035 degrees, where alignment is set to 0.05 degrees |
| `telemetry_wheel` | `lateral_force`, `longitudinal_force` | 4 N | 4 N on 3 to 15 kN of tyre force (still twice as fine as tire_load) |
| `telemetry_wheel` | `suspension_force`, `tire_load` | 8 N | 8 N on 3 to 9 kN; the suspension force moves 300 N between one 100 Hz sample and the next, and one step of tyre deflection is worth 30 N |
| `telemetry_wheel` | `brake_temperature`, `brake_optimal_temperature`, `tire_surface_temperature_left`, `tire_surface_temperature_center`, `tire_surface_temperature_right`, `tire_inner_temperature_left`, `tire_inner_temperature_center`, `tire_inner_temperature_right`, `tire_carcass_temperature`, `tire_optimal_temperature` | 0.125 K | 0.125 K, 8x finer than 1 C displays and well under sensor noise |
| `telemetry_wheel` | `brake_pressure`, `sliding_fraction` | 0.0009765625 of full | 0.1 % of full scale, matching pedals |
| `telemetry_wheel` | `rotation_speed` | 0.0625 rad/s | 0.60 rpm of the wheel on 100 to 200 rad/s (matching engine_rpm's 0.5 rpm) |
| `telemetry_wheel` | `lateral_patch_velocity`, `longitudinal_patch_velocity`, `lateral_ground_velocity`, `longitudinal_ground_velocity` | 0.0078125 m/s | 0.028 km/h, as for the car's own speeds |
| `telemetry_wheel` | `tire_pressure`, `tire_cold_pressure` | 0.015625 kPa | 16 Pa (0.002 psi), where pressures are set and read to 0.1 psi |
| `telemetry_wheel` | `tire_wear` | 0.0000152587890625 of the tyre | 0.0015 % of the tyre; a lap wears around 0.1 % |

`--shift N` (`Spec::bono(N)`) makes every step `2^N` times finer (`N` below zero: coarser).
`--opp-shift N` (`Spec::bono_split(shift, opp_shift)`) applies an additional shift only to
opponent rows (`is_player == 0`) and their FK-linked child rows while keeping player rows at
the base step. A `Spec` can also be built column by column.

## Limits

- **Platform verification:** Built and tested on Windows (`x86_64-pc-windows-msvc`). The `cfg(unix)` implementations in `src/oslock.rs` and `src/storage.rs` have not yet been compiled or tested on Linux or macOS.
- **Precision-profile guards:** `Profile::build` skips databases with reserved bytes per page, `auto_vacuum != NONE`, `STRICT` tables, `CHECK` constraints, partial or expression indexes, or tables whose stored column width collides with another table or index of the same b-tree family.
- **Chunk-boundary opponent rows:** `--opp-shift` matches child rows (such as `telemetry_wheel`) against parent `is_player == 0` rowids present in the same 8 MiB chunk; child rows whose parent falls in an adjacent chunk are safely kept at the finer player step.
- **Rust toolchain:** Requires Rust edition 2024.
