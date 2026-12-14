use super::*;
use crate::storage::MemStorage;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const BS: usize = 4096;

/// Small chunks, segments and log, so a few hundred blocks go through every path.
fn opts() -> Options {
    Options {
        chunk_bytes: 16 * BS as u32,
        seg_size: 64 << 10,
        log_budget: 256 << 10,
        cache_extents: 4,
        ..Options::default()
    }
}

/// Opens the container the way another process would: sharing nothing but the file.
fn open(st: &MemStorage) -> Container {
    Container::open(st, Box::new(st.clone()), opts()).unwrap()
}

/// A block that compresses well, not at all, or is all zeroes.
fn block(rng: &mut StdRng) -> Vec<u8> {
    let mut data = vec![0u8; BS];
    match rng.random_range(0..10) {
        0 => {}
        1..=3 => rng.fill(&mut data[..]),
        _ => {
            let seed: u8 = rng.random();
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = seed.wrapping_add((i / 64) as u8);
            }
        }
    }
    data
}

fn exactly(rng: &mut StdRng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| block(rng)).collect()
}

/// One to `max` blocks.
fn blocks(rng: &mut StdRng, max: usize) -> Vec<u8> {
    let n = rng.random_range(1..=max);
    exactly(rng, n)
}

/// What a plain file would hold after the same write.
fn model_write(model: &mut Vec<u8>, off: usize, data: &[u8]) {
    if model.len() < off + data.len() {
        model.resize(off + data.len(), 0);
    }
    model[off..off + data.len()].copy_from_slice(data);
}

fn read_all(c: &Container, st: &MemStorage) -> Vec<u8> {
    let size = c.size(st).unwrap() as usize;
    let mut raw = vec![MaybeUninit::new(0xAAu8); size + BS];
    let (got, full) = c.read(st, 0, &mut raw).unwrap();
    assert!(!full, "a read past the end must say so");
    assert!(got[size..].iter().all(|byte| *byte == 0), "bytes past the end must read as zeroes");
    let out = got[..size].to_vec();
    if size > 0 {
        let mut exact_buf = Box::new_uninit_slice(size);
        let (exact, full) = c.read(st, 0, &mut exact_buf).unwrap();
        assert!(full);
        assert_eq!(exact, out.as_slice());
    }
    out
}

#[track_caller]
fn check(c: &Container, st: &MemStorage, model: &[u8]) {
    let got = read_all(c, st);
    assert_eq!(got.len(), model.len(), "size");
    if let Some(at) = got.iter().zip(model).position(|(a, b)| a != b) {
        panic!("contents differ at byte {at} (block {})", at / BS);
    }
}

#[test]
fn an_empty_file_is_an_empty_container() {
    let st = MemStorage::new();
    let c = open(&st);
    assert_eq!(c.size(&st).unwrap(), 0);
    assert_eq!(c.block_size(&st).unwrap(), None);
    let mut buf = [MaybeUninit::new(1u8); 100];
    let (got, full) = c.read(&st, 0, &mut buf).unwrap();
    assert!(!full);
    assert_eq!(got, &[0u8; 100]);
    c.sync(&st).unwrap();
    c.truncate(&st, 0).unwrap();
    assert!(st.is_empty(), "nothing is written until SQLite writes");
}

#[test]
fn block_size_comes_from_the_database_header() {
    let st = MemStorage::new();
    let c = open(&st);
    let mut page = vec![0u8; 8192];
    page[..16].copy_from_slice(SQLITE_MAGIC);
    page[16..18].copy_from_slice(&8192u16.to_be_bytes());
    c.write(&st, 0, &page).unwrap();
    assert_eq!(c.block_size(&st).unwrap(), Some(8192));
    assert_eq!(read_all(&c, &st), page);
    assert!(!Container::is_plain_sqlite(&st).unwrap(), "the file itself must not look like a database");
}

#[test]
fn writes_read_back_through_seals_syncs_and_reopens() {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(1);
    let mut model = Vec::new();
    let mut c = open(&st);
    for round in 0..600 {
        let at = rng.random_range(0..=(model.len() / BS + 2).min(200));
        let data = blocks(&mut rng, 4);
        c.write(&st, (at * BS) as u64, &data).unwrap();
        model_write(&mut model, at * BS, &data);
        if round % 37 == 0 {
            c.sync(&st).unwrap();
        }
        if round % 53 == 0 {
            c = open(&st);
        }
        if round % 10 == 0 {
            check(&c, &st, &model);
        }
    }
    check(&c, &st, &model);
    let stats = c.stats(&st).unwrap();
    assert!(stats.chunks > 0 && stats.zstd_chunks > 0, "the log should have been sealed: {stats:?}");
    assert!(stats.log_segments <= 5, "the log should stay within its budget: {stats:?}");

    c.seal_all(&st).unwrap();
    check(&c, &st, &model);
    let stats = c.stats(&st).unwrap();
    assert_eq!(stats.hot_blocks, 0);
    check(&open(&st), &st, &model);
}

#[test]
fn any_offset_any_length_any_size() {
    for seed in 0..8 {
        let st = MemStorage::new();
        let mut rng = StdRng::seed_from_u64(100 + seed);
        let mut model = Vec::new();
        let mut c = open(&st);
        for _ in 0..300 {
            match rng.random_range(0..20) {
                0..=11 => {
                    let off = rng.random_range(0..=(model.len() + 3 * BS).min(120 * BS));
                    let mut data = vec![0u8; rng.random_range(1..=3 * BS)];
                    if rng.random_bool(0.7) {
                        rng.fill(&mut data[..]);
                    } else {
                        data.fill(rng.random());
                    }
                    c.write(&st, off as u64, &data).unwrap();
                    model_write(&mut model, off, &data);
                }
                12..=14 => {
                    let size = match rng.random_range(0..4) {
                        0 => rng.random_range(0..=model.len() / BS + 1) * BS,
                        1 => 0,
                        _ => rng.random_range(0..=model.len() + 2 * BS),
                    };
                    c.truncate(&st, size as u64).unwrap();
                    model.resize(size, 0);
                }
                15..=16 => c.sync(&st).unwrap(),
                17 => c.seal_all(&st).unwrap(),
                _ => c = open(&st),
            }
            check(&c, &st, &model);
        }
    }
}

#[test]
fn a_second_process_follows_the_first_and_takes_over() {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(7);
    let mut model = Vec::new();
    let mut a = open(&st);
    let mut b = open(&st);
    for round in 0..900 {
        // The two swap roles now and then: the reader starts writing where the writer stopped
        if rng.random_range(0..60) == 0 {
            std::mem::swap(&mut a, &mut b);
        }
        match rng.random_range(0..12) {
            0..=8 => {
                let at = rng.random_range(0..=(model.len() / BS + 1).min(160));
                let data = blocks(&mut rng, 3);
                a.write(&st, (at * BS) as u64, &data).unwrap();
                model_write(&mut model, at * BS, &data);
            }
            9 => {
                let size = rng.random_range(0..=model.len() / BS) * BS;
                a.truncate(&st, size as u64).unwrap();
                model.resize(size, 0);
            }
            _ => a.sync(&st).unwrap(),
        }
        // Sometimes after every change, sometimes only after space has been reused many times
        if rng.random_range(0..5) == 0 || round % 97 == 0 {
            check(&b, &st, &model);
        }
    }
    check(&a, &st, &model);
    check(&b, &st, &model);
}

#[test]
fn readers_see_whole_blocks_while_a_writer_runs() {
    // Every block holds its own number and a version, repeated, so a block made of two
    // versions, or of another block's bytes, shows
    fn stamp(number: u64, version: u64) -> Vec<u8> {
        let word = ((number << 32) | version).to_le_bytes();
        word.iter().copied().cycle().take(BS).collect()
    }
    let st = MemStorage::new();
    let done = std::sync::atomic::AtomicBool::new(false);
    const BLOCKS: u64 = 90;
    open(&st).write(&st, 0, &(0..BLOCKS).flat_map(|n| stamp(n, 0)).collect::<Vec<u8>>()).unwrap();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            // The readers stop when the writer does, however it ends
            struct Done<'a>(&'a std::sync::atomic::AtomicBool);
            impl Drop for Done<'_> {
                fn drop(&mut self) {
                    self.0.store(true, std::sync::atomic::Ordering::Release);
                }
            }
            let _done = Done(&done);
            let c = open(&st);
            let mut rng = StdRng::seed_from_u64(3);
            for version in 1..2500u64 {
                let number = rng.random_range(0..BLOCKS);
                c.write(&st, number * BS as u64, &stamp(number, version)).unwrap();
                if version % 40 == 0 {
                    c.sync(&st).unwrap();
                }
            }
        });
        for reader in 0..3u64 {
            let (st, done) = (&st, &done);
            scope.spawn(move || {
                let c = open(st);
                let mut rng = StdRng::seed_from_u64(10 + reader);
                let mut seen = vec![0u64; BLOCKS as usize];
                let mut raw = Box::new_uninit_slice(BS);
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    let number = rng.random_range(0..BLOCKS);
                    let (buf, full) = c.read(st, number * BS as u64, &mut raw).unwrap();
                    assert!(full);
                    let word = u64::from_le_bytes(buf[..8].try_into().unwrap());
                    assert_eq!(buf, stamp(word >> 32, word & 0xFFFF_FFFF).as_slice(), "a block must be one version, whole");
                    assert_eq!(word >> 32, number, "a block must be the one asked for");
                    let version = word & 0xFFFF_FFFF;
                    assert!(version >= seen[number as usize], "a block must not go back in time");
                    seen[number as usize] = version;
                }
            });
        }
        writer.join().unwrap();
    });
}

/// Runs random operations, cuts the power at a random moment, and checks what comes back.
fn crash_run(seed: u64) {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(seed);
    // The file as of the last sync, then after each operation since
    let mut history: Vec<Vec<u8>> = vec![Vec::new()];
    for _life in 0..6 {
        let c = open(&st);
        let recovered = read_all(&c, &st);
        // Synced data is back exactly. Of what came after, each block is some version of
        // itself: never garbage, never another block
        let sizes = history.iter().map(Vec::len);
        let (min, max) = (sizes.clone().min().unwrap(), sizes.max().unwrap());
        assert!(recovered.len() % BS == 0 && (min..=max).contains(&recovered.len()), "seed {seed}: size");
        for (number, got) in recovered.chunks(BS).enumerate() {
            let known = history.iter().any(|state| match state.get(number * BS..(number + 1) * BS) {
                Some(block) => block == got,
                None => got.iter().all(|byte| *byte == 0),
            });
            assert!(known, "seed {seed}: block {number} came back as something it never was");
        }
        if history.len() == 1 {
            assert_eq!(recovered, history[0], "seed {seed}: synced data must survive");
        }
        let mut model = recovered;
        history = vec![model.clone()];
        let mut synced_only = false;

        // Die inside an operation, not only between two
        if rng.random_bool(0.6) {
            st.set_fuse(Some(rng.random_range(0..120)));
        }
        let ops = rng.random_range(1..60);
        for op in 0..ops {
            let result = match rng.random_range(0..12) {
                0..=7 => {
                    let at = rng.random_range(0..=(model.len() / BS + 1).min(100));
                    let data = blocks(&mut rng, 3);
                    model_write(&mut model, at * BS, &data);
                    history.push(model.clone());
                    c.write(&st, (at * BS) as u64, &data)
                }
                8 => {
                    let size = rng.random_range(0..=model.len() / BS) * BS;
                    model.resize(size, 0);
                    history.push(model.clone());
                    c.truncate(&st, size as u64)
                }
                9 => c.seal_all(&st).map(|()| history = vec![model.clone()]),
                _ => c.sync(&st).map(|()| history = vec![model.clone()]),
            };
            if result.is_err() {
                break;
            }
            synced_only = op + 1 == ops && history.len() == 1;
        }
        if !synced_only && rng.random_bool(0.3) && c.sync(&st).is_ok() {
            history = vec![model.clone()];
        }
        drop(c);
        // Each write since the last sync reached the disk whole, in part, or not at all
        let policy = rng.random_range(0..4);
        st.crash(|| match policy {
            0 => 256,
            1 => 0,
            2 => [0, 256][rng.random_range(0..2)],
            _ => rng.random_range(0..=256),
        });
    }
}

#[test]
fn power_loss_keeps_synced_data_and_never_invents_any() {
    for seed in 0..3000 {
        crash_run(seed);
    }
}

#[test]
fn settling_is_undone_by_the_next_write() {
    let st = MemStorage::new();
    let c = open(&st);
    c.write(&st, 0, &vec![7u8; BS]).unwrap();
    assert_eq!(c.ckpt(&st).unwrap() & 1, 1);
    c.settle(&st).unwrap();
    let settled = c.ckpt(&st).unwrap();
    assert_eq!(settled & 1, 0);
    // Another process sees the same
    assert_eq!(open(&st).ckpt(&st).unwrap(), settled);
    c.write(&st, BS as u64, &vec![8u8; BS]).unwrap();
    assert_eq!(c.ckpt(&st).unwrap(), settled + 1);
}

#[test]
fn a_base_is_only_installed_over_the_blocks_it_was_made_from() {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(5);
    let c = open(&st);
    let mut model = exactly(&mut rng, 40);
    c.write(&st, 0, &model).unwrap();

    // Re-encode chunk 1 (here with the plain codec) and put it in place
    let image = c.chunk_image(&st, 1).unwrap().unwrap();
    assert_eq!(image.blocks.count(), 16);
    let base = encode_blocks(&image.blocks, 9).unwrap();
    assert!(c.install_base(&st, 1, &image, None, &base, base_codec::ZSTD).unwrap());
    check(&c, &st, &model);

    // A block written after the image was taken stays the newest
    let image = c.chunk_image(&st, 1).unwrap().unwrap();
    let newer = block(&mut rng);
    c.write(&st, 20 * BS as u64, &newer).unwrap();
    model_write(&mut model, 20 * BS, &newer);
    let base = encode_blocks(&image.blocks, 9).unwrap();
    assert!(c.install_base(&st, 1, &image, None, &base, base_codec::ZSTD).unwrap());
    check(&c, &st, &model);

    // An image from before the chunk was sealed again, or cut, is refused
    let image = c.chunk_image(&st, 1).unwrap().unwrap();
    c.seal_all(&st).unwrap();
    assert!(!c.install_base(&st, 1, &image, None, &base, base_codec::ZSTD).unwrap());
    let image = c.chunk_image(&st, 1).unwrap().unwrap();
    c.truncate(&st, 24 * BS as u64).unwrap();
    model.truncate(24 * BS);
    assert!(!c.install_base(&st, 1, &image, None, &base, base_codec::ZSTD).unwrap());
    c.truncate(&st, 40 * BS as u64).unwrap();
    model.resize(40 * BS, 0);
    check(&c, &st, &model);
    check(&open(&st), &st, &model);

    // And one taken under another checkpoint count, when the caller cares
    let image = c.chunk_image(&st, 0).unwrap().unwrap();
    let base = encode_blocks(&image.blocks, 9).unwrap();
    assert!(!c.install_base(&st, 0, &image, Some(image.ckpt + 2), &base, base_codec::ZSTD).unwrap());
    assert!(c.install_base(&st, 0, &image, Some(image.ckpt), &base, base_codec::ZSTD).unwrap());
    check(&c, &st, &model);
}

#[test]
fn the_file_shrinks_when_its_contents_do() {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(9);
    let c = open(&st);
    let mut data = vec![0u8; 400 * BS];
    rng.fill(&mut data[..]);
    c.write(&st, 0, &data).unwrap();
    c.sync(&st).unwrap();
    let full = st.len();
    assert!(full > 400 * BS as u64);
    c.truncate(&st, 0).unwrap();
    c.compact(&st).unwrap();
    assert!(st.len() < full / 8, "freed space goes back to the file system: {} of {full}", st.len());
    check(&c, &st, &[]);

    // What is left moves down into the space a deleted part leaves
    c.write(&st, 0, &data).unwrap();
    c.seal_all(&st).unwrap();
    let full = st.len();
    let mut model = data.clone();
    for number in (0..300).step_by(2) {
        c.write(&st, (number * BS) as u64, &vec![0u8; BS]).unwrap();
        model[number * BS..(number + 1) * BS].fill(0);
    }
    c.seal_all(&st).unwrap();
    c.compact(&st).unwrap();
    assert!(st.len() < full * 3 / 4, "the file shrinks to what it holds: {} of {full}", st.len());
    check(&c, &st, &model);
    check(&open(&st), &st, &model);
    c.truncate(&st, 0).unwrap();
    c.compact(&st).unwrap();
    // Rewriting the same blocks over and over doesn't grow the file without bound
    for _ in 0..40 {
        c.write(&st, 0, &data[..64 * BS]).unwrap();
        c.sync(&st).unwrap();
    }
    assert!(st.len() < 6 * 64 * BS as u64, "space is reused: {} bytes", st.len());
}

#[test]
fn reads_into_uninit_buffers_across_blocks_and_eof() {
    let st = MemStorage::new();
    let mut rng = StdRng::seed_from_u64(42);
    let c = open(&st);
    let mut model = Vec::new();

    // Block 0: compressible (hot ZSTD -> sealed base)
    let mut b0 = vec![0u8; BS];
    for (i, byte) in b0.iter_mut().enumerate() {
        *byte = (i % 13) as u8;
    }
    // Block 1: incompressible (hot RAW -> sealed base)
    let mut b1 = vec![0u8; BS];
    rng.fill(&mut b1[..]);
    // Block 2: left as a hole (Loc::Zero)
    // Block 3: compressible (stays hot ZSTD after seal_all of 0..=1)
    let mut b3 = vec![7u8; BS];
    b3[100..200].fill(9);
    // Block 4: incompressible (stays hot RAW)
    let mut b4 = vec![0u8; BS];
    rng.fill(&mut b4[..]);

    c.write(&st, 0, &b0).unwrap();
    model_write(&mut model, 0, &b0);
    c.write(&st, BS as u64, &b1).unwrap();
    model_write(&mut model, BS, &b1);
    c.seal_all(&st).unwrap();
    c.write(&st, 3 * BS as u64, &b3).unwrap();
    model_write(&mut model, 3 * BS, &b3);
    c.write(&st, 4 * BS as u64, &b4).unwrap();
    model_write(&mut model, 4 * BS, &b4);
    // Shorten inside block 4 so logical_size is not block-aligned
    let logical = 4 * BS + 1234;
    c.truncate(&st, logical as u64).unwrap();
    model.truncate(logical);

    // Unaligned read spanning sealed base (0, 1), zero hole (2), hot ZSTD (3), and partial hot RAW (4)
    let off = 333usize;
    let len = logical - off;
    let mut raw = Box::new_uninit_slice(len);
    let (got, full) = c.read(&st, off as u64, &mut raw).unwrap();
    assert!(full);
    assert_eq!(got, &model[off..]);

    // Partial read crossing EOF must zero sentinel bytes in the tail
    let mut tail_buf = vec![MaybeUninit::new(0xCCu8); 2000];
    let (got, full) = c.read(&st, (logical - 500) as u64, &mut tail_buf).unwrap();
    assert!(!full);
    assert_eq!(&got[..500], &model[logical - 500..]);
    assert!(got[500..].iter().all(|&b| b == 0));

    // Read starting past EOF must zero everything and return false
    let mut past = vec![MaybeUninit::new(0xDDu8); 64];
    let (got, full) = c.read(&st, (logical + 100) as u64, &mut past).unwrap();
    assert!(!full);
    assert!(got.iter().all(|&b| b == 0));

    // Zero-length reads at EOF and past EOF
    let mut empty = [];
    let (got, full) = c.read(&st, logical as u64, &mut empty).unwrap();
    assert!(full);
    assert!(got.is_empty());
    let (got, full) = c.read(&st, (logical + 1) as u64, &mut empty).unwrap();
    assert!(!full);
    assert!(got.is_empty());
}
