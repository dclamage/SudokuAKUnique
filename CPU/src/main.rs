pub mod board;
pub mod generate;

use generate::Solution;

use cust::function::{BlockSize, GridSize};
use cust::memory::{DeviceBuffer, DeviceSliceIndex};
use cust::prelude::*;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::error::Error;
use std::fs::OpenOptions;
use std::io::{prelude::*, BufWriter};
use std::time::Instant;

pub const NUM_UNIQUE_DIGITS: usize = 8;
pub const DIGITS_PER_SOLUTION: usize = 81;
pub const GRID_SIZE: u8 = 9;

/// Ranks handed to the canonical filter in one launch.
const BATCH_RANKS: u64 = 1 << 26;

/// Canonical patterns average one in eight, but they are nowhere near evenly
/// distributed: colex order visits the top-left-clustered patterns first, and
/// a pattern squeezed into one corner is almost always the smallest member of
/// its orbit. Early batches come out around 60% canonical. Sizing the buffers
/// at the full batch makes overflow impossible rather than merely unlikely.
const CANONICAL_CAPACITY: u32 = BATCH_RANKS as u32;

/// Boards examined by each counting stage. A pattern only advances while its
/// running total is still 0 or 1, so the cheap early stages throw out the
/// overwhelming majority before the expensive full sweep ever sees them. This
/// is worth roughly 240x over a single pass.
///
/// Tuned by measurement (see `--stages`). Once any reasonable ladder is in
/// place the exact shape matters little -- every variant tried landed within
/// 7% on the worst batch -- because what reaches the final sweep is almost
/// entirely patterns with no solution, and those survive every filter.
const STAGE_BOARDS: [u32; 3] = [1_024, 32_768, u32::MAX];

/// Patterns used by the start-up self check.
const SELF_CHECK_RANKS: usize = 8_192;

/// The published answer, for a complete run to check itself against. These
/// are in the original lex-max convention, so they are compared through
/// `canonical_form` rather than directly.
const KNOWN_RESULTS: [&str; 4] = [
    "................1.....................2.......3.4.......5.6.......7.........8....",
    "..........................................1.....2.3.4...5.6.7.......8............",
    "..........................................1.....2.3.....4.5.6.7.....8............",
    "..........................................1.....2.3.....4.5.6.7.......8..........",
];

fn cells_of(grid: &str) -> Vec<u8> {
    grid.bytes()
        .enumerate()
        .filter(|(_, c)| c.is_ascii_digit())
        .map(|(i, _)| i as u8)
        .collect()
}

const SOLUTIONS_FILE: &str = "ak_solutions.txt";

static PTX: &str = include_str!("../cuda/kernel.ptx");

// ---------------------------------------------------------------------------
// Combinatorial number system
//
// rank = C(c0, 1) + C(c1, 2) + ... + C(c7, 8) for c0 < c1 < ... < c7.
// The GPU unranks the same way; these host versions exist to turn results
// back into grids and to check the device against something independent.
// ---------------------------------------------------------------------------

pub fn binomial_table() -> Vec<u64> {
    let stride = NUM_UNIQUE_DIGITS + 1;
    let mut table = vec![0u64; (DIGITS_PER_SOLUTION + 1) * stride];
    for n in 0..=DIGITS_PER_SOLUTION {
        table[n * stride] = 1;
        for k in 1..=NUM_UNIQUE_DIGITS.min(n) {
            let above = table[(n - 1) * stride + k];
            let left = table[(n - 1) * stride + k - 1];
            table[n * stride + k] = above + left;
        }
    }
    table
}

pub fn total_combinations(binom: &[u64]) -> u64 {
    binom[DIGITS_PER_SOLUTION * (NUM_UNIQUE_DIGITS + 1) + NUM_UNIQUE_DIGITS]
}

pub fn unrank(mut rank: u64, binom: &[u64]) -> [u8; NUM_UNIQUE_DIGITS] {
    let stride = NUM_UNIQUE_DIGITS + 1;
    let mut cells = [0u8; NUM_UNIQUE_DIGITS];
    for k in (1..=NUM_UNIQUE_DIGITS).rev() {
        let (mut lo, mut hi) = (k - 1, DIGITS_PER_SOLUTION - 1);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if binom[mid * stride + k] <= rank {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        cells[k - 1] = lo as u8;
        rank -= binom[lo * stride + k];
    }
    cells
}

pub fn rank_of(cells: &[u8], binom: &[u64]) -> u64 {
    let stride = NUM_UNIQUE_DIGITS + 1;
    cells
        .iter()
        .enumerate()
        .map(|(i, &c)| binom[c as usize * stride + i + 1])
        .sum()
}

/// The 8 cells fit in the 8 bytes a rank would take, so patterns travel
/// through the pipeline already unranked. Counting passes then never unrank,
/// which matters because unranking costs more than the counting itself once
/// the board slice is small.
pub fn pack_cells(cells: &[u8]) -> u64 {
    cells
        .iter()
        .enumerate()
        .fold(0u64, |p, (i, &c)| p | ((c as u64) << (8 * i)))
}

pub fn unpack_cells(packed: u64) -> [u8; NUM_UNIQUE_DIGITS] {
    let mut cells = [0u8; NUM_UNIQUE_DIGITS];
    for (i, cell) in cells.iter_mut().enumerate() {
        *cell = ((packed >> (8 * i)) & 0xFF) as u8;
    }
    cells
}

// ---------------------------------------------------------------------------
// Symmetry
// ---------------------------------------------------------------------------

/// For each cell, where it lands under each of the 7 non-identity symmetries
/// of the square.
pub fn rotation_table() -> Vec<u8> {
    let g = GRID_SIZE;
    let max = g - 1;
    let mut table = vec![0u8; DIGITS_PER_SOLUTION * 7];
    for cell in 0..DIGITS_PER_SOLUTION {
        let r = (cell as u8) / g;
        let c = (cell as u8) % g;
        let mapped = [
            r * g + (max - c),
            (max - r) * g + c,
            (max - r) * g + (max - c),
            c * g + r,
            c * g + (max - r),
            (max - c) * g + r,
            (max - c) * g + (max - r),
        ];
        table[cell * 7..cell * 7 + 7].copy_from_slice(&mapped);
    }
    table
}

fn mask_of(cells: &[u8]) -> u128 {
    cells.iter().fold(0u128, |m, &c| m | (1u128 << c))
}

/// A pattern and its 7 transformations solve identically, so only the
/// numerically smallest occupancy mask in each orbit is tested.
///
/// Note the `<` rather than `<=`: a pattern that maps to itself under some
/// transformation is its own smallest form and must be kept. Rejecting on
/// equality would silently discard every symmetric pattern.
pub fn is_canonical(cells: &[u8], rotations: &[u8]) -> bool {
    let mask = mask_of(cells);
    for r in 0..7 {
        let rotated = cells
            .iter()
            .fold(0u128, |m, &c| m | (1u128 << rotations[c as usize * 7 + r]));
        if rotated < mask {
            return false;
        }
    }
    true
}

/// The canonical representative of a pattern's orbit under the 8 symmetries.
///
/// Two runs can legitimately report different members of the same orbit, so
/// results are only comparable after passing through this.
pub fn canonical_form(cells: &[u8], rotations: &[u8]) -> [u8; NUM_UNIQUE_DIGITS] {
    let mut best = [0u8; NUM_UNIQUE_DIGITS];
    best.copy_from_slice(cells);
    let mut best_mask = mask_of(cells);

    for r in 0..7 {
        let mut image = [0u8; NUM_UNIQUE_DIGITS];
        for (i, &c) in cells.iter().enumerate() {
            image[i] = rotations[c as usize * 7 + r];
        }
        image.sort_unstable();
        let mask = mask_of(&image);
        if mask < best_mask {
            best_mask = mask;
            best = image;
        }
    }

    best
}

pub fn cells_to_string(cells: &[u8]) -> String {
    let mut grid = ['.'; DIGITS_PER_SOLUTION];
    for (i, &c) in cells.iter().enumerate() {
        grid[c as usize] = (i as u8 + b'1') as char;
    }
    grid.iter().collect()
}

// ---------------------------------------------------------------------------
// Solution list
// ---------------------------------------------------------------------------

/// Reads a solution list from disk. Digits are stored as 0..=8.
fn read_solutions(path: &str) -> Result<Vec<Solution>, Box<dyn Error>> {
    let raw = std::fs::read(path)?;
    let line_len = DIGITS_PER_SOLUTION + 1;
    let count = raw.len() / line_len;
    if count == 0 {
        return Err(format!("{path} contains no solutions").into());
    }

    let mut out = Vec::with_capacity(count);
    for (i, chunk) in raw.chunks_exact(line_len).enumerate() {
        let mut grid = [0u8; DIGITS_PER_SOLUTION];
        for (c, &ch) in chunk[..DIGITS_PER_SOLUTION].iter().enumerate() {
            if !(b'1'..=b'9').contains(&ch) {
                return Err(format!("{path}: bad digit {ch:?} in solution {i}").into());
            }
            grid[c] = ch - b'1';
        }
        out.push(grid);
    }

    Ok(out)
}

/// Lays the solution list out cell-major, so that
/// `boards[cell * num_boards + board]` puts consecutive boards in consecutive
/// bytes. That is what makes the counting kernel's loads coalesce.
fn transpose(solutions: &[Solution], seed: u64) -> (Vec<u8>, u32) {
    let n = solutions.len();

    // Shuffle so the cheap early stages see a representative sample. A fixed
    // seed keeps runs reproducible; the final stage covers every board
    // regardless, so the answer does not depend on the order.
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    order.shuffle(&mut rng);

    let mut boards = vec![0u8; DIGITS_PER_SOLUTION * n];
    for (b, &src) in order.iter().enumerate() {
        let grid = &solutions[src as usize];
        for c in 0..DIGITS_PER_SOLUTION {
            boards[c * n + b] = grid[c];
        }
    }

    (boards, n as u32)
}

// ---------------------------------------------------------------------------

struct Gpu<'a> {
    stream: &'a Stream,
    count_pass: &'a Function<'a>,
    boards: &'a DeviceBuffer<u8>,
    num_boards: u32,
}

impl Gpu<'_> {
    /// One counting stage: scores `num_in` patterns against a slice of the
    /// board list and compacts those still at 0 or 1 into the output buffers.
    #[allow(clippy::too_many_arguments)]
    fn count_stage(
        &self,
        board_begin: u32,
        board_count: u32,
        in_patterns: &DeviceBuffer<u64>,
        in_counts: &DeviceBuffer<u32>,
        num_in: u32,
        out_patterns: &DeviceBuffer<u64>,
        out_counts: &DeviceBuffer<u32>,
        out_count: &mut DeviceBuffer<u32>,
        capacity: u32,
    ) -> Result<u32, Box<dyn Error>> {
        out_count.copy_from(&[0u32])?;

        // one warp per pattern
        let block: u32 = 256;
        let threads = num_in as u64 * 32;
        let blocks = threads.div_ceil(block as u64) as u32;

        // the launch! macro only accepts plain identifiers here
        let count_pass = self.count_pass;
        let stream = self.stream;
        unsafe {
            launch!(
                count_pass<<<GridSize::x(blocks), BlockSize::x(block), 0, stream>>>(
                    self.boards.as_device_ptr(),
                    self.num_boards,
                    board_begin,
                    board_count,
                    in_patterns.as_device_ptr(),
                    in_counts.as_device_ptr(),
                    num_in,
                    out_patterns.as_device_ptr(),
                    out_counts.as_device_ptr(),
                    out_count.as_device_ptr(),
                    capacity,
                )
            )?;
        }
        stream.synchronize()?;

        let mut n = [0u32];
        out_count.copy_to(&mut n)?;
        if n[0] > capacity {
            return Err(format!(
                "survivor buffer overflow: {} patterns survived a stage with capacity {capacity}",
                n[0]
            )
            .into());
        }
        Ok(n[0])
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // `--batches N` stops after N batches. Useful for timing a run before
    // committing to the whole space; the result is then partial.
    let verbose = std::env::args().any(|a| a == "--verbose");
    // The solution list can be generated instead of downloaded. `--generate`
    // forces that even when the file is present; `--check-list` does both and
    // requires them to be identical.
    let force_generate = std::env::args().any(|a| a == "--generate");
    // `--stages 256,8192,max` overrides the counting ladder, for tuning it.
    let stages: Vec<u32> = std::env::args()
        .skip_while(|a| a != "--stages")
        .nth(1)
        .map(|spec| {
            spec.split(',')
                .map(|p| if p == "max" { u32::MAX } else { p.parse().expect("bad --stages") })
                .collect()
        })
        .unwrap_or_else(|| STAGE_BOARDS.to_vec());
    let check_list = std::env::args().any(|a| a == "--check-list");
    // `--skip N` starts at batch N. Only useful for sampling the cost of the
    // run at different points; the result is then partial.
    let skip_batches: u64 = std::env::args()
        .skip_while(|a| a != "--skip")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let max_batches: Option<u64> = std::env::args()
        .skip_while(|a| a != "--batches")
        .nth(1)
        .and_then(|s| s.parse().ok());

    let binom = binomial_table();
    let rotations = rotation_table();
    let total = total_combinations(&binom);

    let list_start = Instant::now();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let have_file = std::path::Path::new(SOLUTIONS_FILE).exists();

    let solutions = if check_list {
        println!("Generating the solution list and comparing it against {SOLUTIONS_FILE}...");
        let generated = generate::essential_solutions(threads);
        let from_file = read_solutions(SOLUTIONS_FILE)?;
        let (mut a, mut b) = (generated.clone(), from_file);
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return Err(format!(
                "generated list ({} solutions) differs from {SOLUTIONS_FILE} ({} solutions)",
                a.len(),
                b.len()
            )
            .into());
        }
        println!("Identical: {} solutions.", generated.len());
        generated
    } else if force_generate || !have_file {
        if !have_file && !force_generate {
            println!("No {SOLUTIONS_FILE} found; generating the solution list...");
        } else {
            println!("Generating the solution list...");
        }
        generate::essential_solutions(threads)
    } else {
        println!("Reading {SOLUTIONS_FILE}...");
        read_solutions(SOLUTIONS_FILE)?
    };

    let (boards_host, num_boards) = transpose(&solutions, 0x5EED);
    drop(solutions);
    println!(
        "{num_boards} solutions ready in {:?} ({threads} threads)",
        list_start.elapsed()
    );

    let _ctx = cust::quick_init()?;
    let module = Module::from_ptx(PTX, &[])?;
    let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
    let collect_canonical = module.get_function("collect_canonical")?;
    let count_pass = module.get_function("count_pass")?;

    let upload_start = Instant::now();
    let boards_gpu = DeviceBuffer::from_slice(&boards_host)?;
    let binom_gpu = DeviceBuffer::from_slice(&binom)?;
    let rotations_gpu = DeviceBuffer::from_slice(&rotations)?;
    println!(
        "Uploaded {:.2} GB of boards in {:?}",
        boards_host.len() as f64 / 1e9,
        upload_start.elapsed()
    );

    let cap = CANONICAL_CAPACITY;
    let canon_ranks = unsafe { DeviceBuffer::<u64>::uninitialized(cap as usize)? };
    let zero_counts = DeviceBuffer::<u32>::zeroed(cap as usize)?;
    let ping_ranks = unsafe { DeviceBuffer::<u64>::uninitialized(cap as usize)? };
    let ping_counts = unsafe { DeviceBuffer::<u32>::uninitialized(cap as usize)? };
    let pong_ranks = unsafe { DeviceBuffer::<u64>::uninitialized(cap as usize)? };
    let pong_counts = unsafe { DeviceBuffer::<u32>::uninitialized(cap as usize)? };
    let mut counter = DeviceBuffer::<u32>::zeroed(1)?;

    let gpu = Gpu {
        stream: &stream,
        count_pass: &count_pass,
        boards: &boards_gpu,
        num_boards,
    };

    // ---- self check ------------------------------------------------------
    // Score patterns against slices of the board list on both the GPU and the
    // CPU and require exact agreement. This exercises unranking, the
    // distinct-digit test, the board offset, the cross-stage accumulator and
    // the compaction before committing to a long run.
    {
        let check_start = Instant::now();
        let n = num_boards as usize;

        // Sample canonical patterns from across the whole space by rejection.
        // Scanning forward instead would crawl: colex order groups patterns
        // that share their high cells, and canonicality is mostly decided by
        // those, so non-canonical runs are millions of ranks long.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE);
        let mut samples: Vec<[u8; NUM_UNIQUE_DIGITS]> = Vec::with_capacity(SELF_CHECK_RANKS);
        while samples.len() < SELF_CHECK_RANKS {
            let cells = unrank(rng.gen_range(0..total), &binom);
            if is_canonical(&cells, &rotations) {
                samples.push(cells);
            }
        }
        let packed: Vec<u64> = samples.iter().map(|c| pack_cells(c)).collect();
        let in_patterns = DeviceBuffer::from_slice(&packed)?;

        let cpu_counts = |begin: u32, count: u32| -> Vec<u32> {
            samples
                .iter()
                .map(|cells| {
                    (begin..begin + count)
                        .filter(|&b| {
                            let mut mask = 0u16;
                            for &c in cells {
                                mask |= 1u16 << boards_host[c as usize * n + b as usize];
                            }
                            mask.count_ones() == NUM_UNIQUE_DIGITS as u32
                        })
                        .count() as u32
                })
                .collect()
        };

        let read_back = |ranks: &DeviceBuffer<u64>,
                         counts: &DeviceBuffer<u32>,
                         len: u32|
         -> Result<Vec<(u64, u32)>, Box<dyn Error>> {
            let mut r = vec![0u64; len as usize];
            let mut c = vec![0u32; len as usize];
            if len > 0 {
                (0..len as usize).index(ranks).copy_to(&mut r)?;
                (0..len as usize).index(counts).copy_to(&mut c)?;
            }
            let mut pairs: Vec<(u64, u32)> = r.into_iter().zip(c).collect();
            pairs.sort_unstable();
            Ok(pairs)
        };

        let expect = |begin: u32, count: u32| -> Vec<(u64, u32)> {
            let mut v: Vec<(u64, u32)> = packed
                .iter()
                .copied()
                .zip(cpu_counts(begin, count))
                .filter(|&(_, c)| c <= 1)
                .collect();
            v.sort_unstable();
            v
        };

        // (a) a slice small enough that plenty of patterns survive, so the
        //     compaction path is genuinely exercised
        // (b) a slice starting part way in, to check the board offset
        for (begin, count, label) in [(0u32, 96u32, "0..96"), (1_000, 4_000, "1000..5000")] {
            let got_n = gpu.count_stage(
                begin,
                count,
                &in_patterns,
                &zero_counts,
                packed.len() as u32,
                &ping_ranks,
                &ping_counts,
                &mut counter,
                cap,
            )?;
            if read_back(&ping_ranks, &ping_counts, got_n)? != expect(begin, count) {
                return Err(format!("self check failed on board slice {label}").into());
            }
        }

        // (c) two stages must accumulate to the same answer as one sweep
        let split_n = gpu.count_stage(
            0,
            96,
            &in_patterns,
            &zero_counts,
            packed.len() as u32,
            &ping_ranks,
            &ping_counts,
            &mut counter,
            cap,
        )?;
        let split_n = gpu.count_stage(
            96,
            4_904,
            &ping_ranks,
            &ping_counts,
            split_n,
            &pong_ranks,
            &pong_counts,
            &mut counter,
            cap,
        )?;
        if read_back(&pong_ranks, &pong_counts, split_n)? != expect(0, 5_000) {
            return Err("self check failed: staged counts do not match a single sweep".into());
        }

        println!(
            "Self check passed: {} patterns agree with the CPU across 3 configurations ({:?})",
            packed.len(),
            check_start.elapsed()
        );
    }

    // ---- main search -----------------------------------------------------
    let out_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open("ak_unique.txt")?;
    let mut out_file = BufWriter::new(out_file);

    let mut results: Vec<[u8; NUM_UNIQUE_DIGITS]> = Vec::new();
    let mut total_canonical: u64 = 0;
    let mut num_no_solution: u64 = 0;
    let run_start = Instant::now();
    let mut rank_begin: u64 = (skip_batches * BATCH_RANKS).min(total);
    let mut batch_index = skip_batches;
    let num_batches = total.div_ceil(BATCH_RANKS);

    while rank_begin < total {
        let batch = BATCH_RANKS.min(total - rank_begin);

        // Pass 0: reduce this range of ranks to its canonical representatives.
        let t_canon = Instant::now();
        counter.copy_from(&[0u32])?;
        let block: u32 = 256;
        let blocks = batch.div_ceil(block as u64) as u32;
        unsafe {
            launch!(
                collect_canonical<<<GridSize::x(blocks), BlockSize::x(block), 0, stream>>>(
                    rank_begin,
                    batch,
                    binom_gpu.as_device_ptr(),
                    rotations_gpu.as_device_ptr(),
                    canon_ranks.as_device_ptr(),
                    counter.as_device_ptr(),
                    cap,
                )
            )?;
        }
        stream.synchronize()?;
        let mut n = [0u32];
        counter.copy_to(&mut n)?;
        let mut num_in = n[0];
        if num_in > cap {
            return Err(format!(
                "canonical buffer overflow: {num_in} patterns in a batch with capacity {cap}"
            )
            .into());
        }
        total_canonical += num_in as u64;
        if verbose {
            println!(
                "    canonical: {num_in} of {batch} ({:.1}%) | {:?}",
                num_in as f64 * 100.0 / batch as f64,
                t_canon.elapsed()
            );
        }

        // Counting stages, widening the board slice each time. Patterns and
        // their running totals ping-pong between two pairs of buffers.
        let mut cur_ranks: &DeviceBuffer<u64> = &canon_ranks;
        let mut cur_counts: &DeviceBuffer<u32> = &zero_counts;
        let mut use_ping = true;

        for (stage, &want) in stages.iter().enumerate() {
            if num_in == 0 {
                break;
            }
            let begin: u32 = if stage == 0 {
                0
            } else {
                stages[stage - 1].min(num_boards)
            };
            let end = want.min(num_boards);
            if begin >= end {
                continue;
            }

            let (dst_ranks, dst_counts) = if use_ping {
                (&ping_ranks, &ping_counts)
            } else {
                (&pong_ranks, &pong_counts)
            };

            let t_stage = Instant::now();
            let before = num_in;
            num_in = gpu.count_stage(
                begin,
                end - begin,
                cur_ranks,
                cur_counts,
                num_in,
                dst_ranks,
                dst_counts,
                &mut counter,
                cap,
            )?;
            if verbose {
                println!(
                    "    stage {stage}: boards {begin}..{end} | in {before} -> out {num_in} | {:?}",
                    t_stage.elapsed()
                );
            }

            cur_ranks = dst_ranks;
            cur_counts = dst_counts;
            use_ping = !use_ping;
        }

        // Whatever is left has been scored against every board.
        if num_in > 0 {
            let mut r = vec![0u64; num_in as usize];
            let mut c = vec![0u32; num_in as usize];
            (0..num_in as usize).index(cur_ranks).copy_to(&mut r)?;
            (0..num_in as usize).index(cur_counts).copy_to(&mut c)?;
            for (packed, count) in r.into_iter().zip(c) {
                if count == 1 {
                    let cells = unpack_cells(packed);
                    writeln!(out_file, "{}", cells_to_string(&cells))?;
                    results.push(cells);
                } else {
                    num_no_solution += 1;
                }
            }
            out_file.flush()?;
        }

        batch_index += 1;
        rank_begin += batch;
        let done = rank_begin as f64 / total as f64;
        let elapsed = run_start.elapsed();
        let eta = elapsed.mul_f64((1.0 - done) / done.max(1e-9));
        println!(
            "[{elapsed:.1?}] batch {batch_index}/{num_batches} ({:.1}%) \
             canonical so far {total_canonical} | unique {} | eta {eta:.1?}",
            done * 100.0,
            results.len()
        );

        if max_batches.is_some_and(|m| batch_index >= skip_batches + m) {
            println!("\nStopping after {batch_index} batches (--batches); result is PARTIAL.");
            break;
        }
    }

    println!("\nComplete in {:?}", run_start.elapsed());
    println!("Canonical patterns tested : {total_canonical}");
    println!("Patterns with no solution : {num_no_solution}");
    println!("Patterns solving uniquely : {}", results.len());
    for cells in &results {
        println!("  {}", cells_to_string(cells));
    }

    // A complete run should reproduce the published answer exactly, up to the
    // choice of orbit representative.
    let complete = skip_batches == 0 && max_batches.is_none();
    if complete {
        let mut found: Vec<[u8; NUM_UNIQUE_DIGITS]> = results
            .iter()
            .map(|c| canonical_form(c, &rotations))
            .collect();
        let mut expected: Vec<[u8; NUM_UNIQUE_DIGITS]> = KNOWN_RESULTS
            .iter()
            .map(|g| canonical_form(&cells_of(g), &rotations))
            .collect();
        found.sort_unstable();
        expected.sort_unstable();

        if found == expected {
            println!("\nMatches the published result of 4 grids (compared as orbits).");
        } else {
            println!("\nDOES NOT match the published result.");
            for cells in expected.iter().filter(|c| !found.contains(c)) {
                println!("  missing: {}", cells_to_string(cells));
            }
            for cells in found.iter().filter(|c| !expected.contains(c)) {
                println!("  extra:   {}", cells_to_string(cells));
            }
        }
    } else {
        println!("\nPartial run (--skip / --batches); not compared to the published result.");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use itertools::Itertools;

    #[test]
    fn binomial_matches_known_value() {
        let binom = binomial_table();
        assert_eq!(total_combinations(&binom), 32_164_253_550);
    }

    #[test]
    fn unrank_round_trips_and_is_ordered() {
        let binom = binomial_table();
        let total = total_combinations(&binom);
        for rank in [0u64, 1, 12345, 999_999_999, total / 3, total - 1] {
            let cells = unrank(rank, &binom);
            assert!(
                cells.windows(2).all(|w| w[0] < w[1]),
                "unrank({rank}) not increasing: {cells:?}"
            );
            assert!(cells.iter().all(|&c| (c as usize) < DIGITS_PER_SOLUTION));
            assert_eq!(rank_of(&cells, &binom), rank);
        }
    }

    /// The combinatorial number system in this orientation walks the
    /// combinations in colex order, which means the first C(12, 8) ranks are
    /// exactly the 8-subsets of {0..11}, in colex order among themselves.
    #[test]
    fn unrank_enumerates_combinations_in_colex_order() {
        let binom = binomial_table();
        let expected: Vec<Vec<u8>> = (0..12u8)
            .combinations(NUM_UNIQUE_DIGITS)
            .sorted_by_key(|c| c.iter().rev().copied().collect::<Vec<u8>>())
            .collect();
        assert_eq!(expected.len(), 495);
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(&unrank(i as u64, &binom).to_vec(), want, "at rank {i}");
        }
    }

    /// Ranking and unranking must agree across the whole space, and the order
    /// must be strictly increasing.
    #[test]
    fn rank_and_unrank_agree_over_the_whole_range() {
        let binom = binomial_table();
        let total = total_combinations(&binom);
        let mut prev = unrank(0, &binom);
        for step in 0..2000u64 {
            let rank = (total / 2000) * step;
            let cells = unrank(rank, &binom);
            assert!(cells.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(rank_of(&cells, &binom), rank);
            if step > 0 {
                let a: Vec<u8> = prev.iter().rev().copied().collect();
                let b: Vec<u8> = cells.iter().rev().copied().collect();
                assert!(a < b, "colex order broken between ranks");
            }
            prev = cells;
        }
    }

    /// Every orbit under the 8 symmetries must contribute exactly one
    /// canonical pattern -- including orbits whose members map to themselves.
    #[test]
    fn canonical_picks_exactly_one_per_orbit() {
        let rotations = rotation_table();
        let mut symmetric_seen = 0;
        for combo in (0..27u8).combinations(NUM_UNIQUE_DIGITS).take(60_000) {
            let orbit: Vec<Vec<u8>> = (0..7)
                .map(|r| {
                    combo
                        .iter()
                        .map(|&c| rotations[c as usize * 7 + r])
                        .sorted()
                        .collect()
                })
                .chain(std::iter::once(combo.clone()))
                .collect();
            let canonical = orbit
                .iter()
                .filter(|m| is_canonical(m, &rotations))
                .map(|m| mask_of(m))
                .unique()
                .count();
            assert_eq!(canonical, 1, "orbit of {combo:?} has {canonical} canonical forms");
            if orbit.iter().map(|m| mask_of(m)).unique().count() < 8 {
                symmetric_seen += 1;
            }
        }
        assert!(
            symmetric_seen > 0,
            "test did not cover any self-symmetric patterns"
        );
    }

    /// The four grids the search is expected to produce, checked against the
    /// backtracking solver rather than the counting method.
    #[test]
    fn known_results_are_uniquely_solvable() {
        let known = KNOWN_RESULTS;
        let rotations = rotation_table();
        let binom = binomial_table();
        for grid in known {
            let board = Board::from_given_str(grid).expect("givens contradict");
            assert_eq!(board.count_solutions(3), 1, "{grid} is not unique");

            // The published grids use the original lex-max convention; this
            // search canonicalises by smallest occupancy mask. Both pick one
            // representative per orbit, just not the same one -- so what must
            // hold is that the orbit's canonical member passes the filter the
            // search actually applies, and round-trips through the ranking.
            let cells = cells_of(grid);
            assert_eq!(cells.len(), NUM_UNIQUE_DIGITS);

            let canonical = canonical_form(&cells, &rotations);
            assert!(
                is_canonical(&canonical, &rotations),
                "canonical form of {grid} does not pass the search's filter"
            );
            assert_eq!(unrank(rank_of(&canonical, &binom), &binom), canonical);

            // canonicalising is idempotent and orbit-invariant
            for r in 0..7 {
                let mut image = [0u8; NUM_UNIQUE_DIGITS];
                for (i, &c) in cells.iter().enumerate() {
                    image[i] = rotations[c as usize * 7 + r];
                }
                image.sort_unstable();
                assert_eq!(
                    canonical_form(&image, &rotations),
                    canonical,
                    "orbit members of {grid} disagree on canonical form"
                );
            }
        }
    }
}
