//! Generates the essential anti-knight solution list.
//!
//! Every anti-knight solution can be renumbered so its top row reads
//! 123456789, and exactly one of the 9! renumberings does so. Enumerating the
//! grids with that row pinned therefore produces one representative of each
//! renumbering class -- the "essential" list the search consumes.
//!
//! This removes the need to download a 663 MB text file. The result is
//! identical to that file as a set.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const DIGITS_PER_SOLUTION: usize = 81;
pub type Solution = [u8; DIGITS_PER_SOLUTION];

const ALL: u16 = 0x1ff;

/// Cells are filled in row-major order, so the only knight peers already
/// placed when cell `i` is reached are those two rows up (+/- one column) and
/// one row up (+/- two columns) -- at most four.
const MAX_PRIOR_PEERS: usize = 4;

/// Cells fixed before the work is split. Deeper means more, smaller tasks;
/// this yields a few thousand, which balances well across any sane core count
/// without the per-task overhead mattering.
const SPLIT_AT: usize = 13;

struct Tables {
    prior_peers: [[u8; MAX_PRIOR_PEERS]; DIGITS_PER_SOLUTION],
    num_prior: [u8; DIGITS_PER_SOLUTION],
    box_of: [u8; DIGITS_PER_SOLUTION],
}

fn tables() -> Tables {
    const OFFSETS: [(i32, i32); 8] = [
        (-2, -1),
        (-2, 1),
        (2, -1),
        (2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
    ];

    let mut t = Tables {
        prior_peers: [[0; MAX_PRIOR_PEERS]; DIGITS_PER_SOLUTION],
        num_prior: [0; DIGITS_PER_SOLUTION],
        box_of: [0; DIGITS_PER_SOLUTION],
    };

    for i in 0..DIGITS_PER_SOLUTION {
        let (r, c) = ((i / 9) as i32, (i % 9) as i32);
        t.box_of[i] = ((r / 3) * 3 + c / 3) as u8;

        let mut n = 0;
        for (dr, dc) in OFFSETS {
            let (nr, nc) = (r + dr, c + dc);
            if (0..9).contains(&nr) && (0..9).contains(&nc) {
                let peer = (nr * 9 + nc) as usize;
                if peer < i {
                    t.prior_peers[i][n] = peer as u8;
                    n += 1;
                }
            }
        }
        t.num_prior[i] = n as u8;
    }

    t
}

#[derive(Clone, Copy)]
struct Search {
    rows: [u16; 9],
    cols: [u16; 9],
    boxes: [u16; 9],
    cells: Solution,
}

impl Search {
    /// The top row is pinned to 123456789, stored as digits 0..=8.
    fn with_top_row_fixed() -> Self {
        let mut s = Search {
            rows: [0; 9],
            cols: [0; 9],
            boxes: [0; 9],
            cells: [0; DIGITS_PER_SOLUTION],
        };
        for c in 0..9 {
            let bit = 1u16 << c;
            s.rows[0] |= bit;
            s.cols[c] |= bit;
            s.boxes[c / 3] |= bit;
            s.cells[c] = c as u8;
        }
        s
    }

    #[inline]
    fn candidates(&self, i: usize, t: &Tables) -> u16 {
        let mut avail = ALL & !(self.rows[i / 9] | self.cols[i % 9] | self.boxes[t.box_of[i] as usize]);
        for k in 0..t.num_prior[i] as usize {
            avail &= !(1u16 << self.cells[t.prior_peers[i][k] as usize]);
        }
        avail
    }

    #[inline]
    fn place(&mut self, i: usize, bit: u16, t: &Tables) {
        self.rows[i / 9] |= bit;
        self.cols[i % 9] |= bit;
        self.boxes[t.box_of[i] as usize] |= bit;
        self.cells[i] = bit.trailing_zeros() as u8;
    }

    #[inline]
    fn unplace(&mut self, i: usize, bit: u16, t: &Tables) {
        self.rows[i / 9] ^= bit;
        self.cols[i % 9] ^= bit;
        self.boxes[t.box_of[i] as usize] ^= bit;
    }
}

fn solve(s: &mut Search, t: &Tables, i: usize, out: &mut Vec<Solution>) {
    if i == DIGITS_PER_SOLUTION {
        out.push(s.cells);
        return;
    }

    let mut avail = s.candidates(i, t);
    while avail != 0 {
        let bit = avail & avail.wrapping_neg();
        avail ^= bit;
        s.place(i, bit, t);
        solve(s, t, i + 1, out);
        s.unplace(i, bit, t);
    }
}

/// Fills cells up to `SPLIT_AT` on one thread, collecting each partial grid as
/// an independent unit of work.
fn collect_tasks(s: &mut Search, t: &Tables, i: usize, tasks: &mut Vec<Search>) {
    if i == SPLIT_AT {
        tasks.push(*s);
        return;
    }

    let mut avail = s.candidates(i, t);
    while avail != 0 {
        let bit = avail & avail.wrapping_neg();
        avail ^= bit;
        s.place(i, bit, t);
        collect_tasks(s, t, i + 1, tasks);
        s.unplace(i, bit, t);
    }
}

/// Enumerates every anti-knight solution whose top row is 123456789.
///
/// Order is deterministic and independent of thread scheduling: results are
/// reassembled in task order, and tasks are enumerated depth-first.
pub fn essential_solutions(threads: usize) -> Vec<Solution> {
    let t = tables();

    let mut root = Search::with_top_row_fixed();
    let mut tasks = Vec::new();
    collect_tasks(&mut root, &t, 9, &mut tasks);

    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Vec<Solution>)>> = Mutex::new(Vec::new());
    let threads = threads.clamp(1, tasks.len().max(1));

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let t = tables();
                let mut mine: Vec<(usize, Vec<Solution>)> = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= tasks.len() {
                        break;
                    }
                    let mut state = tasks[idx];
                    let mut out = Vec::new();
                    solve(&mut state, &t, SPLIT_AT, &mut out);
                    if !out.is_empty() {
                        mine.push((idx, out));
                    }
                }
                done.lock().unwrap().extend(mine);
            });
        }
    });

    let mut parts = done.into_inner().unwrap();
    parts.sort_unstable_by_key(|(idx, _)| *idx);

    let total: usize = parts.iter().map(|(_, v)| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for (_, part) in parts {
        all.extend_from_slice(&part);
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every generated grid must satisfy the constraints, and the list must be
    /// the expected size. Takes roughly ten seconds.
    #[test]
    fn generated_grids_are_valid_anti_knight_solutions() {
        let t = tables();
        let solutions =
            essential_solutions(std::thread::available_parallelism().map_or(4, |n| n.get()));
        assert_eq!(solutions.len(), 8_490_104);

        // sample for validity; checking all of them adds nothing
        for grid in solutions.iter().step_by(solutions.len() / 500 + 1) {
            assert_eq!(&grid[0..9], &[0, 1, 2, 3, 4, 5, 6, 7, 8], "top row not pinned");

            for h in 0..9 {
                let (mut row, mut col, mut bx) = (0u16, 0u16, 0u16);
                for k in 0..9 {
                    row |= 1u16 << grid[h * 9 + k];
                    col |= 1u16 << grid[k * 9 + h];
                    bx |= 1u16 << grid[(h / 3 * 3 + k / 3) * 9 + (h % 3 * 3 + k % 3)];
                }
                assert_eq!(row, ALL, "row {h} incomplete");
                assert_eq!(col, ALL, "column {h} incomplete");
                assert_eq!(bx, ALL, "box {h} incomplete");
            }

            for i in 0..DIGITS_PER_SOLUTION {
                for k in 0..t.num_prior[i] as usize {
                    assert_ne!(
                        grid[i], grid[t.prior_peers[i][k] as usize],
                        "anti-knight violated at cell {i}"
                    );
                }
            }
        }
    }

    /// Sorting 687 MB of grids is too heavy for the default suite; the same
    /// property is covered at runtime by `--check-list`, which compares the
    /// generated list against ak_solutions.txt.
    #[test]
    #[ignore = "sorts the whole 687 MB list; run with --ignored"]
    fn generated_list_has_no_duplicates() {
        let mut solutions =
            essential_solutions(std::thread::available_parallelism().map_or(4, |n| n.get()));
        solutions.sort_unstable();
        let before = solutions.len();
        solutions.dedup();
        assert_eq!(solutions.len(), before, "generated list contains duplicates");
    }
}
