# CUDA Anti-Knight 8 Given Unique Solution Search

## About

This project uses a "gauntlet" approach and an essential solution list to find all ways to give 8 givens to solve uniquely as an anti-knight Sudoku.

Anti-knight Sudoku follows Classic Sudoku rules, but also digits cannot be the same when they are a knight's move (as in chess) apart. From any given cell, this is up to 8 relative locations: (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 2).

## Essential Solution List

There are `8,490,104 * 9! = 3,080,888,939,520` anti-knight solutions to a 9x9 empty board. The `9!` symmetry is due to "renumbering" where you can always, say, swap all 1s and 2s and have another valid solution.

The "Essential Solution List" is the 8490104 solutions to a grid with `123456789` filled as the top row.

You can generate this list yourself using any brute-force solver, or download the list used by this project from [Google Drive](https://drive.google.com/file/d/1XxxN-t2a5445mPJioeT1NCv1XrDeRj_V/view?usp=sharing). It is too large to provide within this repository (54MB compressed, 663MB uncompressed).

The format of the text file is one solution per line which contains 81 characters which represent the value of each cell from left to right and top to bottom. For example, the first 10 lines of the file are:

```
123456789456789123789123456231564897564897231897231564312645978645978312978312645
123456789456789123789123456231564897564897231897231564312645978648972315975318642
123456789456789123789123456231564897564897231897231564315648972648972315972315648
123456789456789123789123456231564897564897231897231564372615948615948372948372615
123456789456789123789123456231564897564897231897231564372615948618942375945378612
123456789456789123789123456231564897564897231897231564372615948645978312918342675
123456789456789123789123456231564897564897231897231564372615948648972315915348672
123456789456789123789123456231564897564897231897231564375618942618942375942375618
123456789456789123789123456231564897564897231897231564375618942648972315912345678
123456789456789123789123456231564897564897231897231564912345678345678912678912345
```

## Results

There are exactly `4 * 8 * 9! = 11,612,160` ways to have 8 givens solve uniquely in anti-knight. This program produces just the 4 essential ones, and they can be rotated/reflected (`8`) as well as renumbered (`9!`) to produce all of them.

Here is the list of 4 grids:

```
................1.....................2.......3.4.......5.6.......7.........8....
..........................................1.....2.3.4...5.6.7.......8............
..........................................1.....2.3.....4.5.6.7.....8............
..........................................1.....2.3.....4.5.6.7.......8..........
```

## Disjoint Groups

**37,066 of 8,490,104** essential anti-knight solutions (0.43658%) satisfy
Disjoint Groups. Each position within a 3×3 box, such as the upper-left
corner, must contain the digits 1 through 9 across the nine boxes.
Restoring digit labels gives **37,066 × 9! = 13,450,510,080** completed grids.

| Groups containing all nine digits | Solutions with first row fixed |
|---:|---:|
| 0 | 1,899,032 |
| 1 | 4,533,240 |
| 2 | 855,988 |
| 3 | 867,120 |
| 4 | 0 |
| 5 | 297,658 |
| 6–8 | 0 |
| 9 | 37,066 |

The 37,066 solutions form **4,722 classes** under rotations, reflections,
and digit relabeling. Following [SudokuAK's minlex convention](https://github.com/dclamage/SudokuAK/blob/a84b725/src/lib.rs),
renumber each orientation in first-row order and keep the lexicographically
smallest grid. If `s` of the eight transformations return that grid, its
class contains `8/s` distinct normalized grids. The counts reconcile as
11 × 2 + 161 × 4 + 4,550 × 8 = 37,066.

### Reproduce the counts

Extract `ak_solutions.txt` from the archive linked above. Its archive SHA-256
is `c8c6c6ddd028c0d5c4b0d9c0dd1b63feeef9bb994d84942ab53b1fb2e7f2919a`.
The scanner checks each solution, strict sort order, list size, and the
weighted sum of class sizes.

```sh
c++ -std=c++17 -O3 disjoint.cpp -o /tmp/disjoint
/tmp/disjoint ak_solutions.txt
```

An independent check needs only Python 3. Run `python3 disjoint.py` to
reproduce 37,066 without the list. It enumerates legal placements for
one digit, then selects one placement per digit with no overlap. Nine
placements cover all 81 cells. Fixing the first row assigns each placement
to its digit, so each completed grid is counted once.

### Why anti-king and global entropy imply Disjoint Groups

Both constraints select grids with the same row structure. After transposing
if needed, **in each band the rows are cyclic shifts by 0, 3 and 6 cells**
in some order. For example, the first band of one such grid is

```text
123 456 789
456 789 123
789 123 456
```

The implication from this structure to Disjoint Groups has a short proof.
Pick any within-box position, say top left. In each band the three top-left
digits are exactly the three digits in that band's first column, in some
order. Combining the three bands gives the entire first column, hence 1–9.
For any other position use its corresponding column within the first stack.
Transposing preserves Disjoint Groups. This argument works in classic
Sudoku too.

The preceding step, from either extra rule to the cyclic structure, is an
exhaustive result for the 9×9 anti-knight list. The scanner above checks
all 8,490,104 grids. Exactly 802 have this structure. Only 38 of those
admit global entropy, including all four anti-king grids.

Global entropy requires every contiguous 2×2 square to contain a digit
from each of 123, 456 and 789. Renumbering can change this property.
For each normalized grid, the scanner tests all 84 three-digit subsets
for whether they meet all 64 squares. It then counts unordered partitions
of the digits into three such subsets. This tests all possible relabelings.

| Subsets meeting every square | Partitions per grid | Grids | Anti-king | Cyclic in one or both orientations | Disjoint Groups |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 8,489,786 | 0 | 764 | 37,020 |
| 1 | 0 | 272 | 0 | 0 | 0 |
| 2 | 0 | 8 | 0 | 0 | 8 |
| 3 | 1 | 34 | 0 | 34 | 34 |
| 9 | 3 | 4 | 4 | 4 | 4 |

Thus even two distinct qualifying subsets suffice for Disjoint Groups
on this list. The eight grids with exactly two show that the cyclic
structure is sufficient but unnecessary. For fixed entropy labels the
count is (34 + 4 × 3) × 3! × (3!)³ = **59,616** labeled solutions, since
each partition can be assigned to the three ranges in six ways and the
digits permuted independently within each range.

## Building

There are two projects in this repo, in the CPU and GPU folders.

### GPU

Building the GPU project is optional, as the resulting `kernel.ptx` file is committed in the repository at `CPU/cuda/kernel.ptx`.

Building the GPU requires the CUDA SDK installed.

The following `nvcc` command will build:

`nvcc -ptx -o kernel.ptx kernel.cu`

To use the ptx file, copy it to the `CPU/cuda` folder and build the CPU project.

### CPU

**Requirements**

1. The CPU project requires Rust v1.58.0 or later. Use `rustup update stable` to update to this version.
2. Download the list of essential solutions from [Google Drive](https://drive.google.com/file/d/1XxxN-t2a5445mPJioeT1NCv1XrDeRj_V/view?usp=sharing) and extract it to the CPU folder. It should be named `ak_solutions.txt`
3. Change to the CPU directory: `cd CPU`

**Building**

```
cargo build --release
```

**Running**

```
cargo run --release
```

## License

This software is free and open source under the MIT License. See LICENSE.md for details.
