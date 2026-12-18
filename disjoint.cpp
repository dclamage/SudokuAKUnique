// Read the essential solution list in strictly increasing order.
#include <algorithm>
#include <array>
#include <bitset>
#include <fstream>
#include <map>
#include <tuple>
#include <iostream>
#include <string>

using namespace std;

// Return the number of satisfied disjoint groups, or -1 for bad input.
int classify(const string& grid) {
    if (grid.size() != 81 || grid.compare(0, 9, "123456789") != 0) return -1;
    int rows[9]{}, cols[9]{}, boxes[9]{}, groups[9]{};
    for (int i = 0; i < 81; ++i) {
        int r = i / 9, c = i % 9;
        if (grid[i] < '1' || grid[i] > '9') return -1;
        int bit = 1 << (grid[i] - '1');
        int box = 3 * (r / 3) + c / 3;
        if ((rows[r] | cols[c] | boxes[box]) & bit) return -1;
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[box] |= bit;
        groups[3 * (r % 3) + c % 3] |= bit;
        for (int dr : {1, 2}) {
            if (r < dr) continue;
            int dc = 3 - dr;
            int above = i - 9 * dr;
            if ((c >= dc && grid[above - dc] == grid[i]) ||
                (c + dc < 9 && grid[above + dc] == grid[i])) return -1;
        }
    }
    return count(begin(groups), end(groups), 511);
}

// Count only the lexicographically first orientation of each orbit.
// Each transform fixing the normalized grid contributes to its stabilizer.
int canonical_orbit_size(const string& grid) {
    int fixed = 0;
    for (int t = 0; t < 8; ++t) {
        char labels[9]{};
        string other;
        for (int i = 0; i < 81; ++i) {
            int r = i / 9, c = i % 9;
            if (t & 1) swap(r, c);
            if (t & 2) r = 8 - r;
            if (t & 4) c = 8 - c;
            int d = grid[9 * r + c] - '1';
            if (i < 9) labels[d] = '1' + i;
            other += labels[d];
        }
        if (other < grid) return 0;
        fixed += other == grid;
    }
    return 8 / fixed;
}

// Within each band, are the rows the three rotations by multiples of
// three cells? Swap the strides to check stacks instead.
bool cyclic_bands(const string& g, int row, int col) {
    for (int r : {0, 3, 6}) {
        int shift = g[(r + 1) * row] == g[r * row + 3 * col] ? 3 : 6;
        for (int c = 0; c < 9; ++c) {
            if (g[(r + 1) * row + c * col] != g[r * row + (c + shift) % 9 * col] ||
                g[(r + 2) * row + c * col] != g[r * row + (c + 9 - shift) % 9 * col])
                return false;
        }
    }
    return true;
}

bool anti_king(const string& g) {
    for (int i = 9; i < 81; ++i)
        if ((i % 9 > 0 && g[i] == g[i - 10]) ||
            (i % 9 < 8 && g[i] == g[i - 8])) return false;
    return true;
}

// Each bit index is itself a nine-bit digit mask. A triple survives
// precisely when at least one of its three digits occurs in every square.
struct GlobalCounts {
    using Masks = bitset<512>;
    array<Masks, 512> hits{};
    // Key: surviving triples, unordered entropy partitions, anti-king.
    map<tuple<int, int, bool>, array<int, 3>> counts;

    GlobalCounts() {
        for (int t = 0; t < 512; ++t)
            if (Masks(t).count() == 3)
                for (int s = 0; s < 512; ++s)
                    hits[s][t] = (s & t) != 0;
    }

    void add(const string& g, bool disjoint) {
        Masks possible = hits[511];
        auto bit = [&](int i) { return 1 << (g[i] - '1'); };
        for (int r = 0; r < 8 && possible.any(); ++r)
            for (int i = 9 * r; i < 9 * r + 8 && possible.any(); ++i)
                possible &= hits[bit(i) | bit(i + 1) | bit(i + 9) | bit(i + 10)];

        int partitions = 0;
        if (possible.count() >= 3) {
            for (int a = 1; a < 512; ++a) {
                if (!possible[a]) continue;
                for (int b = a + 1; b < 512; ++b) {
                    int c = 511 ^ (a | b);
                    if (!(a & b) && possible[b] && b < c && possible[c])
                        ++partitions;
                }
            }
        }
        auto& row = counts[{int(possible.count()), partitions, anti_king(g)}];
        ++row[0];
        row[1] += disjoint;
        row[2] += cyclic_bands(g, 9, 1) || cyclic_bands(g, 1, 9);
    }

    void print() const {
        cout << "Triples Partitions AntiKing Grids Disjoint Cyclic\n";
        for (const auto& [key, row] : counts) {
            auto [triples, partitions, king] = key;
            cout << triples << ' ' << partitions << ' ' << king << ' '
                 << row[0] << ' ' << row[1] << ' ' << row[2] << '\n';
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        cerr << "Usage: disjoint ak_solutions.txt\n";
        return 1;
    }
    ifstream input(argv[1]);
    array<int, 10> histogram{};
    array<int, 9> orbits{};
    string grid, previous;
    GlobalCounts global;
    int total = 0;
    while (getline(input, grid)) {
        if (!grid.empty() && grid.back() == '\r') grid.pop_back();
        int k = classify(grid);
        if (k < 0 || grid <= previous) {
            cerr << "Invalid or unordered grid at line " << total + 1 << '\n';
            return 1;
        }
        ++total;
        ++histogram[k];
        if (k == 9) ++orbits[canonical_orbit_size(grid)];
        global.add(grid, k == 9);
        previous = grid;
    }
    int weighted = 0;
    for (int n : {1, 2, 4, 8}) weighted += n * orbits[n];
    if (!input.eof() || input.bad() || total != 8490104 || weighted != histogram[9]) {
        cerr << "Check input size, read errors and orbit totals\n";
        return 1;
    }
    for (int k = 0; k <= 9; ++k)
        cout << k << " groups: " << histogram[k] << '\n';
    for (int n : {1, 2, 4, 8})
        cout << "Orbits of size " << n << ": " << orbits[n] << '\n';
    global.print();
}
