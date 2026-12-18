// Read the essential solution list in strictly increasing order.
#include <algorithm>
#include <array>
#include <fstream>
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

int main(int argc, char** argv) {
    if (argc != 2) {
        cerr << "Usage: disjoint ak_solutions.txt\n";
        return 1;
    }
    ifstream input(argv[1]);
    array<int, 10> histogram{};
    array<int, 9> orbits{};
    string grid, previous;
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
}
