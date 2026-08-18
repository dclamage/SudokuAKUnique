#include <cinttypes>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#define NUM_UNIQUE_DIGITS 8
#define DIGITS_PER_SOLUTION 81
#define WARP_SIZE 32

#define BINOM_LEN ((DIGITS_PER_SOLUTION + 1) * (NUM_UNIQUE_DIGITS + 1))
#define ROT_LEN (DIGITS_PER_SOLUTION * 7)

// Both lookup tables are indexed by per-thread data rather than uniformly
// across a warp, so __constant__ would serialise. They are staged into
// shared memory once per block instead.
#define DECLARE_TABLES()                       \
	__shared__ uint64_t s_binom[BINOM_LEN];    \
	__shared__ uint8_t s_rot[ROT_LEN];

#define LOAD_TABLES(binom, rotations)                                            \
	for (uint32_t i = threadIdx.x; i < BINOM_LEN; i += blockDim.x)               \
	{                                                                            \
		s_binom[i] = binom[i];                                                   \
	}                                                                            \
	for (uint32_t i = threadIdx.x; i < ROT_LEN; i += blockDim.x)                 \
	{                                                                            \
		s_rot[i] = rotations[i];                                                 \
	}                                                                            \
	__syncthreads();

extern "C"
{
	// ------------------------------------------------------------------
	// Combinations
	//
	// The combinatorial number system is a bijection between the ranks
	// [0, C(81, 8)) and the strictly increasing 8-tuples of cells:
	//
	//     rank = C(c0, 1) + C(c1, 2) + ... + C(c7, 8),   c0 < c1 < ... < c7
	//
	// Unranking peels off one cell at a time from the top. This is what
	// lets the GPU generate its own work: the host only ever hands over a
	// range of integers, never a list of combinations.
	// ------------------------------------------------------------------
	__device__ __forceinline__ void unrank(uint64_t rank, const uint64_t *binom, uint8_t *cells)
	{
		for (int k = NUM_UNIQUE_DIGITS; k >= 1; k--)
		{
			// largest c with C(c, k) <= rank
			int lo = k - 1;
			int hi = DIGITS_PER_SOLUTION - 1;
			while (lo < hi)
			{
				int mid = (lo + hi + 1) >> 1;
				if (binom[mid * (NUM_UNIQUE_DIGITS + 1) + k] <= rank)
				{
					lo = mid;
				}
				else
				{
					hi = mid - 1;
				}
			}
			cells[k - 1] = (uint8_t)lo;
			rank -= binom[lo * (NUM_UNIQUE_DIGITS + 1) + k];
		}
	}

	// ------------------------------------------------------------------
	// Canonical form
	//
	// A pattern of cells and its 7 rotations/reflections solve (or fail to
	// solve) identically, so only one representative of each orbit needs
	// testing. We keep the one whose 81-bit occupancy mask is numerically
	// smallest.
	//
	// The comparison below rejects only on a *strictly* smaller rotation. A
	// pattern that is symmetric under one of the transformations maps to
	// itself, and must still be kept.
	// ------------------------------------------------------------------
	__device__ __forceinline__ bool is_canonical(const uint8_t *cells, const uint8_t *rot)
	{
		uint64_t lo = 0, hi = 0;
		for (int i = 0; i < NUM_UNIQUE_DIGITS; i++)
		{
			uint32_t c = cells[i];
			if (c < 64)
			{
				lo |= (1ull << c);
			}
			else
			{
				hi |= (1ull << (c - 64));
			}
		}

		for (int r = 0; r < 7; r++)
		{
			uint64_t rlo = 0, rhi = 0;
			for (int i = 0; i < NUM_UNIQUE_DIGITS; i++)
			{
				uint32_t c = rot[cells[i] * 7 + r];
				if (c < 64)
				{
					rlo |= (1ull << c);
				}
				else
				{
					rhi |= (1ull << (c - 64));
				}
			}

			if (rhi < hi || (rhi == hi && rlo < lo))
			{
				return false;
			}
		}

		return true;
	}

	// ------------------------------------------------------------------
	// Pass 0: keep only the canonical ranks.
	//
	// One thread per rank, no memory traffic beyond the compacted output.
	// Survivors are appended with one warp-aggregated atomic rather than
	// one atomic per surviving thread.
	// ------------------------------------------------------------------
	// The 8 cells pack into the same 8 bytes a rank would occupy, so the
	// output carries the unranked pattern rather than its index. Counting
	// passes then never have to unrank -- which matters, because unranking
	// costs more than the counting does when the board slice is small.
	__device__ __forceinline__ uint64_t pack_cells(const uint8_t *cells)
	{
		uint64_t packed = 0;
		for (int i = 0; i < NUM_UNIQUE_DIGITS; i++)
		{
			packed |= ((uint64_t)cells[i]) << (8 * i);
		}
		return packed;
	}

	__global__ void collect_canonical(uint64_t rank_begin, uint64_t num_ranks,
									  const uint64_t *__restrict__ binom,
									  const uint8_t *__restrict__ rotations,
									  uint64_t *out_patterns, uint32_t *out_count,
									  uint32_t out_capacity)
	{
		DECLARE_TABLES();
		LOAD_TABLES(binom, rotations);

		uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
		bool keep = false;
		uint64_t packed = 0;

		if (tid < num_ranks)
		{
			uint8_t cells[NUM_UNIQUE_DIGITS];
			unrank(rank_begin + tid, s_binom, cells);
			keep = is_canonical(cells, s_rot);
			packed = pack_cells(cells);
		}

		uint32_t ballot = __ballot_sync(0xffffffff, keep);
		if (ballot == 0)
		{
			return;
		}

		uint32_t lane = threadIdx.x & (WARP_SIZE - 1);
		uint32_t leader = __ffs(ballot) - 1;
		uint32_t base = 0;
		if (lane == leader)
		{
			base = atomicAdd(out_count, __popc(ballot));
		}
		base = __shfl_sync(0xffffffff, base, leader);

		if (keep)
		{
			uint32_t slot = base + __popc(ballot & ((1u << lane) - 1));
			if (slot < out_capacity)
			{
				out_patterns[slot] = packed;
			}
		}
	}

	// ------------------------------------------------------------------
	// Counting pass.
	//
	// One warp per pattern. The 32 lanes split the board range between
	// them, so consecutive lanes read consecutive boards; with the boards
	// stored transposed (cell-major) that makes every load coalesced.
	//
	// A board contributes when the 8 cells hold 8 distinct digits. Counts
	// accumulate across passes, so a pattern is only looked at again while
	// its running total is still 0 or 1.
	// ------------------------------------------------------------------
	__global__ void count_pass(const uint8_t *__restrict__ boards, uint32_t num_boards_total,
							   uint32_t board_begin, uint32_t board_count,
							   const uint64_t *__restrict__ in_patterns,
							   const uint32_t *__restrict__ in_counts, uint32_t num_in,
							   uint64_t *out_patterns, uint32_t *out_counts,
							   uint32_t *out_count, uint32_t out_capacity)
	{
		uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
		uint32_t warp_id = global_thread / WARP_SIZE;
		uint32_t lane = global_thread & (WARP_SIZE - 1);
		if (warp_id >= num_in)
		{
			return;
		}

		uint64_t packed = in_patterns[warp_id];

		uint32_t offsets[NUM_UNIQUE_DIGITS];
		for (int i = 0; i < NUM_UNIQUE_DIGITS; i++)
		{
			uint32_t cell = (uint32_t)((packed >> (8 * i)) & 0xFF);
			offsets[i] = cell * num_boards_total + board_begin;
		}

		uint32_t hits = 0;
		for (uint32_t b = lane; b < board_count; b += WARP_SIZE)
		{
			uint32_t mask = 0;
			for (int i = 0; i < NUM_UNIQUE_DIGITS; i++)
			{
				mask |= 1u << boards[offsets[i] + b];
			}
			if (__popc(mask) == NUM_UNIQUE_DIGITS)
			{
				hits++;
			}
		}

		for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
		{
			hits += __shfl_down_sync(0xffffffff, hits, off);
		}

		if (lane == 0)
		{
			uint32_t total = in_counts[warp_id] + hits;
			if (total <= 1)
			{
				uint32_t slot = atomicAdd(out_count, 1);
				if (slot < out_capacity)
				{
					out_patterns[slot] = packed;
					out_counts[slot] = total;
				}
			}
		}
	}
}
