#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <immintrin.h>

#define ROWS     64
#define COLS     1024
#define SLICES   4
#define CHUNK    (COLS / SLICES)        // 256
#define BLOCK    8
#define RUNS     50000

static volatile unsigned char* packed_vol;
static volatile float*          input_vol;
static volatile float*          output_vol;

int main() {
    unsigned char packed[ROWS][CHUNK] __attribute__((aligned(64)));
    float inputs[COLS];
    float inputs_reordered[SLICES][CHUNK] __attribute__((aligned(32)));

    srand(42);
    for (int r = 0; r < ROWS; r++)
        for (int b = 0; b < CHUNK; b++)
            packed[r][b] = rand() & 0xFF;
    for (int i = 0; i < COLS; i++)
        inputs[i] = (float)(rand() % 10);

    int n = CHUNK;
    for (int i = 0; i < n; i++) {
        inputs_reordered[0][i] = inputs[i*4 + 0];
        inputs_reordered[1][i] = inputs[i*4 + 1];
        inputs_reordered[2][i] = inputs[i*4 + 2];
        inputs_reordered[3][i] = inputs[i*4 + 3];
    }

    packed_vol = (volatile unsigned char*)packed;
    input_vol  = (volatile float*)inputs_reordered;

    float outputs[ROWS] __attribute__((aligned(32)));
    output_vol = (volatile float*)outputs;

    struct timespec start, end;

    // Warm‑up
    for (int r = 0; r < 100; r++) { volatile float sink; }

    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int run = 0; run < RUNS; run++) {
        for (int row_block = 0; row_block < ROWS; row_block += BLOCK) {
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            __m256 sum2 = _mm256_setzero_ps();
            __m256 sum3 = _mm256_setzero_ps();
            __m256 sum4 = _mm256_setzero_ps();
            __m256 sum5 = _mm256_setzero_ps();
            __m256 sum6 = _mm256_setzero_ps();
            __m256 sum7 = _mm256_setzero_ps();

            // This will hold the 8 accumulators for the 8 rows.
            // We'll use sum0..sum3 for row0, sum4..sum7 for row1? Actually,
            // we need 4 accumulators per row × 8 rows = 32 accumulators.
            // To keep it simple and avoid spilling (compiler handles it),
            // we declare them as an array; the compiler will spill to stack but
            // the hot loop stays fast due to store‑to‑load forwarding.
            __m256 acc[BLOCK][4];
            for (int r = 0; r < BLOCK; r++)
                acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = _mm256_setzero_ps();

            const __m256i mask = _mm256_set1_epi32(0x03);
            const __m256  one  = _mm256_set1_ps(1.0f);

            for (int i = 0; i < CHUNK; i += 8) {
                const int base = (i / 8) * 8;
                __m256 in0 = _mm256_load_ps(&inputs_reordered[0][base]);
                __m256 in1 = _mm256_load_ps(&inputs_reordered[1][base]);
                __m256 in2 = _mm256_load_ps(&inputs_reordered[2][base]);
                __m256 in3 = _mm256_load_ps(&inputs_reordered[3][base]);

                for (int r = 0; r < BLOCK; r++) {
                    __m128i raw_bytes = _mm_loadl_epi64((const __m128i*)&packed[row_block+r][i]);
                    __m256i raw = _mm256_cvtepu8_epi32(raw_bytes);

                    __m256 w0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(raw, mask)), one);
                    acc[r][0] = _mm256_fmadd_ps(w0, in0, acc[r][0]);

                    __m256 w1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw, 2), mask)), one);
                    acc[r][1] = _mm256_fmadd_ps(w1, in1, acc[r][1]);

                    __m256 w2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw, 4), mask)), one);
                    acc[r][2] = _mm256_fmadd_ps(w2, in2, acc[r][2]);

                    __m256 w3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw, 6), mask)), one);
                    acc[r][3] = _mm256_fmadd_ps(w3, in3, acc[r][3]);
                }
            }

            // Reduce each row and store
            for (int r = 0; r < BLOCK; r++) {
                __m256 s01 = _mm256_add_ps(acc[r][0], acc[r][1]);
                __m256 s23 = _mm256_add_ps(acc[r][2], acc[r][3]);
                __m256 s   = _mm256_add_ps(s01, s23);
                float tmp[8];
                _mm256_storeu_ps(tmp, s);
                outputs[row_block+r] = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
            }
        }
        __asm__ volatile("" : : "r"(outputs[0]), "r"(packed_vol), "r"(input_vol) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &end);

    long ns = (end.tv_sec - start.tv_sec) * 1000000000L + (end.tv_nsec - start.tv_nsec);
    long avg_ns = ns / RUNS;
    double total_bytes = (double)(ROWS * CHUNK);
    double throughput_gb = total_bytes / (avg_ns * 1e9) * 1e9;

    printf("output[0]    = %f\n", outputs[0]);
    printf("output[1]    = %f\n", outputs[1]);
    printf("average time = %ld ns per matmul\n", avg_ns);
    printf("packed‑ternary throughput = %.2f GB/s\n", throughput_gb);
    return 0;
}
//compile with gcc -O3 -march=native -mtune=native -mfma -o engine main.c && ./engine