#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <immintrin.h>

#define WEIGHTS  1024
#define BYTES    256
#define RUNS     1000000

int main() {
    unsigned char packed[BYTES];
    float inputs[WEIGHTS];

    srand(42);
    for (int i = 0; i < BYTES; i++) packed[i] = rand() & 0xFF;
    for (int i = 0; i < WEIGHTS; i++) inputs[i] = (float)(rand() % 10);

    // reorder inputs into 4 contiguous groups
    // before: [w0 w1 w2 w3] [w0 w1 w2 w3] ...
    // after:  [w0 w0 w0 ...] [w1 w1 w1 ...] [w2 w2 ...] [w3 w3 ...]
    float inputs_reordered[WEIGHTS];
    int n = WEIGHTS / 4;  // 256 values per group
    for (int i = 0; i < n; i++) {
        inputs_reordered[0*n + i] = inputs[i*4 + 0]; // all w0 inputs
        inputs_reordered[1*n + i] = inputs[i*4 + 1]; // all w1 inputs
        inputs_reordered[2*n + i] = inputs[i*4 + 2]; // all w2 inputs
        inputs_reordered[3*n + i] = inputs[i*4 + 3]; // all w3 inputs
    }

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    float sum = 0;
    for (int r = 0; r < RUNS; r++) {
        sum = 0;

        __m256 sum_vec = _mm256_setzero_ps();
        __m256i mask   = _mm256_set1_epi32(0x03);
        __m256  one    = _mm256_set1_ps(1.0f);

        for (int i = 0; i < BYTES; i += 8) {
            int idx = i / 8;  // which group of 8 bytes

            // load 8 packed bytes
            __m128i bytes = _mm_loadl_epi64((__m128i*)&packed[i]);
            __m256i raw   = _mm256_cvtepu8_epi32(bytes);

            // w0: contiguous load from group 0
            __m256i w0  = _mm256_and_si256(raw, mask);
            __m256  w0f = _mm256_sub_ps(_mm256_cvtepi32_ps(w0), one);
            __m256  in0 = _mm256_loadu_ps(&inputs_reordered[0*n + idx*8]);
            sum_vec = _mm256_add_ps(sum_vec, _mm256_mul_ps(w0f, in0));

            // w1: contiguous load from group 1
            __m256i w1  = _mm256_and_si256(_mm256_srli_epi32(raw, 2), mask);
            __m256  w1f = _mm256_sub_ps(_mm256_cvtepi32_ps(w1), one);
            __m256  in1 = _mm256_loadu_ps(&inputs_reordered[1*n + idx*8]);
            sum_vec = _mm256_add_ps(sum_vec, _mm256_mul_ps(w1f, in1));

            // w2: contiguous load from group 2
            __m256i w2  = _mm256_and_si256(_mm256_srli_epi32(raw, 4), mask);
            __m256  w2f = _mm256_sub_ps(_mm256_cvtepi32_ps(w2), one);
            __m256  in2 = _mm256_loadu_ps(&inputs_reordered[2*n + idx*8]);
            sum_vec = _mm256_add_ps(sum_vec, _mm256_mul_ps(w2f, in2));

            // w3: contiguous load from group 3
            __m256i w3  = _mm256_and_si256(_mm256_srli_epi32(raw, 6), mask);
            __m256  w3f = _mm256_sub_ps(_mm256_cvtepi32_ps(w3), one);
            __m256  in3 = _mm256_loadu_ps(&inputs_reordered[3*n + idx*8]);
            sum_vec = _mm256_add_ps(sum_vec, _mm256_mul_ps(w3f, in3));
        }

        // collapse 8 lanes into one sum
        float tmp[8];
        _mm256_storeu_ps(tmp, sum_vec);
        for (int k = 0; k < 8; k++) sum += tmp[k];
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    long ns = (end.tv_sec  - start.tv_sec)  * 1000000000
            + (end.tv_nsec - start.tv_nsec);

    printf("dot product  = %f\n", sum);
    printf("total time   = %ld ms\n", ns / 1000000);
    printf("average time = %ld ns\n", ns / RUNS);

    return 0;
}
//compile with clang -O3 -ffast-math -mavx2 main.c -o engine && ./engine GOT DOWN TO 5TOK/S -> 51 NS PER DOT PRODUCT 
    
// "fix my bug"
//     → numbers
//         → multiplied by packed weights  ← WE ARE HERE
//             → output numbers
//                 → next word
//                     → "the bug is on line 3"
    
// "fix my bug"
//     → numbers
//         → multiplied by packed weights  ← WE ARE HERE
//             → output numbers
//                 → next word
//                     → "the bug is on line 3"
// for every weight:
//     multiply weight × input
//     add to sum

// sum = the model's thought
  
//}