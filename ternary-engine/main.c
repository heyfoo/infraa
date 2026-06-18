#include <stdio.h>
#include <time.h>

#define WEIGHTS 1024
#define BYTES   256   // 1024 weights / 4 per byte

int main() {
    // 1024 weights packed into 256 bytes
    unsigned char packed[BYTES];
    float inputs[WEIGHTS];

    // fill with test data
    for (int i = 0; i < BYTES; i++) {
        packed[i] = 0b10010010;  // pattern: 1, 0, -1, 1
    }
    for (int i = 0; i < WEIGHTS; i++) {
        inputs[i] = 1.0f;
    }

    // start timer
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    // dot product
    float sum = 0;
    for (int i = 0; i < BYTES; i++) {
        for (int j = 0; j < 4; j++) {
            unsigned char raw = (packed[i] >> (j * 2)) & 0b11;
            int weight = raw - 1;
            sum += weight * inputs[i * 4 + j];
        }
    }

    // stop timer
    clock_gettime(CLOCK_MONOTONIC, &end);
    long ns = (end.tv_sec - start.tv_sec) * 1000000000
            + (end.tv_nsec - start.tv_nsec);

    printf("dot product = %f\n", sum);
    printf("time = %ld nanoseconds\n", ns);

    return 0;
}

    




    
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