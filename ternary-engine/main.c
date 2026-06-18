#include <stdio.h>

int main() {

    unsigned char packed[4]= {//"knowledge"
        0b00100100, // 36
        0b10010010, // 146
        0b01001001, // 73
        0b10100110  // 166
    };


    float inputs[16] ={
        2, 3, 4, 1,
        2, 1, 3, 2,
        1, 4, 2, 3,
        2, 1, 4, 2
    };


    float sum = 0;


     for (int i = 0; i < 4; i++) {
        for (int j =0 ; j<4 ;  j++){// NESTED BECAUSE PACKED IS A LIST
            int weight_index = i*4 + j ;// 4 IS BECAUSE OF THE 16 INPUTS
            unsigned char raw = (packed[i]>> (j * 2)) & 0b11;
            int weight = raw - 1;
            sum += weight * inputs[weight_index];
            printf(
  "i=%d j=%d weight_index=%d raw=%u weight=%d input=%.1f product=%.1f sum=%.1f\n",
  i, j, weight_index, raw, weight, inputs[weight_index],
  weight * inputs[weight_index], sum
);

        }
        
    }
    printf("dot product = %f\n", sum);
    return 0;
    // all the above is done with the goal to extract weight value from bits(o=-1,1=0,2=1),
    // a way to do this is that applies across is to -1 reveals weight val (eg. 0-1=-1, 1-1=0 , 2-1=1)

    




    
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
  
}