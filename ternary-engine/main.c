#include <stdio.h>

int main() {
    // store 4 weights: -1, 0, 1, -1
    // encoding: -1=00  0=01  1=10
    unsigned char byte = 0b00100100;
    //                     w3 w2 w1 w0
    //                     -1  1  0 -1

    printf("raw byte: %d\n", byte); // this is the packing 
    // we need to unpack : extract 2 bits at a time will need to use >>?

     for (int i = 0; i < 4; i++) {
        unsigned char raw = (byte >> (i * 2)) & 0b11;
        int weight = raw - 1;
        printf("w%d = %d, in ternary = %d\n", i,raw, weight);
    }

    return 0;
    // all the above is done with the goal to extract weight value from bits(o=-1,1=0,2=1),
    // a way to do this is that applies across is to -1 reveals weight val (eg. 0-1=-1, 1-1=0 , 2-1=1)

    


    return 0;
}