#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// one tensor in memory
typedef struct {
    char     name[256];
    int      rows;
    int      cols;
    int      quantized;    // 1 = ternary packed, 0 = FP32
    float    threshold;    // quantization threshold
    void*    data;         // packed bytes or float array
    size_t   data_size;    // bytes
} Tensor;

// the full model
typedef struct {
    Tensor*  tensors;
    int      count;
} Model;

Model* load_model(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        printf("error: cannot open %s\n", path);
        return NULL;
    }

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    // read tensor count
    int count;
    fread(&count, sizeof(int), 1, f);
    printf("loading %d tensors from %s\n", count, path);

    Model* model = malloc(sizeof(Model));
    model->tensors = malloc(sizeof(Tensor) * count);
    model->count   = count;

    for (int i = 0; i < count; i++) {
        Tensor* t = &model->tensors[i];

        // read name
        int name_len;
        fread(&name_len, sizeof(int), 1, f);
        fread(t->name, 1, name_len, f);
        t->name[name_len] = '\0';

        // read shape
        int ndim;
        fread(&ndim, sizeof(int), 1, f);
        int shape[4] = {1, 1, 1, 1};
        for (int d = 0; d < ndim; d++) {
            fread(&shape[d], sizeof(int), 1, f);
        }
        t->rows = (ndim >= 2) ? shape[0] : 1;
        t->cols = (ndim >= 2) ? shape[1] : shape[0];

        // read quantized flag
        fread(&t->quantized, sizeof(char), 1, f);

        if (t->quantized) {
            // read threshold
            fread(&t->threshold, sizeof(float), 1, f);

            // packed bytes: rows*cols / 4
            t->data_size = (size_t)t->rows * t->cols / 4;
            t->data = malloc(t->data_size);
            fread(t->data, 1, t->data_size, f);
        } else {
            // FP32 data
            int total = t->rows * t->cols;
            t->data_size = total * sizeof(float);
            t->data = malloc(t->data_size);
            fread(t->data, sizeof(float), total, f);
        }
    }

    fclose(f);

    clock_gettime(CLOCK_MONOTONIC, &end);
    long ms = (end.tv_sec  - start.tv_sec)  * 1000
            + (end.tv_nsec - start.tv_nsec) / 1000000;

    // count memory used
    size_t total_bytes = 0;
    for (int i = 0; i < count; i++) {
        total_bytes += model->tensors[i].data_size;
    }

    printf("loaded %d tensors in %ld ms\n", count, ms);
    printf("total RAM: %.1f MB\n", total_bytes / 1024.0 / 1024.0);

    return model;
}

void print_tensor(Tensor* t) {
    printf("%s [%d x %d] %s",
        t->name,
        t->rows,
        t->cols,
        t->quantized ? "TERNARY" : "FP32"
    );
    if (t->quantized) {
        printf(" threshold=%.4f", t->threshold);
    }
    printf("\n");
}

int main() {
    Model* model = load_model("model.bin");
    if (!model) return 1;

    printf("\nfirst 5 tensors:\n");
    for (int i = 0; i < 5; i++) {
        print_tensor(&model->tensors[i]);
    }

    printf("\nlast 5 tensors:\n");
    for (int i = model->count - 5; i < model->count; i++) {
        print_tensor(&model->tensors[i]);
    }

    return 0;
}