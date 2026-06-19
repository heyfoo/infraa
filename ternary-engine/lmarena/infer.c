#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

// ---- tensor ----
typedef struct {
    char   name[256];
    int    rows;
    int    cols;
    int    quantized;
    float  threshold;
    void*  data;
    size_t data_size;
} Tensor;

// ---- model ----
typedef struct {
    Tensor* tensors;
    int     count;
} Model;

// ---- loader ----
Model* load_model(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return NULL; }

    int count;
    fread(&count, sizeof(int), 1, f);
    printf("loading %d tensors...\n", count);

    Model* model   = malloc(sizeof(Model));
    model->tensors = malloc(sizeof(Tensor) * count);
    model->count   = count;

    for (int i = 0; i < count; i++) {
        Tensor* t = &model->tensors[i];

        int name_len;
        fread(&name_len, sizeof(int), 1, f);
        fread(t->name, 1, name_len, f);
        t->name[name_len] = '\0';

        int ndim;
        fread(&ndim, sizeof(int), 1, f);
        int shape[4] = {1,1,1,1};
        for (int d = 0; d < ndim; d++)
            fread(&shape[d], sizeof(int), 1, f);
        t->rows = (ndim >= 2) ? shape[0] : 1;
        t->cols = (ndim >= 2) ? shape[1] : shape[0];

        fread(&t->quantized, sizeof(char), 1, f);

        if (t->quantized) {
            fread(&t->threshold, sizeof(float), 1, f);
            t->data_size = (size_t)t->rows * t->cols / 4;
        } else {
            t->data_size = (size_t)t->rows * t->cols * sizeof(float);
        }

        t->data = malloc(t->data_size);
        fread(t->data, 1, t->data_size, f);
    }

    fclose(f);
    printf("loaded %d tensors.\n", count);
    return model;
}

// ---- find tensor by name ----
Tensor* find_tensor(Model* m, const char* name) {
    for (int i = 0; i < m->count; i++)
        if (strcmp(m->tensors[i].name, name) == 0)
            return &m->tensors[i];
    return NULL;
}

// ---- reorder input for kernel ----
// from: [w0 w1 w2 w3][w0 w1 w2 w3]...
// to:   [w0 w0 w0 ...][w1 w1 w1 ...][w2 ...][w3 ...]
void reorder_input(float* src, float* dst, int cols) {
    int n = cols / 4;
    for (int i = 0; i < n; i++) {
        dst[0*n + i] = src[i*4 + 0];
        dst[1*n + i] = src[i*4 + 1];
        dst[2*n + i] = src[i*4 + 2];
        dst[3*n + i] = src[i*4 + 3];
    }
}
// ---- rms norm ----
// stabilizes values after each matmul
// weight = learned scale (loaded from model)
void rms_norm(float* x, float* weight, float* out, int size) {
    // step 1: compute mean of squares
    float ss = 0.0f;
    for (int i = 0; i < size; i++)
        ss += x[i] * x[i];
    ss /= size;

    // step 2: compute 1/rms (eps prevents divide by zero)
    float rms = 1.0f / sqrtf(ss + 1e-6f);

    // step 3: normalize and scale by learned weight
    for (int i = 0; i < size; i++)
        out[i] = x[i] * rms * weight[i];
}
// ---- ternary matmul kernel ----
void ternary_matmul(
    unsigned char* packed,
    float*         input,    // already reordered
    float*         output,
    int            rows,
    int            cols)
{
    int chunk = cols / 4;
    int n     = chunk / 4;  // elements per slice
    int block = 8;

    for (int row = 0; row < rows; row += block) {
        __m256 acc[8][4];
        for (int r = 0; r < block; r++)
            acc[r][0] = acc[r][1] =
            acc[r][2] = acc[r][3] = _mm256_setzero_ps();

        const __m256i mask = _mm256_set1_epi32(0x03);
        const __m256  one  = _mm256_set1_ps(1.0f);

        for (int i = 0; i < chunk; i += 8) {
            int idx = (i / 8) * 8;

            // load inputs from reordered slices
            __m256 in0 = _mm256_loadu_ps(&input[0*n + idx]);
            __m256 in1 = _mm256_loadu_ps(&input[1*n + idx]);
            __m256 in2 = _mm256_loadu_ps(&input[2*n + idx]);
            __m256 in3 = _mm256_loadu_ps(&input[3*n + idx]);

            for (int r = 0; r < block && (row+r) < rows; r++) {
                __m256i raw = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((__m128i*)&packed[(row+r)*chunk + i]));

                __m256 w0 = _mm256_sub_ps(_mm256_cvtepi32_ps(
                    _mm256_and_si256(raw, mask)), one);
                acc[r][0] = _mm256_fmadd_ps(w0, in0, acc[r][0]);

                __m256 w1 = _mm256_sub_ps(_mm256_cvtepi32_ps(
                    _mm256_and_si256(_mm256_srli_epi32(raw,2), mask)), one);
                acc[r][1] = _mm256_fmadd_ps(w1, in1, acc[r][1]);

                __m256 w2 = _mm256_sub_ps(_mm256_cvtepi32_ps(
                    _mm256_and_si256(_mm256_srli_epi32(raw,4), mask)), one);
                acc[r][2] = _mm256_fmadd_ps(w2, in2, acc[r][2]);

                __m256 w3 = _mm256_sub_ps(_mm256_cvtepi32_ps(
                    _mm256_and_si256(_mm256_srli_epi32(raw,6), mask)), one);
                acc[r][3] = _mm256_fmadd_ps(w3, in3, acc[r][3]);
            }
        }

        for (int r = 0; r < block && (row+r) < rows; r++) {
            __m256 s = _mm256_add_ps(
                _mm256_add_ps(acc[r][0], acc[r][1]),
                _mm256_add_ps(acc[r][2], acc[r][3]));
            float tmp[8];
            _mm256_storeu_ps(tmp, s);
            output[row+r] = tmp[0]+tmp[1]+tmp[2]+tmp[3]
                           +tmp[4]+tmp[5]+tmp[6]+tmp[7];
        }
    }
}

int main() {
    Model* model = load_model("model.bin");
    if (!model) return 1;

    // find tensors we need
    Tensor* gate = find_tensor(model,
        "model.layers.0.mlp.gate_proj.weight");
    Tensor* norm = find_tensor(model,
        "model.layers.0.input_layernorm.weight");

    if (!gate || !norm) {
        printf("tensor not found\n");
        return 1;
    }

    printf("\ngate_proj: [%d x %d]\n", gate->rows, gate->cols);
    printf("layernorm: [1 x %d]\n",    norm->cols);

    int hidden = gate->cols;  // 896

    // create fake input
    float* input     = malloc(hidden * sizeof(float));
    float* normed    = malloc(hidden * sizeof(float));
    float* reordered = malloc(hidden * sizeof(float));
    float* output    = malloc(gate->rows * sizeof(float));

    // fill with test values
    for (int i = 0; i < hidden; i++)
        input[i] = (float)(i % 10) * 0.1f;

    // step 1: rms norm
    rms_norm(input, (float*)norm->data, normed, hidden);

    // step 2: reorder for kernel
    reorder_input(normed, reordered, hidden);

    // step 3: matmul
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    ternary_matmul(
        (unsigned char*)gate->data,
        reordered,
        output,
        gate->rows,
        gate->cols
    );

    clock_gettime(CLOCK_MONOTONIC, &end);
    long ns = (end.tv_sec  - start.tv_sec)  * 1000000000
            + (end.tv_nsec - start.tv_nsec);

    printf("\nafter norm  input[0]:  %f\n", input[0]);
    printf("after norm  normed[0]: %f\n",  normed[0]);
    printf("output[0]:             %f\n",  output[0]);
    printf("output[1]:             %f\n",  output[1]);
    printf("output[2]:             %f\n",  output[2]);
    printf("time:                  %ld ns\n", ns);

    free(input);
    free(normed);
    free(reordered);
    free(output);

    return 0;
}