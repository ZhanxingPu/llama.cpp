#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static ggml_context * context() {
    ggml_init_params params = {};
    params.mem_size = 2*1024*1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    require(ctx != nullptr, "context allocation failed");
    return ctx;
}

static void check_type(ggml_type type) {
    ggml_context * ctx = context();
    require(ggml_get_compute_type(ctx) == GGML_TYPE_F32, "default compute type changed");
    ggml_set_compute_type(ctx, type);
    require(ggml_get_compute_type(ctx) == type, "compute type was not retained");

    const ggml_type activation_type = type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 192);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, activation_type, 64, 3);
    ggml_tensor * product = ggml_mul_mat(ctx, weights, input);
    require(product->type == type, "matmul did not use the compute type");
    require(product->nb[0] == ggml_type_size(type), "matmul element stride is wrong");
    require(product->nb[1] == 192*ggml_type_size(type), "matmul row stride is wrong");
    require(product->data == nullptr && product->buffer == nullptr, "graph construction allocated tensor storage");

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 32);
    ggml_tensor * rows = ggml_get_rows(ctx, table, ids);
    require(rows->type == activation_type, "embedding result type is wrong");
    ggml_tensor * integer_table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, 32);
    require(ggml_get_rows(ctx, integer_table, ids)->type == GGML_TYPE_I32, "integer rows changed type");

    ggml_tensor * q = ggml_new_tensor_4d(ctx, activation_type, 32, 3, 4, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 8, 2, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 8, 2, 1);
    ggml_tensor * attention = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    require(attention->type == activation_type, "attention result type is wrong");
    require(attention->ne[0] == 32 && attention->ne[1] == 4 && attention->ne[2] == 3, "attention result shape changed");

    if (type == GGML_TYPE_F16) {
        ggml_tensor * key = ggml_view_2d(ctx, product, 64, 3, product->nb[1], 64*sizeof(ggml_fp16_t));
        require(key->type == GGML_TYPE_F16 && key->view_offs == 128, "QKV slice has an invalid type or offset");
        ggml_tensor * normalized = ggml_rms_norm(ctx, rows, 1e-5f);
        ggml_tensor * residual = ggml_add(ctx, normalized, rows);
        ggml_tensor * activated = ggml_silu(ctx, residual);
        require(normalized->type == type && residual->type == type && activated->type == type, "activation chain widened");
        require(ggml_cast(ctx, product, GGML_TYPE_F32)->type == GGML_TYPE_F32, "logits boundary cast changed type");
    }

    ggml_tensor * mutable_product = ggml_mul_mat(ctx, weights, input);
    ggml_set_type(mutable_product, GGML_TYPE_F16);
    require(mutable_product->nb[1] == 384, "set_type did not recompute half strides");
    ggml_set_type(mutable_product, GGML_TYPE_F32);
    require(mutable_product->nb[1] == 768, "set_type did not restore float strides");
    ggml_set_compute_type(ctx, GGML_TYPE_F32);
    require(ggml_mul_mat(ctx, weights, input)->type == GGML_TYPE_F32, "compute type reset did not take effect");
    ggml_free(ctx);
}

static void check_cpu_rows(ggml_type type, int width, int count, int threads) {
    ggml_context * ctx = context();
    ggml_set_compute_type(ctx, type);
    const int table_rows = 7;
    const int batch1 = 3;
    const int batch2 = 2;
    ggml_tensor * storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width + 4, table_rows, batch1, batch2);
    ggml_tensor * table = ggml_view_4d(ctx, storage, width, table_rows, batch1, batch2,
                                     storage->nb[1], storage->nb[2], storage->nb[3], 2*sizeof(ggml_fp16_t));
    ggml_tensor * ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, count, batch1, batch2);
    ggml_tensor * rows = ggml_get_rows(ctx, table, ids);
    std::vector<ggml_fp16_t> input(ggml_nelements(storage));
    std::vector<int32_t> indices(ggml_nelements(ids));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = ggml_fp32_to_fp16(float(int(i % 101) - 50)/8.0f);
    }
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = int32_t((5*i + 3) % table_rows);
    }
    // Extra storage makes an over-wide store observable without corrupting the allocator.
    const size_t bytes = ggml_nbytes(rows);
    const uint8_t guard = 0xa5;
    std::vector<uint32_t> output((2*bytes + 128 + 3)/4);
    std::memset(output.data(), guard, output.size()*sizeof(uint32_t));
    storage->data = input.data();
    table->data = reinterpret_cast<char *>(input.data()) + table->view_offs;
    ids->data = indices.data();
    rows->data = reinterpret_cast<uint8_t *>(output.data()) + 64;
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, rows);
    ggml_cplan plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "CPU GET_ROWS failed");
    for (int b2 = 0; b2 < batch2; ++b2) {
        for (int b1 = 0; b1 < batch1; ++b1) {
            for (int r = 0; r < count; ++r) {
                const size_t row = r + count*(b1 + batch1*b2);
                for (int col = 0; col < width; ++col) {
                    const ggml_fp16_t expected = input[2 + col + (width + 4)*(indices[row] + table_rows*(b1 + batch1*b2))];
                    if (type == GGML_TYPE_F16) {
                        require(static_cast<ggml_fp16_t *>(rows->data)[col + width*row] == expected,
                                "CPU F16 GET_ROWS changed selected bits");
                    } else {
                        require(static_cast<float *>(rows->data)[col + width*row] == ggml_fp16_to_fp32(expected),
                                "CPU F32 GET_ROWS conversion changed");
                    }
                }
            }
        }
    }
    const uint8_t * raw = reinterpret_cast<const uint8_t *>(output.data());
    for (size_t i = 0; i < output.size()*sizeof(uint32_t); ++i) {
        if (i < 64 || i >= 64 + bytes) {
            require(raw[i] == guard, "CPU GET_ROWS wrote outside its output");
        }
    }
    ggml_free(ctx);
}

int main() {
    check_type(GGML_TYPE_F32);
    check_type(GGML_TYPE_F16);
    check_type(GGML_TYPE_BF16);
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        check_cpu_rows(type, 13, 5, 1);
        check_cpu_rows(type, 64, 129, 4);
        check_cpu_rows(type, 4096, 512, 4);
    }
    std::puts("compute type graph tests passed");
    return 0;
}
