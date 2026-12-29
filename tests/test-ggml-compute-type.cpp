#include "ggml.h"

#include <cstdio>
#include <cstdlib>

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

int main() {
    check_type(GGML_TYPE_F32);
    check_type(GGML_TYPE_F16);
    check_type(GGML_TYPE_BF16);
    std::puts("compute type graph tests passed");
    return 0;
}
