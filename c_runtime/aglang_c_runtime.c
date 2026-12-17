#include "aglang_c_runtime.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AG_STACK_LIMIT 4096
#define AG_LOCAL_LIMIT AG_RUNTIME_LOCAL_SLOT_LIMIT
#define AG_STEP_LIMIT AG_RUNTIME_FUEL_LIMIT
#define AG_WORK_LIMIT AG_RUNTIME_ALLOCATION_WORK_LIMIT
#define AG_SINGLE_ALLOC_LIMIT AG_RUNTIME_SINGLE_ALLOCATION_LIMIT
#define AG_CALL_LIMIT AG_RUNTIME_CALL_DEPTH_LIMIT
#define AG_REGION_LIMIT 65535
#define AG_POINTER_PART_MASK UINT64_C(0xffffff)
#define AG_HEAP_LIMIT AG_RUNTIME_DEFAULT_MEMORY_LIMIT

static int64_t bits_to_i64(uint64_t bits) {
    int64_t value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static double bits_to_double(int64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int64_t double_to_bits(double value) {
    int64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

typedef struct AgRegion {
    int64_t *data;
    size_t size;
    uint64_t owner_frame;
    size_t owner_local;
    size_t data_offset;
    size_t parent_index;
    size_t parent_offset;
    uint32_t parent_generation;
    uint32_t generation;
    int alive;
    int heap;
} AgRegion;

typedef struct AgState {
    const AgFunction *functions;
    size_t function_count;
    size_t steps;
    size_t allocation_work;
    size_t heap_units;
    size_t heap_limit;
    uint64_t next_frame;
    AgRegion *regions;
    char *error;
    size_t error_capacity;
    uint32_t current_line;
} AgState;

struct AgVM {
    AgState state;
    size_t memory_limit;
};

static int fail(AgState *state, const char *message) {
    if (state->error != NULL && state->error_capacity != 0) {
        if (state->current_line != 0)
            (void)snprintf(state->error, state->error_capacity, "line %u: %s",
                           state->current_line, message);
        else
            (void)snprintf(state->error, state->error_capacity, "%s", message);
    }
    return 1;
}

static int append_context(AgState *state, const char *name) {
    size_t used;
    if (state->error == NULL || state->error_capacity == 0) return 1;
    used = strlen(state->error);
    if (used < state->error_capacity - 1)
        (void)snprintf(state->error + used, state->error_capacity - used,
                       "\n  in %s()", name != NULL ? name : "<anonymous>");
    return 1;
}

static int add_line_to_existing_error(AgState *state) {
    char message[512];
    if (state->error == NULL || state->error_capacity == 0 || state->current_line == 0)
        return 1;
    if (strncmp(state->error, "line ", 5) == 0) return 1;
    (void)snprintf(message, sizeof(message), "line %u: %s", state->current_line,
                   state->error);
    (void)snprintf(state->error, state->error_capacity, "%s", message);
    return 1;
}

static int64_t pointer_token(size_t region_index, uint32_t generation, size_t offset) {
    uint64_t bits = ((uint64_t)(region_index + 1) << 48) |
                    ((uint64_t)generation << 24) | (uint64_t)offset;
    return bits_to_i64(bits);
}

static int decode_pointer(AgState *state, int64_t token, AgRegion **region,
                          size_t *region_index, size_t *offset, int allow_dead) {
    const uint64_t bits = (uint64_t)token;
    const uint64_t encoded_index = bits >> 48;
    const uint32_t generation = (uint32_t)((bits >> 24) & AG_POINTER_PART_MASK);
    const size_t position = (size_t)(bits & AG_POINTER_PART_MASK);
    AgRegion *entry;
    if (token == 0 || encoded_index == 0 || encoded_index > AG_REGION_LIMIT)
        return fail(state, token == 0 ? "null pointer dereference" : "invalid pointer");
    entry = &state->regions[encoded_index - 1];
    if (entry->generation != generation)
        return fail(state, "dangling pointer dereference");
    if (!entry->alive) return fail(state, allow_dead ? "double free" : "dangling pointer dereference");
    {
        size_t parent_index = entry->parent_index;
        uint32_t parent_generation = entry->parent_generation;
        while (parent_index != SIZE_MAX) {
            AgRegion *parent;
            if (parent_index >= AG_REGION_LIMIT) return fail(state, "invalid pointer region");
            parent = &state->regions[parent_index];
            if (!parent->alive || parent->generation != parent_generation)
                return fail(state, "dangling pointer dereference");
            parent_index = parent->parent_index;
            parent_generation = parent->parent_generation;
        }
    }
    if (position > entry->size) return fail(state, "pointer out of bounds");
    *region = entry;
    if (region_index != NULL) *region_index = (size_t)(encoded_index - 1);
    if (offset != NULL) *offset = position;
    return 0;
}

static int create_region(AgState *state, int64_t *data, size_t size,
                         uint64_t owner_frame, size_t owner_local,
                         size_t data_offset, int heap, int64_t *token) {
    size_t i;
    if (size > AG_POINTER_PART_MASK) return fail(state, "allocation too large");
    if (!heap) {
        for (i = 0; i < AG_REGION_LIMIT; ++i) {
            AgRegion *entry = &state->regions[i];
            if (entry->alive && !entry->heap && entry->owner_frame == owner_frame &&
                entry->owner_local == owner_local && entry->data_offset == data_offset &&
                entry->size == size) {
                *token = pointer_token(i, entry->generation, 0);
                return 0;
            }
        }
    }
    for (i = 0; i < AG_REGION_LIMIT; ++i) {
        AgRegion *entry = &state->regions[i];
        if (!entry->alive) {
            uint32_t generation = (entry->generation + 1u) & (uint32_t)AG_POINTER_PART_MASK;
            if (generation == 0) generation = 1;
            entry->generation = generation;
            entry->data = data;
            entry->size = size;
            entry->owner_frame = owner_frame;
            entry->owner_local = owner_local;
            entry->data_offset = data_offset;
            entry->parent_index = SIZE_MAX;
            entry->parent_offset = 0;
            entry->parent_generation = 0;
            entry->alive = 1;
            entry->heap = heap;
            *token = pointer_token(i, generation, 0);
            return 0;
        }
    }
    return fail(state, "pointer region limit exceeded");
}

static int create_view(AgState *state, int64_t parent_token, size_t field_offset,
                       size_t field_size, int64_t *token) {
    AgRegion *parent;
    size_t parent_index, current_offset, i, absolute_offset;
    if (decode_pointer(state, parent_token, &parent, &parent_index, &current_offset, 0)) return 1;
    if (current_offset > parent->size || field_offset > parent->size - current_offset ||
        field_size == 0 || field_size > parent->size - current_offset - field_offset)
        return fail(state, "pointer field out of bounds");
    absolute_offset = current_offset + field_offset;
    for (i = 0; i < AG_REGION_LIMIT; ++i) {
        AgRegion *entry = &state->regions[i];
        if (entry->alive && entry->parent_index == parent_index &&
            entry->parent_generation == parent->generation &&
            entry->parent_offset == absolute_offset && entry->size == field_size) {
            *token = pointer_token(i, entry->generation, 0);
            return 0;
        }
    }
    for (i = 0; i < AG_REGION_LIMIT; ++i) {
        AgRegion *entry = &state->regions[i];
        if (!entry->alive) {
            uint32_t generation = (entry->generation + 1u) & (uint32_t)AG_POINTER_PART_MASK;
            if (generation == 0) generation = 1;
            entry->generation = generation;
            entry->data = parent->data + absolute_offset;
            entry->size = field_size;
            entry->owner_frame = parent->owner_frame;
            entry->owner_local = parent->owner_local;
            entry->data_offset = parent->data_offset + absolute_offset;
            entry->parent_index = parent_index;
            entry->parent_offset = absolute_offset;
            entry->parent_generation = parent->generation;
            entry->alive = 1;
            entry->heap = 0;
            *token = pointer_token(i, generation, 0);
            return 0;
        }
    }
    return fail(state, "pointer region limit exceeded");
}

static void invalidate_region_children(AgState *state, size_t parent_index,
                                       uint32_t parent_generation) {
    int changed;
    do {
        size_t i;
        changed = 0;
        for (i = 0; i < AG_REGION_LIMIT; ++i) {
            AgRegion *entry = &state->regions[i];
            if (entry->alive && entry->parent_index == parent_index &&
                entry->parent_generation == parent_generation) {
                entry->alive = 0;
                invalidate_region_children(state, i, entry->generation);
                changed = 1;
            }
        }
    } while (changed);
}

static void invalidate_frame_regions(AgState *state, uint64_t frame) {
    size_t i;
    for (i = 0; i < AG_REGION_LIMIT; ++i) {
        AgRegion *entry = &state->regions[i];
        if (entry->alive && !entry->heap && entry->owner_frame == frame) entry->alive = 0;
    }
}

static void invalidate_local_regions(AgState *state, uint64_t frame, size_t local) {
    size_t i;
    for (i = 0; i < AG_REGION_LIMIT; ++i) {
        AgRegion *entry = &state->regions[i];
        if (entry->alive && !entry->heap && entry->owner_frame == frame &&
            entry->owner_local == local) entry->alive = 0;
    }
}

static int compare_pointers(AgState *state, int opcode, int64_t left, int64_t right,
                            int64_t *result) {
    AgRegion *a, *b;
    size_t ai, bi, ao, bo;
    if (left == 0 || right == 0) {
        if (opcode != AG_EQ_I64 && opcode != AG_NE_I64)
            return fail(state, "relational comparison with null pointer");
        *result = opcode == AG_EQ_I64 ? left == right : left != right;
        return 0;
    }
    if (decode_pointer(state, left, &a, &ai, &ao, 0) ||
        decode_pointer(state, right, &b, &bi, &bo, 0)) return 1;
    if (opcode == AG_EQ_I64 || opcode == AG_NE_I64) {
        const int equal = ai == bi && a->generation == b->generation && ao == bo;
        *result = opcode == AG_EQ_I64 ? equal : !equal;
        return 0;
    }
    if (ai != bi || a->generation != b->generation)
        return fail(state, "pointer operands must refer to the same array");
    if (opcode == AG_LT_I64) *result = ao < bo;
    else if (opcode == AG_LE_I64) *result = ao <= bo;
    else if (opcode == AG_GT_I64) *result = ao > bo;
    else if (opcode == AG_GE_I64) *result = ao >= bo;
    else return fail(state, "invalid pointer comparison");
    return 0;
}

static int execute_function(AgState *state, size_t function_id,
                            const int64_t *args, size_t arg_count,
                            size_t call_depth, int64_t *result) {
    const AgFunction *function;
    int64_t *stack = NULL, *locals = NULL;
    size_t depth = 0, pc = 0;
    const uint64_t frame = ++state->next_frame;

    if (function_id >= state->function_count) return fail(state, "invalid function ID");
    if (call_depth >= AG_CALL_LIMIT) return fail(state, "resource limit exceeded: maximum call depth (64)");
    function = &state->functions[function_id];
    if (arg_count != function->parameter_count) return fail(state, "argument count mismatch");
    if (function->local_count > AG_LOCAL_LIMIT || arg_count > function->local_count)
        return fail(state, "local limit exceeded");
    if (function->host_callback != NULL) {
        int status = function->host_callback(args, arg_count, result,
                                             state->error, state->error_capacity);
        if (status) add_line_to_existing_error(state);
        return status;
    }
    stack = (int64_t *)malloc(AG_STACK_LIMIT * sizeof(*stack));
    locals = (int64_t *)calloc(function->local_count != 0 ? function->local_count : 1, sizeof(*locals));
    if (stack == NULL || locals == NULL) {
        free(stack); free(locals);
        return fail(state, "execution memory allocation failed");
    }
#define AG_EXEC_RETURN(value) do { int ag_status = (value); if (ag_status) append_context(state, function->name); free(stack); free(locals); return ag_status; } while (0)
    for (pc = 0; pc < arg_count; ++pc) locals[pc] = args[pc];
    pc = 0;

    while (pc < function->count) {
        const AgInstruction ins = function->code[pc++];
        int64_t left, right, value;
        state->current_line = ins.line;
        switch (ins.opcode) {
            case AG_FUEL:
                if (ins.operand <= 0 || (uint64_t)ins.operand > AG_STEP_LIMIT - state->steps)
                    AG_EXEC_RETURN(fail(state, "execution limit exceeded"));
                state->steps += (size_t)ins.operand;
                break;
            case AG_ALLOCATION_WORK:
                if (ins.operand <= 0 || (uint64_t)ins.operand > AG_SINGLE_ALLOC_LIMIT ||
                    (uint64_t)ins.operand > AG_WORK_LIMIT - state->allocation_work)
                    AG_EXEC_RETURN(fail(state, "resource limit exceeded: allocation work"));
                state->allocation_work += (size_t)ins.operand;
                break;
            case AG_PUSH_I64:
                if (depth == AG_STACK_LIMIT) AG_EXEC_RETURN(fail(state, "stack limit exceeded"));
                stack[depth++] = ins.operand;
                break;
            case AG_LOAD_LOCAL:
                if (ins.operand < 0 || (uint64_t)ins.operand >= function->local_count)
                    AG_EXEC_RETURN(fail(state, "invalid local slot"));
                if (depth == AG_STACK_LIMIT) AG_EXEC_RETURN(fail(state, "stack limit exceeded"));
                stack[depth++] = locals[ins.operand];
                break;
            case AG_STORE_LOCAL:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                if (ins.operand < 0 || (uint64_t)ins.operand >= function->local_count)
                    AG_EXEC_RETURN(fail(state, "invalid local slot"));
                locals[ins.operand] = stack[depth - 1];
                break;
            case AG_ZERO_LOCAL:
                if (ins.operand < 0 || (uint64_t)ins.operand >= function->local_count)
                    AG_EXEC_RETURN(fail(state, "invalid local slot"));
                locals[ins.operand] = 0;
                break;
            case AG_POP:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                --depth;
                break;
            case AG_DUP:
                if (depth < 1 || depth == AG_STACK_LIMIT) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                stack[depth] = stack[depth - 1]; ++depth;
                break;
            case AG_CHECK_ARRAY_INDEX:
                if (depth < 1 || ins.operand < 1 || ins.operand > 4096)
                    AG_EXEC_RETURN(fail(state, "invalid array index bytecode"));
                if (stack[depth - 1] < 0 || stack[depth - 1] >= ins.operand)
                    AG_EXEC_RETURN(fail(state, "array index out of range"));
                break;
            case AG_ARRAY_LOAD:
            case AG_ARRAY_STORE: {
                const size_t base = (size_t)((uint64_t)ins.operand >> 32);
                const size_t length = (size_t)((uint64_t)ins.operand & UINT32_MAX);
                int64_t index, stored = 0;
                if (length == 0 || base > function->local_count ||
                    length > function->local_count - base)
                    AG_EXEC_RETURN(fail(state, "invalid array bytecode"));
                if (depth < (ins.opcode == AG_ARRAY_STORE ? 2u : 1u))
                    AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                if (ins.opcode == AG_ARRAY_STORE) stored = stack[--depth];
                index = stack[--depth];
                if (index < 0 || (uint64_t)index >= length)
                    AG_EXEC_RETURN(fail(state, "array index out of range"));
                if (ins.opcode == AG_ARRAY_LOAD) {
                    stack[depth++] = locals[base + (size_t)index];
                } else {
                    locals[base + (size_t)index] = stored;
                    stack[depth++] = stored;
                }
                break;
            }
            case AG_LOCAL_ADDR: {
                const size_t owner = (size_t)((uint64_t)ins.operand & 0x3fffu);
                const size_t data_offset = (size_t)(((uint64_t)ins.operand >> 14) & 0x3fffu);
                const size_t length = (size_t)(((uint64_t)ins.operand >> 28) & 0x3fffu);
                int64_t token;
                if (depth == AG_STACK_LIMIT || length == 0 || owner >= function->local_count ||
                    data_offset > function->local_count - owner ||
                    length > function->local_count - owner - data_offset)
                    AG_EXEC_RETURN(fail(state, "invalid local address bytecode"));
                if (create_region(state, &locals[owner + data_offset], length, frame,
                                  owner, data_offset, 0, &token)) AG_EXEC_RETURN(1);
                stack[depth++] = token;
                break;
            }
            case AG_LOCAL_INDEX_ADDR: {
                const size_t base = (size_t)((uint64_t)ins.operand >> 32);
                const size_t length = (size_t)((uint64_t)ins.operand & UINT32_MAX);
                int64_t index, token;
                AgRegion *region;
                size_t region_index, offset;
                if (depth < 1 || base >= function->local_count || length == 0 ||
                    length > function->local_count - base)
                    AG_EXEC_RETURN(fail(state, "invalid local array address bytecode"));
                index = stack[--depth];
                if (index < 0 || (uint64_t)index >= length)
                    AG_EXEC_RETURN(fail(state, "array index out of range"));
                if (create_region(state, &locals[base], length, frame, base, 0, 0, &token) ||
                    decode_pointer(state, token, &region, &region_index, &offset, 0)) AG_EXEC_RETURN(1);
                stack[depth++] = pointer_token(region_index, region->generation, (size_t)index);
                break;
            }
            case AG_DEREF_LOAD: {
                AgRegion *region;
                size_t offset;
                if (depth < 1 || decode_pointer(state, stack[depth - 1], &region, NULL, &offset, 0)) AG_EXEC_RETURN(1);
                if (offset == region->size) AG_EXEC_RETURN(fail(state, "pointer index out of range"));
                stack[depth - 1] = region->data[offset];
                break;
            }
            case AG_DEREF_STORE: {
                AgRegion *region;
                size_t offset, pointer_position;
                const int mode = (int)ins.operand;
                if (mode < 0 || mode > 2 || depth < (mode == 0 ? 2u : 3u))
                    AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                pointer_position = mode == 0 ? depth - 2 : depth - 3;
                if (decode_pointer(state, stack[pointer_position], &region, NULL, &offset, 0)) AG_EXEC_RETURN(1);
                if (offset == region->size) AG_EXEC_RETURN(fail(state, "pointer index out of range"));
                region->data[offset] = stack[depth - 1];
                if (mode == 0) {
                    stack[depth - 2] = stack[depth - 1];
                    --depth;
                } else {
                    stack[pointer_position] = mode == 1 ? stack[depth - 2] : stack[depth - 1];
                    depth -= 2;
                }
                break;
            }
            case AG_ALLOC: {
                const size_t length = (size_t)ins.operand;
                int64_t *data, token;
                if (depth == AG_STACK_LIMIT || ins.operand <= 0 ||
                    length > AG_SINGLE_ALLOC_LIMIT ||
                    length > AG_WORK_LIMIT - state->allocation_work)
                    AG_EXEC_RETURN(fail(state, "resource limit exceeded: allocation work"));
                if (length > state->heap_limit - state->heap_units)
                    AG_EXEC_RETURN(fail(state, "VM memory limit exceeded"));
                data = (int64_t *)calloc(length, sizeof(int64_t));
                if (data == NULL) AG_EXEC_RETURN(fail(state, "allocation failed"));
                if (create_region(state, data, length, 0, 0, 0, 1, &token)) { free(data); AG_EXEC_RETURN(1); }
                state->heap_units += length;
                state->allocation_work += length;
                stack[depth++] = token;
                break;
            }
            case AG_FREE: {
                AgRegion *region;
                size_t offset;
                int64_t pointer;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                pointer = stack[depth - 1];
                if (pointer != 0) {
                    if (decode_pointer(state, pointer, &region, NULL, &offset, 1)) AG_EXEC_RETURN(1);
                    if (region->heap != 1 || offset != 0)
                        AG_EXEC_RETURN(fail(state, "free requires an AgLang heap base pointer"));
                    {
                        size_t region_index = (size_t)(((uint64_t)pointer >> 48) - 1);
                        invalidate_region_children(state, region_index, region->generation);
                    }
                    free(region->data);
                    state->heap_units -= region->size;
                    region->data = NULL;
                    region->alive = 0;
                }
                stack[depth - 1] = 0;
                break;
            }
            case AG_PTR_OFFSET: {
                const int mode = (int)(ins.operand & 3);
                const size_t stride = (size_t)((uint64_t)ins.operand >> 2);
                int64_t pointer, index;
                AgRegion *region;
                size_t region_index, offset;
                int64_t delta;
                if (depth < 2 || stride == 0 || stride > INT64_MAX / 2)
                    AG_EXEC_RETURN(fail(state, "invalid pointer arithmetic bytecode"));
                if (mode == 2) { index = stack[depth - 2]; pointer = stack[depth - 1]; }
                else { pointer = stack[depth - 2]; index = stack[depth - 1]; }
                if (decode_pointer(state, pointer, &region, &region_index, &offset, 0)) AG_EXEC_RETURN(1);
                if (index > INT64_MAX / (int64_t)stride || index < INT64_MIN / (int64_t)stride)
                    AG_EXEC_RETURN(fail(state, "pointer out of bounds"));
                delta = index * (int64_t)stride;
                if (mode == 1) {
                    if (delta == INT64_MIN) AG_EXEC_RETURN(fail(state, "pointer out of bounds"));
                    delta = -delta;
                }
                if ((delta < 0 && ((uint64_t)(-(delta + 1)) + 1u) > offset) ||
                    (delta > 0 && (uint64_t)delta > region->size - offset))
                    AG_EXEC_RETURN(fail(state, "pointer out of bounds"));
                offset = delta < 0 ? offset - (size_t)((uint64_t)(-(delta + 1)) + 1u) : offset + (size_t)delta;
                stack[depth - 2] = pointer_token(region_index, region->generation, offset);
                --depth;
                break;
            }
            case AG_PTR_DIFF: {
                AgRegion *left_region, *right_region;
                size_t left_id, right_id, left_offset, right_offset;
                const size_t stride = (size_t)ins.operand;
                int64_t distance;
                if (depth < 2 || stride == 0 ||
                    decode_pointer(state, stack[depth - 2], &left_region, &left_id, &left_offset, 0) ||
                    decode_pointer(state, stack[depth - 1], &right_region, &right_id, &right_offset, 0)) AG_EXEC_RETURN(1);
                if (left_id != right_id || left_region->generation != right_region->generation)
                    AG_EXEC_RETURN(fail(state, "pointer operands must refer to the same array"));
                distance = left_offset >= right_offset ? (int64_t)(left_offset - right_offset) : -(int64_t)(right_offset - left_offset);
                if (distance % (int64_t)stride != 0) AG_EXEC_RETURN(fail(state, "invalid pointer difference"));
                stack[depth - 2] = distance / (int64_t)stride;
                --depth;
                break;
            }
            case AG_PTR_COMPARE: {
                int64_t comparison;
                if (depth < 2 || compare_pointers(state, (int)ins.operand,
                                                   stack[depth - 2], stack[depth - 1], &comparison)) AG_EXEC_RETURN(1);
                stack[depth - 2] = comparison;
                --depth;
                break;
            }
            case AG_PTR_VIEW: {
                const size_t field_offset = (size_t)((uint64_t)ins.operand >> 32);
                const size_t field_size = (size_t)((uint64_t)ins.operand & UINT32_MAX);
                int64_t token;
                if (depth < 1 || create_view(state, stack[depth - 1], field_offset, field_size, &token)) AG_EXEC_RETURN(1);
                stack[depth - 1] = token;
                break;
            }
            case AG_SCOPE_END_LOCAL:
                if (ins.operand < 0 || (uint64_t)ins.operand >= function->local_count)
                    AG_EXEC_RETURN(fail(state, "invalid local scope bytecode"));
                invalidate_local_regions(state, frame, (size_t)ins.operand);
                break;
            case AG_CHECK_SIGNED_FROM_UNSIGNED: {
                uint64_t maximum;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                if (ins.operand < 2 || ins.operand > 64) AG_EXEC_RETURN(fail(state, "invalid integer width"));
                maximum = (UINT64_C(1) << (ins.operand - 1)) - 1;
                if ((uint64_t)stack[depth - 1] > maximum)
                    AG_EXEC_RETURN(fail(state, "integer overflow"));
                break;
            }
            case AG_CHECK_SIGNED: {
                int64_t minimum, maximum;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                if (ins.operand < 2 || ins.operand > 64) AG_EXEC_RETURN(fail(state, "invalid integer width"));
                if (ins.operand == 64) break;
                minimum = -(INT64_C(1) << (ins.operand - 1));
                maximum = (INT64_C(1) << (ins.operand - 1)) - 1;
                if (stack[depth - 1] < minimum || stack[depth - 1] > maximum)
                    AG_EXEC_RETURN(fail(state, "integer overflow"));
                break;
            }
            case AG_CONVERT_UNSIGNED: {
                uint64_t mask;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                if (ins.operand < 1 || ins.operand > 64) AG_EXEC_RETURN(fail(state, "invalid integer width"));
                mask = ins.operand == 64 ? UINT64_MAX : (UINT64_C(1) << ins.operand) - 1;
                stack[depth - 1] = bits_to_i64((uint64_t)stack[depth - 1] & mask);
                break;
            }
            case AG_CONVERT_REAL: {
                const unsigned source = (unsigned)(ins.operand / 100);
                const unsigned target = (unsigned)(ins.operand % 100);
                double number;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                switch (source) {
                    case 1: case 2: case 3: case 4: case 5:
                        number = (double)stack[depth - 1]; break;
                    case 6: case 7: case 8: case 9: case 10: case 11:
                        number = (double)(uint64_t)stack[depth - 1]; break;
                    case 12: number = stack[depth - 1] != 0; break;
                    case 13: case 14: number = bits_to_double(stack[depth - 1]); break;
                    default: AG_EXEC_RETURN(fail(state, "invalid numeric conversion source"));
                }
                if (target == 13) {
                    if (fabs(number) > FLT_MAX) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                    number = (double)(float)number;
                } else if (target != 14) AG_EXEC_RETURN(fail(state, "invalid real conversion target"));
                if (!isfinite(number)) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                stack[depth - 1] = double_to_bits(number);
                break;
            }
            case AG_CHECK_BOOL:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                stack[depth - 1] = stack[depth - 1] != 0;
                break;
            case AG_REAL_TO_BOOL:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                stack[depth - 1] = bits_to_double(stack[depth - 1]) != 0.0;
                break;
            case AG_CONVERT_REAL_TO_INT: {
                const unsigned target = (unsigned)ins.operand;
                const unsigned width = target <= 5 ?
                    (target == 1 ? 8 : target == 2 ? 16 : target == 3 ? 32 : 64) :
                    (target == 6 || target == 7 ? 8 : target == 8 ? 16 : target == 9 ? 32 : 64);
                double number, truncated;
                if (depth < 1 || target < 1 || target > 11)
                    AG_EXEC_RETURN(fail(state, "invalid real-to-integer conversion"));
                number = bits_to_double(stack[depth - 1]);
                if (!isfinite(number)) AG_EXEC_RETURN(fail(state, "non-finite floating-point value"));
                truncated = trunc(number);
                if (target <= 5) {
                    if (truncated < -0x1p63 || truncated >= 0x1p63)
                        AG_EXEC_RETURN(fail(state, "integer overflow"));
                    stack[depth - 1] = (int64_t)truncated;
                } else {
                    const double modulus = ldexp(1.0, (int)width);
                    double remainder = fmod(truncated, modulus);
                    uint64_t bits;
                    if (remainder < 0.0)
                        bits = UINT64_C(0) - (uint64_t)(-remainder);
                    else
                        bits = (uint64_t)remainder;
                    if (width < 64) bits &= (UINT64_C(1) << width) - 1;
                    stack[depth - 1] = bits_to_i64(bits);
                }
                break;
            }
            case AG_BOOL_NOT:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                stack[depth - 1] = !stack[depth - 1];
                break;
            case AG_NEG_I64:
            case AG_BITNOT_I64:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                value = stack[depth - 1];
                if (ins.operand == 400 || ins.operand == 500) {
                    double real_value;
                    if (ins.opcode != AG_NEG_I64) AG_EXEC_RETURN(fail(state, "unsupported real unary opcode"));
                    real_value = -bits_to_double(value);
                    if (ins.operand == 400) {
                        if (fabs(real_value) > FLT_MAX) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                        real_value = (double)(float)real_value;
                    }
                    if (!isfinite(real_value)) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                    stack[depth - 1] = double_to_bits(real_value);
                } else if (ins.operand >= 100 && ins.operand < 200) {
                    const unsigned width = (unsigned)(ins.operand - 100);
                    const uint64_t mask = width == 64 ? UINT64_MAX : (UINT64_C(1) << width) - 1;
                    uint64_t uvalue = (uint64_t)value;
                    if (width < 1 || width > 64) AG_EXEC_RETURN(fail(state, "invalid integer width"));
                    uvalue = ins.opcode == AG_NEG_I64 ? (UINT64_C(0) - uvalue) : ~uvalue;
                    stack[depth - 1] = bits_to_i64(uvalue & mask);
                } else if (ins.opcode == AG_NEG_I64) {
                    if (value == INT64_MIN) AG_EXEC_RETURN(fail(state, "integer overflow"));
                    stack[depth - 1] = -value;
                } else stack[depth - 1] = ~value;
                break;
            case AG_JUMP:
                if (ins.operand < 0 || (uint64_t)ins.operand > function->count)
                    AG_EXEC_RETURN(fail(state, "invalid jump target"));
                pc = (size_t)ins.operand;
                break;
            case AG_JUMP_IF_FALSE:
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                value = stack[--depth];
                if (!value) {
                    if (ins.operand < 0 || (uint64_t)ins.operand > function->count)
                        AG_EXEC_RETURN(fail(state, "invalid jump target"));
                    pc = (size_t)ins.operand;
                }
                break;
            case AG_CALL: {
                size_t call_id, call_arg_count, call_return_count, arg_base;
                if (ins.operand < 0 || (uint64_t)ins.operand >= state->function_count)
                    AG_EXEC_RETURN(fail(state, "invalid function ID"));
                call_id = (size_t)ins.operand;
                call_arg_count = state->functions[call_id].parameter_count;
                call_return_count = state->functions[call_id].return_count;
                if (call_arg_count > depth || call_return_count == 0 ||
                    call_return_count > AG_STACK_LIMIT)
                    AG_EXEC_RETURN(fail(state, "invalid call stack"));
                arg_base = depth - call_arg_count;
                if (call_return_count > AG_STACK_LIMIT - arg_base)
                    AG_EXEC_RETURN(fail(state, "stack limit exceeded"));
                if (execute_function(state, call_id, &stack[arg_base], call_arg_count,
                                     call_depth + 1, &stack[arg_base]))
                    AG_EXEC_RETURN(1);
                depth = arg_base + call_return_count;
                break;
            }
            case AG_RETURN:
                if (depth != function->return_count || depth == 0)
                    AG_EXEC_RETURN(fail(state, "invalid return stack"));
                memcpy(result, stack, depth * sizeof(*result));
                invalidate_frame_regions(state, frame);
                AG_EXEC_RETURN(0);
            case AG_STACK_EXTRACT: {
                const size_t count = (size_t)((uint64_t)ins.operand >> 32);
                const size_t index = (size_t)((uint64_t)ins.operand & UINT32_MAX);
                size_t base;
                int64_t selected;
                if (count == 0 || count > depth || index >= count)
                    AG_EXEC_RETURN(fail(state, "invalid aggregate stack extraction"));
                base = depth - count;
                selected = stack[base + index];
                stack[base] = selected;
                depth = base + 1;
                break;
            }
            case AG_DEREF_BLOCK_LOAD: {
                AgRegion *region;
                size_t offset, count, i;
                if (depth < 1) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                count = (size_t)ins.operand;
                if (count == 0 || count > AG_STACK_LIMIT - (depth - 1))
                    AG_EXEC_RETURN(fail(state, "stack limit exceeded"));
                if (decode_pointer(state, stack[depth - 1], &region, NULL, &offset, 0)) AG_EXEC_RETURN(1);
                if (offset > region->size || count > region->size - offset)
                    AG_EXEC_RETURN(fail(state, "pointer index out of range"));
                --depth;
                for (i = 0; i < count; ++i) stack[depth++] = region->data[offset + i];
                break;
            }
            case AG_DEREF_BLOCK_STORE: {
                AgRegion *region;
                size_t offset, count, base, i;
                if (ins.operand <= 0 || depth < (size_t)ins.operand + 1)
                    AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                count = (size_t)ins.operand;
                base = depth - count - 1;
                if (decode_pointer(state, stack[base], &region, NULL, &offset, 0)) AG_EXEC_RETURN(1);
                if (offset > region->size || count > region->size - offset)
                    AG_EXEC_RETURN(fail(state, "pointer index out of range"));
                for (i = 0; i < count; ++i) region->data[offset + i] = stack[base + 1 + i];
                depth = base;
                break;
            }
            default:
                if (depth < 2) AG_EXEC_RETURN(fail(state, "invalid bytecode stack"));
                right = stack[--depth]; left = stack[depth - 1];
                if (ins.operand == 400 || ins.operand == 500) {
                    const int single = ins.operand == 400;
                    double a = bits_to_double(left), b = bits_to_double(right), real_result;
                    switch (ins.opcode) {
                        case AG_ADD_I64: real_result = a + b; break;
                        case AG_SUB_I64: real_result = a - b; break;
                        case AG_MUL_I64: real_result = a * b; break;
                        case AG_DIV_I64:
                            if (b == 0.0) AG_EXEC_RETURN(fail(state, "division by zero"));
                            real_result = a / b; break;
                        case AG_EQ_I64: value = a == b; goto real_comparison;
                        case AG_NE_I64: value = a != b; goto real_comparison;
                        case AG_LT_I64: value = a < b; goto real_comparison;
                        case AG_LE_I64: value = a <= b; goto real_comparison;
                        case AG_GT_I64: value = a > b; goto real_comparison;
                        case AG_GE_I64: value = a >= b; goto real_comparison;
                        default: AG_EXEC_RETURN(fail(state, "unsupported real opcode"));
                    }
                    if (single) {
                        if (fabs(real_result) > FLT_MAX) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                        real_result = (double)(float)real_result;
                    }
                    if (!isfinite(real_result)) AG_EXEC_RETURN(fail(state, "floating-point overflow"));
                    stack[depth - 1] = double_to_bits(real_result);
                    break;
                real_comparison:
                    stack[depth - 1] = value;
                    break;
                }
                if (ins.operand >= 100 && ins.operand < 200) {
                    const unsigned width = (unsigned)(ins.operand - 100);
                    const uint64_t a = (uint64_t)left, b = (uint64_t)right;
                    uint64_t mask, uvalue;
                    if (width < 1 || width > 64) AG_EXEC_RETURN(fail(state, "invalid integer width"));
                    mask = width == 64 ? UINT64_MAX : (UINT64_C(1) << width) - 1;
                    switch (ins.opcode) {
                        case AG_ADD_I64: uvalue = (a + b) & mask; break;
                        case AG_SUB_I64: uvalue = (a - b) & mask; break;
                        case AG_MUL_I64: uvalue = (a * b) & mask; break;
                        case AG_DIV_I64:
                            if (b == 0) AG_EXEC_RETURN(fail(state, "division by zero"));
                            uvalue = a / b; break;
                        case AG_MOD_I64:
                            if (b == 0) AG_EXEC_RETURN(fail(state, "division by zero"));
                            uvalue = a % b; break;
                        case AG_BITAND_I64: uvalue = a & b; break;
                        case AG_BITOR_I64: uvalue = a | b; break;
                        case AG_BITXOR_I64: uvalue = a ^ b; break;
                        case AG_SHL_I64:
                            if (b >= width) AG_EXEC_RETURN(fail(state, "invalid shift count"));
                            uvalue = (a << b) & mask; break;
                        case AG_SHR_I64:
                            if (b >= width) AG_EXEC_RETURN(fail(state, "invalid shift count"));
                            uvalue = a >> b; break;
                        default: AG_EXEC_RETURN(fail(state, "unsupported unsigned opcode"));
                    }
                    stack[depth - 1] = bits_to_i64(uvalue);
                    break;
                }
                if (ins.operand == 200) {
                    const uint64_t a = (uint64_t)left, b = (uint64_t)right;
                    switch (ins.opcode) {
                        case AG_EQ_I64: value = a == b; break;
                        case AG_NE_I64: value = a != b; break;
                        case AG_LT_I64: value = a < b; break;
                        case AG_LE_I64: value = a <= b; break;
                        case AG_GT_I64: value = a > b; break;
                        case AG_GE_I64: value = a >= b; break;
                        default: AG_EXEC_RETURN(fail(state, "unsupported unsigned comparison"));
                    }
                    stack[depth - 1] = value;
                    break;
                }
                switch (ins.opcode) {
                    case AG_ADD_I64:
                        if (__builtin_add_overflow(left, right, &value)) AG_EXEC_RETURN(fail(state, "integer overflow"));
                        break;
                    case AG_SUB_I64:
                        if (__builtin_sub_overflow(left, right, &value)) AG_EXEC_RETURN(fail(state, "integer overflow"));
                        break;
                    case AG_MUL_I64:
                        if (__builtin_mul_overflow(left, right, &value)) AG_EXEC_RETURN(fail(state, "integer overflow"));
                        break;
                    case AG_DIV_I64:
                        if (right == 0) AG_EXEC_RETURN(fail(state, "division by zero"));
                        if (left == INT64_MIN && right == -1) AG_EXEC_RETURN(fail(state, "integer overflow"));
                        value = left / right; break;
                    case AG_MOD_I64:
                        if (right == 0) AG_EXEC_RETURN(fail(state, "division by zero"));
                        if (left == INT64_MIN && right == -1)
                            AG_EXEC_RETURN(fail(state, "integer overflow"));
                        value = left % right; break;
                    case AG_EQ_I64: value = left == right; break;
                    case AG_NE_I64: value = left != right; break;
                    case AG_LT_I64: value = left < right; break;
                    case AG_LE_I64: value = left <= right; break;
                    case AG_GT_I64: value = left > right; break;
                    case AG_GE_I64: value = left >= right; break;
                    case AG_BITAND_I64: value = left & right; break;
                    case AG_BITOR_I64: value = left | right; break;
                    case AG_BITXOR_I64: value = left ^ right; break;
                    case AG_SHL_I64: {
                        unsigned width = ins.operand >= 300 && ins.operand < 400
                            ? (unsigned)(ins.operand - 300) : 32;
                        int64_t maximum;
                        if (width < 2 || width > 64 || right < 0 || right >= width || left < 0)
                            AG_EXEC_RETURN(fail(state, "invalid shift count or negative left operand"));
                        maximum = width == 64 ? INT64_MAX : (INT64_C(1) << (width - 1)) - 1;
                        if (left > (maximum >> right)) AG_EXEC_RETURN(fail(state, "integer overflow"));
                        value = left << right; break;
                    }
                    case AG_SHR_I64: {
                        unsigned width = ins.operand >= 300 && ins.operand < 400
                            ? (unsigned)(ins.operand - 300) : 32;
                        if (width < 2 || width > 64 || right < 0 || right >= width)
                            AG_EXEC_RETURN(fail(state, "invalid shift count"));
                        value = left >> right; break;
                    }
                    default: AG_EXEC_RETURN(fail(state, "unsupported opcode"));
                }
                stack[depth - 1] = value;
                break;
        }
    }
    AG_EXEC_RETURN(fail(state, "function did not return"));
}

AgVM *ag_vm_create(const AgFunction *functions, size_t function_count,
                   size_t memory_limit, char *error, size_t error_capacity) {
    AgVM *vm;
    if (functions == NULL || function_count == 0 || memory_limit == 0) {
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "invalid VM configuration");
        return NULL;
    }
    vm = (AgVM *)calloc(1, sizeof(*vm));
    if (vm == NULL) {
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "cannot allocate VM");
        return NULL;
    }
    vm->state.functions = functions;
    vm->state.function_count = function_count;
    vm->state.heap_limit = memory_limit;
    vm->state.regions = (AgRegion *)calloc(AG_REGION_LIMIT, sizeof(AgRegion));
    vm->memory_limit = memory_limit;
    if (vm->state.regions == NULL) {
        free(vm);
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "cannot initialize pointer region table");
        return NULL;
    }
    return vm;
}

int ag_vm_execute(AgVM *vm, size_t entry, const int64_t *args, size_t arg_count,
                  int64_t *result, size_t result_count,
                  char *error, size_t error_capacity) {
    int64_t result_values[AG_STACK_LIMIT];
    int status;
    if (vm == NULL || result == NULL || (arg_count != 0 && args == NULL) ||
        arg_count > AG_STACK_LIMIT || entry >= vm->state.function_count ||
        result_count != vm->state.functions[entry].return_count ||
        result_count == 0 || result_count > AG_STACK_LIMIT) {
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "invalid VM call arguments");
        return 1;
    }
    {
        const uint64_t first_frame = vm->state.next_frame;
        size_t i;
        vm->state.steps = 0;
        vm->state.allocation_work = 0;
        vm->state.current_line = 0;
        vm->state.error = error;
        vm->state.error_capacity = error_capacity;
        status = execute_function(&vm->state, entry, args, arg_count, 0, result_values);
        for (i = 0; i < AG_REGION_LIMIT; ++i) {
            AgRegion *region = &vm->state.regions[i];
            if (region->alive && !region->heap && region->owner_frame > first_frame)
                region->alive = 0;
        }
    }
    if (!status) memcpy(result, result_values, result_count * sizeof(*result));
    return status;
}

int ag_vm_alloc(AgVM *vm, size_t units, int64_t *pointer,
                char *error, size_t error_capacity) {
    int64_t *data, token;
    if (vm == NULL || pointer == NULL || units == 0 || units > AG_POINTER_PART_MASK) {
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "invalid allocation request");
        return 1;
    }
    vm->state.error = error;
    vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    if (units > vm->memory_limit - vm->state.heap_units)
        return fail(&vm->state, "VM memory limit exceeded");
    if (units > AG_SINGLE_ALLOC_LIMIT)
        return fail(&vm->state, "resource limit exceeded: allocation work");
    data = (int64_t *)calloc(units, sizeof(int64_t));
    if (data == NULL) return fail(&vm->state, "allocation failed");
    if (create_region(&vm->state, data, units, 0, 0, 0, 2, &token)) {
        free(data);
        return 1;
    }
    vm->state.heap_units += units;
    *pointer = token;
    return 0;
}

int ag_vm_valid(AgVM *vm, int64_t pointer) {
    AgRegion *region;
    if (vm == NULL) return 0;
    return decode_pointer(&vm->state, pointer, &region, NULL, NULL, 0) == 0;
}

int ag_vm_offset(AgVM *vm, int64_t pointer, size_t offset, int64_t *result,
                 char *error, size_t error_capacity) {
    AgRegion *region;
    size_t region_index, position;
    if (vm == NULL || result == NULL) return 1;
    vm->state.error = error; vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    if (decode_pointer(&vm->state, pointer, &region, &region_index, &position, 0)) return 1;
    if (offset > region->size - position || position + offset > AG_POINTER_PART_MASK)
        return fail(&vm->state, "pointer offset out of bounds");
    *result = pointer_token(region_index, region->generation, position + offset);
    return 0;
}

int ag_vm_view(AgVM *vm, int64_t pointer, size_t length, int64_t *result,
               char *error, size_t error_capacity) {
    if (vm == NULL || result == NULL || length == 0) return 1;
    vm->state.error = error; vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    return create_view(&vm->state, pointer, 0, length, result);
}

size_t ag_vm_remaining(AgVM *vm, int64_t pointer) {
    AgRegion *region;
    size_t offset;
    if (vm == NULL || decode_pointer(&vm->state, pointer, &region, NULL, &offset, 0)) return 0;
    return region->size - offset;
}

int ag_vm_read(AgVM *vm, int64_t pointer, size_t offset, int64_t *value,
               char *error, size_t error_capacity) {
    AgRegion *region;
    size_t position;
    if (vm == NULL || value == NULL) return 1;
    vm->state.error = error; vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    if (decode_pointer(&vm->state, pointer, &region, NULL, &position, 0)) return 1;
    if (offset >= region->size - position) return fail(&vm->state, "pointer index out of range");
    *value = region->data[position + offset];
    return 0;
}

int ag_vm_write(AgVM *vm, int64_t pointer, size_t offset, int64_t value,
                char *error, size_t error_capacity) {
    AgRegion *region;
    size_t position;
    if (vm == NULL) return 1;
    vm->state.error = error; vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    if (decode_pointer(&vm->state, pointer, &region, NULL, &position, 0)) return 1;
    if (offset >= region->size - position) return fail(&vm->state, "pointer index out of range");
    region->data[position + offset] = value;
    return 0;
}

int ag_vm_free(AgVM *vm, int64_t pointer, char *error, size_t error_capacity) {
    AgRegion *region;
    size_t index, offset;
    if (vm == NULL) return 1;
    vm->state.error = error; vm->state.error_capacity = error_capacity;
    vm->state.current_line = 0;
    if (decode_pointer(&vm->state, pointer, &region, &index, &offset, 1)) return 1;
    if (region->heap != 2 || offset != 0)
        return fail(&vm->state, "vm.free requires a Python-owned base pointer");
    invalidate_region_children(&vm->state, index, region->generation);
    free(region->data);
    vm->state.heap_units -= region->size;
    region->data = NULL; region->alive = 0;
    return 0;
}

void ag_vm_destroy(AgVM *vm) {
    size_t i;
    if (vm == NULL) return;
    for (i = 0; i < AG_REGION_LIMIT; ++i)
        if (vm->state.regions[i].alive && vm->state.regions[i].heap)
            free(vm->state.regions[i].data);
    free(vm->state.regions);
    free(vm);
}

int ag_execute(const AgFunction *functions, size_t function_count, size_t entry,
               const int64_t *args, size_t arg_count,
               const AgExternalBuffer *buffers, size_t buffer_count, int64_t *result,
               char *error, size_t error_capacity) {
    AgState state;
    int status;
    int64_t entry_args[AG_STACK_LIMIT], result_values[AG_STACK_LIMIT];
    size_t i, j;
    if (functions == NULL || result == NULL || (arg_count != 0 && args == NULL) ||
        (buffer_count != 0 && buffers == NULL) || arg_count > AG_STACK_LIMIT ||
        buffer_count > AG_REGION_LIMIT) {
        if (error != NULL && error_capacity != 0)
            (void)snprintf(error, error_capacity, "%s", "invalid runtime arguments");
        return 1;
    }
    state.functions = functions; state.function_count = function_count;
    state.steps = 0; state.allocation_work = 0; state.heap_units = 0;
    state.heap_limit = AG_HEAP_LIMIT; state.next_frame = 0;
    state.current_line = 0;
    state.error = error; state.error_capacity = error_capacity;
    if (entry >= function_count || functions[entry].return_count != 1)
        return fail(&state, "entry function must return one scalar value");
    for (i = 0; i < buffer_count; ++i) {
        if (buffers[i].argument_index >= arg_count || buffers[i].data == NULL ||
            buffers[i].length == 0 || buffers[i].length > AG_POINTER_PART_MASK)
            return fail(&state, "invalid external buffer");
        for (j = 0; j < i; ++j)
            if (buffers[j].argument_index == buffers[i].argument_index)
                return fail(&state, "duplicate external buffer argument");
    }
    if (arg_count != 0) memcpy(entry_args, args, arg_count * sizeof(*args));
    state.regions = (AgRegion *)calloc(AG_REGION_LIMIT, sizeof(AgRegion));
    if (state.regions == NULL) return fail(&state, "cannot initialize pointer region table");
    for (i = 0; i < buffer_count; ++i) {
        int64_t token;
        if (create_region(&state, buffers[i].data, buffers[i].length, 0,
                          buffers[i].argument_index, 0, 0, &token)) {
            free(state.regions);
            return 1;
        }
        entry_args[buffers[i].argument_index] = token;
    }
    status = execute_function(&state, entry, entry_args, arg_count, 0, result_values);
    if (!status) *result = result_values[0];
    for (i = 0; i < AG_REGION_LIMIT; ++i)
        if (state.regions[i].alive && state.regions[i].heap) free(state.regions[i].data);
    free(state.regions);
    return status;
}
