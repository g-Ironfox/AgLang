#ifndef AGLANG_C_RUNTIME_H
#define AGLANG_C_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#define AG_RUNTIME_FUEL_LIMIT 1000000u
#define AG_RUNTIME_ALLOCATION_WORK_LIMIT 8000000u
#define AG_RUNTIME_SINGLE_ALLOCATION_LIMIT 1000000u
#define AG_RUNTIME_CALL_DEPTH_LIMIT 64u
#define AG_RUNTIME_LOCAL_SLOT_LIMIT 1000000u
#define AG_RUNTIME_DEFAULT_MEMORY_LIMIT 8000000u

typedef enum AgOpcode {
    AG_PUSH_I64 = 1, AG_ADD_I64, AG_SUB_I64, AG_MUL_I64, AG_DIV_I64, AG_MOD_I64,
    AG_NEG_I64, AG_BITNOT_I64, AG_EQ_I64, AG_NE_I64, AG_LT_I64, AG_LE_I64,
    AG_GT_I64, AG_GE_I64, AG_RETURN, AG_CHECK_SIGNED, AG_LOAD_LOCAL,
    AG_STORE_LOCAL, AG_POP, AG_DUP, AG_JUMP, AG_JUMP_IF_FALSE, AG_ZERO_LOCAL,
    AG_BITAND_I64, AG_BITOR_I64, AG_BITXOR_I64, AG_SHL_I64, AG_SHR_I64,
    AG_CALL, AG_CHECK_BOOL, AG_BOOL_NOT, AG_CONVERT_UNSIGNED, AG_CHECK_SIGNED_FROM_UNSIGNED,
    AG_CONVERT_REAL, AG_REAL_TO_BOOL, AG_CONVERT_REAL_TO_INT,
    AG_ARRAY_LOAD, AG_ARRAY_STORE, AG_CHECK_ARRAY_INDEX,
    AG_LOCAL_ADDR, AG_LOCAL_INDEX_ADDR, AG_DEREF_LOAD, AG_DEREF_STORE,
    AG_ALLOC, AG_FREE, AG_PTR_OFFSET, AG_PTR_DIFF, AG_PTR_COMPARE,
    AG_SCOPE_END_LOCAL, AG_PTR_VIEW, AG_STACK_EXTRACT, AG_DEREF_BLOCK_LOAD,
    AG_DEREF_BLOCK_STORE, AG_FUEL, AG_ALLOCATION_WORK
} AgOpcode;

typedef struct AgInstruction { int32_t opcode; int64_t operand; uint32_t line; } AgInstruction;
typedef int (*AgHostCallback)(const int64_t *args, size_t arg_count,
                              int64_t *result, char *error, size_t error_capacity);

typedef struct AgFunction {
    const AgInstruction *code;
    size_t count;
    size_t local_count;
    size_t parameter_count;
    size_t return_count;
    AgHostCallback host_callback;
    const char *name;
} AgFunction;

typedef struct AgExternalBuffer {
    size_t argument_index;
    int64_t *data;
    size_t length;
} AgExternalBuffer;

typedef struct AgVM AgVM;

AgVM *ag_vm_create(const AgFunction *functions, size_t function_count,
                   size_t memory_limit, char *error, size_t error_capacity);
int ag_vm_execute(AgVM *vm, size_t entry, const int64_t *args, size_t arg_count,
                  int64_t *result, size_t result_count,
                  char *error, size_t error_capacity);
int ag_vm_alloc(AgVM *vm, size_t units, int64_t *pointer,
                char *error, size_t error_capacity);
int ag_vm_valid(AgVM *vm, int64_t pointer);
int ag_vm_offset(AgVM *vm, int64_t pointer, size_t offset, int64_t *result,
                 char *error, size_t error_capacity);
int ag_vm_view(AgVM *vm, int64_t pointer, size_t length, int64_t *result,
               char *error, size_t error_capacity);
size_t ag_vm_remaining(AgVM *vm, int64_t pointer);
int ag_vm_read(AgVM *vm, int64_t pointer, size_t offset, int64_t *value,
               char *error, size_t error_capacity);
int ag_vm_write(AgVM *vm, int64_t pointer, size_t offset, int64_t value,
                char *error, size_t error_capacity);
int ag_vm_free(AgVM *vm, int64_t pointer, char *error, size_t error_capacity);
void ag_vm_destroy(AgVM *vm);

int ag_execute(const AgFunction *functions, size_t function_count, size_t entry,
               const int64_t *args, size_t arg_count,
               const AgExternalBuffer *buffers, size_t buffer_count, int64_t *result,
               char *error, size_t error_capacity);

#endif
