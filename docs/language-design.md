# AgLang User Guide

AgLang is a strongly typed, C-style language for writing decision logic in controlled virtual environments. Programs combine functions with structured data rather than classes and objects. Typed pointers refer only to AgLang-managed storage.

This guide covers the C-style AgLang language: `int`, `bool`, `char`, C-style array declarations, structures, functions, local variables, and control flow.

## Contents

1. [A complete program](#a-complete-program)
2. [Source code](#source-code)
3. [Types](#types)
4. [Variables and scope](#variables-and-scope)
5. [Functions](#functions)
6. [Structures](#structures)
7. [Arrays](#arrays)
8. [Strings](#strings)
9. [Expressions and operators](#expressions-and-operators)
10. [Control flow](#control-flow)
11. [Built-in functions](#built-in-functions)
12. [Execution and errors](#execution-and-errors)
13. [Language boundaries](#language-boundaries)

## A complete program

```c
struct AgentState {
    int energy;
    int visited[3];
}

int clamp_energy(int value) {
    if (value < 0) {
        return 0;
    }
    if (value > 100) {
        return 100;
    }
    return value;
}

AgentState spend_energy(AgentState state, int cost) {
    AgentState next = state;
    next.energy = clamp_energy(state.energy - cost);
    return next;
}

int main() {
    AgentState state = { .energy = 80, .visited = { 1, 2, 3 } };
    AgentState next = spend_energy(state, 10);
    return next.energy;
}
```

The program returns `70` to its host. `spend_energy` returns a new state; it does not change the argument supplied by its caller.

Standalone programs require an entry point declared as `int main()`. It accepts
no parameters and must return an `int`; this is the stable engine boundary.
Environment state and actions are obtained through explicitly authorized host
functions, not through entry-point arguments. The host owns scheduling and
persists any state it needs between invocations. Each invocation starts a fresh
interpreter, while authorized host effects remain external to the language's
value semantics.

Use `run(source, modules=...)` in Python. The result is the integer returned by
`main`; the CLI prints it as JSON. Structures and arrays remain available for
ordinary functions and for typed host-module calls, but they do not cross the
entry boundary.

An embedded module may omit `main`. Python can load it with
`aglang.compile(source, modules=...)` and bind a named source function with
`program.function(name)` for value-only signatures. To share pointers across
calls, create a VM with `program.create_vm()` and bind `vm.function(name)`.
Both directions map structures to dictionaries and fixed array fields to lists. Array parameters use pointers. Copying
an aggregate copies its pointer fields while preserving their targets. Each
call from Python starts with its own execution budget. See the
[Python embedding guide](python-api.md) for examples and ownership rules.

## Source code

An AgLang program is a UTF-8 root source with optional virtual headers and structure and function definitions. Executable statements belong inside functions. There are no top-level variables.

### Names

Identifiers start with an ASCII letter or underscore and continue with ASCII letters, digits, or underscores. Names are case-sensitive: `energy` and `Energy` are different names.

Use descriptive names such as `spend_energy` for functions and `AgentState` for structures. Capitalization is a style convention, not a type rule.

The following names are reserved:

```text
typedef struct enum const if else while do for switch case default break continue return goto true false int bool char float double void NULL alloc free sizeof
```

The built-ins `strlen` and `strcmp` and internal type names `Array`, `Pointer`, and `Null` are reserved.

### Comments and punctuation

```c
// A single-line comment.

/* A block comment
   spanning multiple lines. */
```

Block comments do not nest. Whitespace outside strings separates tokens but does not otherwise change meaning.

Use `#include <engine.h>` on its own line at file scope before using any
of the module's declarations. Python registers the module with
`modules={"engine": engine}`. The name before `.h` is an ASCII identifier.
Repeated includes of the same header have no effect. Unknown modules fail at
compile time. Declarations are type-checked and host results are validated
at runtime. Use `#include "utils.h"` for AgLang source supplied as `libraries={"utils": source}`.
Libraries may include other headers but cannot define `main`. Declarations enter
the same namespace at the include site. Cycles are errors. Neither header form
opens files, accepts paths, loads Python packages, or expands macros.

Variable declarations, assignments, function-call statements, returns, and structure field declarations end with `;`. Function definitions, structure definitions, and control-flow blocks do not take a trailing semicolon. Braces are optional for a single control-flow statement, as in C.

## Types

| Type | Values |
| --- | --- |
| `signed char`, `unsigned char` | 8-bit integers; plain `char` is a distinct unsigned byte |
| `short`, `unsigned short` | 16-bit integers |
| `int`, `unsigned int` | 32-bit integers |
| `long`, `long long` and their unsigned variants | 64-bit integers with distinct ranks |
| `bool` | `true` or `false` |
| `char` | Unsigned byte from 0 to 255 |
| `T a[N]` | An array of `N` elements of type `T` |
| `T *` | A typed address in this VM or `NULL` |
| A structure name | A value containing the structure's declared fields |

`void` marks a function that returns no value. It is not a value type and cannot be used for variables, parameters, fields, or array elements.

Numeric assignments, parameters and returns convert to the destination type.
Arithmetic promotes integers narrower than `int` to `int`, then uses `double` if present,
otherwise `float` if present. Conditions accept numbers and pointers; zero and
`NULL` are false. Casts such as `(int)x` truncate toward zero. `(void)expr`
discards a result. Casts cannot reinterpret memory or discard `const`.

`float` rounds to binary32, `double` uses binary64. Non-finite values and
division by zero are errors. Decimal floating literals support exponents and
an optional `f` suffix, for example `.5f` and `1.25e-2`. Hexadecimal floating constants follow C syntax, such as `0x1.5p+5f`. Integer constant expressions support casts, comparisons, logical operators and conditional expressions; logical and conditional operators short-circuit while folding.

```c
int count = 3;
bool enabled = true;
char label[] = "ready";
int samples[] = {2, 4, 6};
```

### Integers

AgLang uses a fixed LP64 model, including on Windows. `int` ranges from
-2147483648 to 2147483647. `int8_t` through `int64_t` alias `signed char`,
`short`, `int` and `long`; `uintN_t` uses their unsigned counterparts.
`sizeof` and `strlen` yield `size_t` (`unsigned long`); pointer differences
use `ptrdiff_t` (`long`). These aliases are available without headers.

Integer literals accept decimal, octal (`077`) and hexadecimal (`0xff`)
notation and `U`, `L`, `LL` suffixes in either order. Unsuffixed decimal
literals select the first fitting signed rank from `int` upward. Octal and
hexadecimal also consider the unsigned variant at each rank. The direct
spelling `-9223372036854775808` is accepted as the minimum `long`.

### Value semantics

Assignments, arguments, and return values have value semantics. Updating the array fields of a copied structure leaves the original unchanged. Copying a pointer, including a pointer field in a copied structure, copies the address rather than the pointed-to object.

### Pointers

Use `T *p` for a typed pointer, `&x` to take an address, `*p` to read or write the target, and `p->field` as shorthand for `(*p).field`. A structure may refer to itself through a pointer field but cannot contain itself by value. `NULL` is the only null pointer literal, and pointers can convert to `bool` but not to integers.

`&` takes the address of a local, parameter, field, array element or dereferenced pointer. It preserves the target’s qualifiers. For a pointer `p`, `p[i]` and `&p[i]` access a checked offset within its buffer. A single object or field permits only index zero. An address of a structure field continues to refer to that field when the whole structure is assigned a new value.

`alloc(T)` allocates one AgLang heap object. Its initial value is `0`, `false`, a zero byte, a recursively initialized array, `NULL` for pointers, or a structure whose fields are initialized by these same rules. `free(p)` requires a live heap base pointer whose target is unqualified; `free(NULL)` does nothing. Freeing an object invalidates all aliases, including pointers to its fields. A local address expires when its scope exits. Directly returning a local address is rejected statically; any indirect escape still leaves a dangling pointer. Null and dangling dereferences are runtime errors.

Pointers compare by location identity, even after the location expires. A new allocation never revives an old address. Each VM owns its heap. `run()` and `program.function()` create a temporary VM per invocation. The latter rejects pointers anywhere in its public signature. `vm.function()` and typed host callbacks exchange pointers as `AgRef` and `NULL` as `None`, including inside aggregate values. Each reference must belong to the same live VM and match the declared target type.

A Python allocation lives until `vm.free()` or VM shutdown. The optional `aglang.arena.Arena` helper tracks ordinary Python allocations and calls `vm.free()` on any still live at scope exit. AgLang can free only its own heap allocations. Exiting a VM releases all remaining allocations. Each invocation has a fresh execution budget and shares the VM's live storage budget. Errors do not roll back writes or automatically release persistent allocations.

### Pointer lifetime example

```c
void increment(int *value) {
    (*value)++;
}

int main() {
    int *value = alloc(int);
    int *alias = value;
    increment(alias);
    int result = *value;
    free(value);
    return result;
}
```

The result is `1`. Both pointers address the same integer. After `free(value)`,
reading `*alias` would fail. Comparing a pointer to `NULL` only checks for null,
so a non-null pointer may still have expired. For a recursive structure, see
[linked_list.ag](../examples/basics/linked_list.ag).

## Variables and scope

The preferred C-style declaration is a type followed by a name. Multiple declarators can share a base type, as in `int x, *p = &x, a[3];`. Omitted initializers use recursive zero initialization, including null pointers. Unsized arrays still require an initializer.

```c
int step = 2;
int total = 0;
total += step;
const int limit = 10;
```

### Type qualifiers

`const` applies to the base type or to the pointer immediately before it.
`int const` and `const int` are equivalent. Plain locals and parameters are mutable.

| Declaration | Reassign `p` | Write `*p` |
| --- | --- | --- |
| `int *p` | Yes | Yes |
| `const int *p` | Yes | No |
| `int *const p` | No | Yes |
| `const int *const p` | No | No |

A pointer may gain `const` on its immediate target. Dropping it is an error,
as is converting `int **` to `const int **`. Comparing read-only and writable
pointers is allowed. A conditional expression combining them keeps `const`.

A `const` structure makes its fields read-only through that view, including
embedded array elements. A pointer field keeps its own target permissions.
A structure containing a `const` field can be initialized and copied into a new
object. Whole-object assignment would overwrite that field and is rejected.

In a parameter list, `const int a[]` adjusts to `const int *a`, while
`int a[const 4]` adjusts to `int *const a`. Declaring a local `const int n`
does not make `n` a compile-time array bound.

Assignment checks the destination type and yields the stored value after conversion.

```c
const int limit = 10;
// limit = 20;            // Error: immutable binding.
int pending;              // Initialized to zero.
// total = "complete";    // Error: incompatible type.
```

Each block creates a lexical scope. A local name is visible after its declaration until the end of its block. Names declared in a child block are not visible outside that block.

A nested block may shadow a local or parameter. Duplicate declarations in the same scope are errors. Parameters are local copies and can be reassigned unless declared `const`. Moving a pointer parameter leaves the caller’s pointer unchanged. Local variables cannot hide functions, structure names, or built-in functions. Separate functions may use the same parameter and local variable names.

```c
int calculate() {
    int result = 0;
    {
        const int adjustment = 5;
        result += adjustment;
    }
    return result;
}
```

## Functions

Declare a function with its return type, name, typed parameters, and body:

```c
int add(int left, int right) {
    return left + right;
}

int main() {
    return add(4, 7);
}
```

Arguments are positional. Their number and types must match the declaration exactly. Functions cannot be overloaded, nested, stored in variables, or passed as arguments. Default arguments and named arguments are not supported.

Each function declaration has a program-local ID. Static checking resolves call
names to these IDs before execution. Source functions, included host functions,
and built-ins share an ID-indexed runtime function table; names are retained for
diagnostics, not runtime dispatch or host-function interception. These internal
IDs do not make functions first-class values and are not stable across programs.

Declare or define functions before use. A prototype such as `int odd(int);` permits mutual recursion and must have a matching definition. `(void)` denotes no parameters. Recursion is subject to the host's call-depth limit.

```c
int factorial(int n) {
    if (n <= 1) {
        return 1;
    }
    return n * factorial(n - 1);
}
```

### Return values

Every path through a non-`void` function must return a value of its declared type. A final `return` or an `if`/`else` whose branches both return satisfies this requirement. Loops alone do not establish that a function always returns; put an explicit return after a loop when needed. Reachable `goto` edges and labels participate in this check.

```c
int maximum(int left, int right) {
    if (left > right) {
        return left;
    } else {
        return right;
    }
}

void do_nothing() {
    return;
}
```

A `void` function may also reach the end of its body. A call to it is valid as a statement but cannot initialize a variable, become an argument, or participate in an expression that requires a value. A non-`void` call may be used as a statement when its result is not needed.

## Structures

Structures group named fields without attaching behavior to the data:

```c
struct Point {
    int x;
    int y;
}

int squared_distance(Point point) {
    return point.x * point.x + point.y * point.y;
}

int main() {
    Point origin = { .x = 0, .y = 0 };
    return squared_distance(origin);
}
```

Declare a structure before using its name as a type. A structure can contain primitives, arrays, and previously declared structures. Direct and indirect recursive structure definitions are not supported, including recursion through an array.

Each field name must be unique within its structure. Use positional initializers (`Point p = {1, 2};`) or named fields (`Point p = {.y = 2};`). Omitted fields are zero-initialized. Duplicate, unknown and excess fields are errors. `typedef struct { int x, y; } Point;` defines an alias; `typedef int ID;` aliases a primitive. Array and structure initializers allow an optional trailing comma.

Read and assign fields with `value.field`. The root variable must be mutable. Structure values are still copied at function and assignment boundaries:

```c
Point move_right(Point point, int distance) {
    return (Point){
        .x = point.x + distance,
        .y = point.y
    };
}
```

Structures use nominal typing: two different structure declarations are different types even if all their fields have the same names and types. There are no methods, constructors, inheritance, access modifiers, or observable memory-layout guarantees.

## Arrays

```c
int sum(int values[], int count) {
    int total = 0;
    for (int i = 0; i < count; i++) { total += values[i]; }
    return total;
}

int main() {
    int values[] = {10, 20, 12};
    int count = sizeof(values) / sizeof(values[0]);
    return sum(values, count);
}
```

Each explicit dimension must evaluate to 1 through 1,000,000 at compile time.
Integer and character literals, parentheses, unary `+`, `-`, `~`, bitwise operators, shifts, `+`, `-`, `*`, `/`,
`%` and `sizeof` are allowed. For example, `int b[sizeof(a) / sizeof(a[0])]`
has the same element count as a local array `a`. Overflow and division by zero
in bounds are compile-time errors. Only the outer bound can be inferred.
`int a[4] = {1, 2}` fills the last two slots with zero. `int a[4]` initializes
all four to zero. Other types use the same defaults as `alloc`. Too many
initializers, variable bounds and unsized structure fields are errors.

Flat initializers fill rows in order. A nested brace group initializes a whole
subarray and pads its remaining elements. A constant index designator moves
the next write to that position. Subsequent items continue from there, and
the highest row used determines the inferred outer length.

```c
int m[][3] = {1, 2, 3, 4};          // {{1, 2, 3}, {4, 0, 0}}
int grid[3][4] = {0};
int a[] = {[2] = 100, [5] = 200};   // length 6
int b[][3] = {[1][1] = 7, 8};       // {{0, 0, 0}, {0, 7, 8}}
int (*rows)[3] = m;                 // rows + 1 points to the second row
int *refs[2];                       // two pointer slots
int *p = (int[]){10, 20};
```

An array compound literal is writable and addressable. Each occurrence has
one object per invocation of the enclosing block. Re-evaluation initializes
that object again. Pointers to it expire on block exit.

For an array of length `N`, `&a[N]` equals `a + N`. Both can be compared or
moved back into the array. Dereferencing them or forming `&a[N + 1]` fails.

Whole arrays cannot be assigned or returned. A structure containing an array
can be copied and returned by value.

### Parameters and addresses

`int a[]` and `int a[4]` in a parameter list both declare `int *a`. Pass the
length separately. A parameter `int m[][3]` points to a row of three integers.
Only the outer dimension decays. Each row has its own bounds.

An array decays to a pointer to its first element in pointer contexts, preserving `const`.
`int *p = a` and `int *p = &a[0]` give the same address. Writes through `p`
change `a`. Immutable arrays can be indexed for reading but cannot yield a
writable pointer. A local array expires when its enclosing scope ends.

`p + i`, `i + p`, `p - i`, `p += i`, `p -= i`, `p++` and `p--` move by elements.
Subtraction and ordering of two pointers require the same buffer. A pointer
may advance one position past the last element for a loop comparison. Reading
or writing there is an error. An interior pointer may move back toward the
first element. `p[i]` checks the resulting position.

### Size of a type or expression

`sizeof` never evaluates its operand. In the declaring scope, `sizeof(a)` is
the size of the entire array. Inside `sum` above, `sizeof(values)` is the size
of a pointer. `sizeof(int[2][3])` equals `6 * sizeof(int)`.

The VM defines logical byte sizes independently of Python object sizes.
`bool` and `char` take one byte each. `int` and `float` take four bytes. `double`, `long`, `long long` and pointers take eight bytes.
A structure sums its field sizes without padding, with a minimum of one byte.
These sizes do not affect the execution and allocation budgets.

## Strings

`char` stores an unsigned byte. Single quotes denote an integer character
constant, for example `'A'`, `'\0'`, `'\n'`, `'\x41'`, or `'\101'`. The constant
must encode exactly one byte. Arithmetic promotes `char` to `int`. Storing an
integer in a `char` keeps its low eight bits.

Double quotes produce a read-only UTF-8 byte array with a trailing zero.
Adjacent literals concatenate at compile time. A pointer to a literal lives
until the VM closes. A local array initialized from the literal is writable.

```c
int main() {
    char greeting[] = "Hello";
    char *expected = "hello";
    greeting[0] = 'h';
    if (strcmp(greeting, expected) != 0) { return 1; }
    return strlen(greeting);
}
```

`sizeof(greeting)` is 6 and `strlen(greeting)` is 5. For `char text[] = "你好"`,
the values are 7 and 6. A larger declared bound adds zero padding. A bound
matching just the payload, as in `char raw[3] = "abc"`, leaves no terminator.
String functions reject an unterminated buffer. `==` compares addresses after
array decay. Use `strcmp` for contents. `+` with an integer offsets a pointer.

Escapes include `\\`, `\'`, `\"`, `\?`, `\a`, `\b`, `\f`, `\n`, `\r`, `\t`,
`\v`, up to three octal digits, and `\x` followed by hexadecimal digits.
Numeric escapes must fit in one byte. Raw line breaks in literals are invalid.

## Expressions and operators

Expressions produce typed values. Operands, function arguments, and literal elements or fields are evaluated left to right in source order, except that `&&`, `||`, and `?:` evaluate only the operands they need. A runtime error stops evaluation immediately.

### Assignment and updates

Any expression may be used as a statement. Its value is discarded. Assignment
computes the destination once before evaluating the right operand. Compound
assignment also reads the old value before evaluating the right operand.
Prefix updates yield the stored value and postfix updates yield the old value.
These results cannot themselves be assigned to. A `char` write retains the
low eight bits. Pointer updates move by elements and enforce buffer bounds.

```c
int a[] = {10, 20};
int *p = a;
int first = *p++;       // 10, p now points to a[1]
int old = (*p)++;       // 20, a[1] is now 21
int total = old = *p;   // both variables are now 21
int i = 0;
a[i++] += total;        // a[0] is now 31 and i is 1
int max = a[0] > a[1] ? a[0] : a[1];
```

The conditional operator accepts a scalar condition. Both arms are checked,
but only the selected arm runs. The comma operator evaluates the left side,
discards its value and yields the right side. Use parentheses inside an
argument or initializer, as in `f((i++, i), x)`. `sizeof` checks its operand
without performing any updates.

### Precedence

The following table lists operators from highest to lowest precedence:

| Level | Operators | Operands |
| --- | --- | --- |
| Postfix | `f(...)`, `.field`, `->field`, `[index]`, `++`, `--` | Calls, fields, indexing and postfix updates |
| Unary | `sizeof`, `!`, `+`, `-`, `~`, `&`, `*`, `++`, `--` | Size, negation, sign, complement, address, dereference and prefix updates |
| Multiplicative | `*`, `/`, `%` | Numeric operands (integer only for `%`) |
| Additive | `+`, `-` | Integer arithmetic, pointer offsets and differences |
| Shift | `<<`, `>>` | Count below the promoted left operand width |
| Ordering | `<`, `<=`, `>`, `>=` | Numeric operands (integer only for `%`) |
| Equality | `==`, `!=` | Matching comparable types |
| Bitwise AND | `&` | Integers |
| Bitwise XOR | `^` | Integers |
| Bitwise OR | `\|` | Integers |
| Logical AND | `&&` | Two scalar operands |
| Logical OR | `||` | Two scalar operands |
| Conditional | `? :` | Boolean condition and two compatible expressions |
| Assignment | `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `<<=`, `>>=`, `&=`, `^=`, `\|=` | Writable destination and value |
| Comma | `,` | Two expressions |

Prefix, conditional and assignment operators associate right to left. Other binary operators associate left to right. Parentheses override precedence. Comparisons are not chained: write `low < value && value < high`, not `low < value < high`.

### Checked arithmetic

Signed overflow and out-of-range conversions to signed integers raise errors.
Unsigned arithmetic and integer conversions to unsigned types wrap modulo
2 raised to the target bit width. Mixed integer operations use the higher rank;
when signs differ, a higher-ranked signed type wins only if it represents the
entire unsigned range. Otherwise the result type is unsigned. Shifts promote
each operand independently. Negative counts or counts at least as large as
the promoted left width fail. Signed right shifts preserve the sign.

Integer division truncates toward zero. Remainder follows that division rule:

```c
int quotient = -7 / 3;   // -2
int remainder = -7 % 3;  // -1
```

Division or remainder by zero is a runtime error. Both `-9223372036854775808 / -1` and `-9223372036854775808 % -1` are treated as arithmetic overflow errors. Negating the minimum integer also overflows. Out-of-range literal spellings are rejected before execution.

### Equality

Numeric operands compare after promotion. Pointers support equality with pointers of the same type or with `NULL`. A structure supports equality only if all its fields support equality; fields are compared by value. A structure containing an array, directly or through another structure, does not support equality. Arrays never support equality.

### Short-circuit conditions

`&&` evaluates its right operand only when the left operand is `true`. `||` evaluates its right operand only when the left operand is `false`.

```c
bool starts_with_zero(int values[], int count) {
    return count > 0 && values[0] == 0;
}
```

Passing `NULL` with a count of zero is safe in this example because the index expression is not evaluated.

## Control flow

### Conditional execution

```c
int classify(int energy) {
    if (energy <= 0) {
        return 0;
    } else if (energy < 20) {
        return 1;
    } else {
        return 2;
    }
}
```

Conditions accept scalar values. The `else` branch is optional. Each branch has its own lexical scope. `if` is a statement, not a value-producing expression.

### Repetition

```c
int count_to(int limit) {
    int count = 0;
    while (count < limit) {
        count++;
    }
    return count;
}
```

`do { ... } while (condition);` runs the body before testing the condition.
`continue` jumps to that test. `switch` accepts integral values, constant `case`
labels and one optional `default`. Execution falls through until `break` or the
end of the switch. Case labels may nest in compounds; `goto label;` can jump
forward or backward within the current function and shares one function-level
label namespace. Every jump preserves lexical scope boundaries, discards exited
locals, and starts any entered local at its zero value unless its declaration is
executed. Switch cases share a scope, so declarations are visible after their
declaration even when a case jump bypasses initialization. `continue` targets
the enclosing loop. Enumerators have integer values, starting at zero unless
specified, as in `typedef enum { IDLE, RUN = 4, STOP } State;`.

`while` checks its condition before each iteration. C-style `for (init; condition; update)` loops, `break`, `continue`, postfix/prefix `++` and `--`, and compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`) are supported. Omitted `for` conditions mean `true`. Infinite loops remain subject to execution limits.

## Built-in functions

Both functions scan bytes up to the first zero within the accessible buffer.

| Call | Result |
| --- | --- |
| `strlen(text)` | Byte count before the first zero |
| `strcmp(a, b)` | Negative, zero, or positive according to unsigned byte ordering |

```c
int main() {
    char title[] = "agent";
    bool flags[] = {true, false};
    return strlen(title) + sizeof(flags) / sizeof(flags[0]);
}
```

This program returns `7`. There are no built-in printing, parsing, numeric conversion, file, network, clock, or random-number functions.

## Execution and errors

### Host integration

AgLang runs inside a host environment. The host supplies the source-loading and execution interface; this guide does not prescribe a command-line tool or installation command.

Environment interaction is available only through explicitly authorized host functions. The host publishes each function's name, parameter types, return type, and behavior. Such functions become available after their header is included, cannot be redeclared, and are called using ordinary function-call syntax. Source code cannot declare or grant itself a host capability.

Host function arguments and returned values must match their published types. An unauthorized call, invalid host result, or failed host operation stops execution with an explicit error rather than supplying a default value. Host calls are not rolled back automatically: an earlier successful external operation may remain visible even if a later statement fails.

### Resource limits

The host controls execution-work and memory budgets, maximum call depth, and maximum string and array lengths. Language code cannot disable or increase those limits. Built-in operations, aggregate processing, and host interactions are subject to host resource policies as well as ordinary statements; a small source expression does not imply unbounded work is allowed.

Exceeding a limit terminates the current execution with a resource error. Programs should keep recursion shallow and avoid uncontrolled loops or large temporary buffers.

### Diagnosing errors

Errors fall into four categories:

| Category | Examples |
| --- | --- |
| Lexical | Unknown escape, unterminated comment, invalid token, out-of-range integer literal |
| Syntax | Missing semicolon, unmatched brace, malformed declaration |
| Static semantic | Unknown name, wrong type, immutable assignment, incomplete structure, missing return |
| Runtime | Overflow, division by zero, invalid index, resource exhaustion, host failure |

Diagnostics identify the source location, error category, and explanation. Runtime diagnostics identify the failing operation and its call context. Programs with lexical, syntax, or static semantic errors are not executed.

```c
int main() {
    int values[] = {10};
    return values[1];
}
```

This program passes type checking but fails at runtime because index `1` is outside a one-element array. It does not return zero, a null value, or an empty element.

There are no language-level exception handlers or recovery expressions. Validate inputs and guard operations before executing them; runtime errors propagate to the host.

## Language boundaries

AgLang uses a function-oriented C-style model, not an object-oriented language. Functions transform values; mutable local variables, array/field updates, and authorized host effects remain available. Higher-order functions and closures are not part of this version. Includes are limited to host-registered modules and source libraries; arbitrary source files, packages, and dynamic loading are not supported.

The following features are not supported:

- Classes, methods, inheritance, interfaces, or operator overloading.
- Variable-length arrays, raw addresses, `void *`, or function pointers.
- Tuples or union types.
- User-defined generics, function overloading, function values, or anonymous functions.
- Global mutable state, source-file imports, packages, macros, or dynamic loading.
- Exceptions, threads, asynchronous syntax, or unrestricted system access.
- Raw address casts.

Keep reusable behavior in functions, represent related data with structures, and use mutable locals deliberately.
