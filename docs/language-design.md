# AgLang User Guide

AgLang is a strongly typed, C-style language for writing decision logic in controlled virtual environments. Programs combine functions with structured data rather than classes and objects. AgLang has no pointers, inheritance, or manual memory management.

This guide covers the v0.1 language: `int`, `bool`, `str`, `List<T>`, structures, functions, local variables, and control flow.

## Contents

1. [A complete program](#a-complete-program)
2. [Source code](#source-code)
3. [Types](#types)
4. [Variables and scope](#variables-and-scope)
5. [Functions](#functions)
6. [Structures](#structures)
7. [Lists](#lists)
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
    List<int> visited;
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
    return AgentState {
        energy: clamp_energy(state.energy - cost),
        visited: state.visited
    };
}

int main() {
    let state: AgentState = AgentState {
        energy: 80,
        visited: [1, 2, 3]
    };
    let next: AgentState = spend_energy(state, 10);
    return next.energy;
}
```

The program returns `70` to its host. `spend_energy` returns a new state; it does not change the argument supplied by its caller.

Every program has exactly one `main` entry point. It accepts zero or one
parameter and must return a non-`void` value. Existing `int main()` programs
remain valid. A decision operator can instead transform structured state:

```c
struct State { int energy; }

State main(State state) {
    return State { energy: state.energy - 10 };
}
```

Input and output types need not be identical. Both may be any supported value
type. The host owns scheduling and persistence; each invocation starts a fresh
interpreter. The host can feed returned state into the next invocation or inject
observations between steps. Authorized host calls within a step remain supported;
external effects are not automatically rolled back or made deterministic.

Use `run(source, input=value)` in Python. Structures cross this entry boundary
as dictionaries (including nested structures), lists as lists, and primitives
as matching Python types. Every field is required; unknown fields, nulls,
implicit conversions, Boolean values for integer fields, and out-of-range
integers are rejected. Input and output are copied, with boundary work and
input allocations charged to the existing budgets. This differs from host
callbacks, which continue using named `HostStruct` values.

The CLI accepts `--input FILE` or `--input -` for JSON on standard input and
prints the return value as JSON. Input text is limited to 1,000,000 characters;
duplicate object keys and nonstandard JSON constants are rejected. A parameter
requires input; a parameterless entry rejects supplied input. The return value
is program data, not an operating-system process exit status.

## Source code

A v0.1 program is a single UTF-8 source file containing optional host-module imports and structure and function definitions. Executable statements belong inside functions. There are no top-level variables.

### Names

Identifiers start with an ASCII letter or underscore and continue with ASCII letters, digits, or underscores. Names are case-sensitive: `energy` and `Energy` are different names.

Use descriptive names such as `spend_energy` for functions and `AgentState` for structures. Capitalization is a style convention, not a type rule.

The following names are reserved:

```text
import struct let var if else while return true false int bool str void List
```

Built-in function names `str_len` and `list_len` cannot be redeclared.

### Comments and punctuation

```c
// A single-line comment.

/* A block comment
   spanning multiple lines. */
```

Block comments do not nest. Whitespace outside strings separates tokens but does not otherwise change meaning.

The Python host may supply explicitly authorized modules using `run(...,
modules={...})`. Such a program may import one by writing `import module_name;`
before its declarations. Imports do not load arbitrary files or Python modules:
an import succeeds only when its name was registered by the host. Imported
structure types and host-function signatures participate in static type
checking. Imported values are checked at runtime, and host failures terminate
execution with an error. Module registration is not itself permission to use a
module; the source must import it too.

Variable declarations, assignments, function-call statements, returns, and structure field declarations end with `;`. Function definitions, structure definitions, and control-flow blocks do not take a trailing semicolon. Braces are required around function bodies and `if`, `else`, and `while` bodies.

## Types

| Type | Values |
| --- | --- |
| `int` | Signed 64-bit integers |
| `bool` | `true` or `false` |
| `str` | Immutable UTF-8 text |
| `List<T>` | An immutable ordered sequence of elements of type `T` |
| A structure name | A value containing the structure's declared fields |

`void` marks a function that returns no value. It is not a value type and cannot be used for variables, parameters, fields, or list elements.

Types must match exactly. There are no implicit conversions, null values, uninitialized values, or default field values. In particular, an integer is not a Boolean and cannot be used directly as a condition.

```c
let count: int = 3;
let enabled: bool = true;
let label: str = "ready";
let samples: List<int> = [2, 4, 6];
```

### Integers

The `int` range is -9223372036854775808 through 9223372036854775807, inclusive. Integer literals use decimal digits; hexadecimal, binary, separators, and floating-point literals are not supported.

The minus sign is a unary operator. The direct spelling `-9223372036854775808` is accepted for the minimum integer; its positive magnitude is not a valid standalone `int` literal. Other out-of-range integer literals are compile-time errors.

### Value semantics

Assignments, arguments, and return values have value semantics. Reassigning one variable never changes another variable or a caller's argument. Strings, lists, and structure fields cannot be modified in place. A runtime may share storage internally without exposing aliases or addresses.

## Variables and scope

Use `let` for a binding that cannot be reassigned and `var` for one that can:

```c
let step: int = 2;
var total: int = 0;
total = total + step;
```

Both forms require an explicit type and an initializer. Assignment requires exactly the declared type. Assignment is a statement, not an expression: chained assignment and assignment inside conditions are not supported.

```c
let limit: int = 10;
// limit = 20;            // Error: immutable binding.
// var pending: int;      // Error: missing initializer.
// total = "complete";    // Error: incompatible type.
```

Each block creates a lexical scope. A local name is visible after its declaration until the end of its block. Names declared in a child block are not visible outside that block.

Duplicate declarations and shadowing of visible names are errors. Parameters are visible throughout the function body and cannot be reassigned. Local variables cannot hide parameters, functions, structure names, or built-in functions. Separate functions may use the same parameter and local variable names.

```c
int calculate() {
    var result: int = 0;
    {
        let adjustment: int = 5;
        result = result + adjustment;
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
names to these IDs before execution. Source functions, imported host functions,
and built-ins share an ID-indexed runtime function table; names are retained for
diagnostics, not runtime dispatch or host-function interception. These internal
IDs do not make functions first-class values and are not stable across programs.

Define a function before calling it from another function. A function may call itself; mutual recursion through later declarations is not supported. Recursion is subject to the host's call-depth limit.

```c
int factorial(int n) {
    if (n <= 1) {
        return 1;
    }
    return n * factorial(n - 1);
}
```

### Return values

Every path through a non-`void` function must return a value of its declared type. A final `return` or an `if`/`else` whose branches both return satisfies this requirement. Loops alone do not establish that a function always returns; put an explicit return after a loop when needed.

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
    let origin: Point = Point { x: 0, y: 0 };
    return squared_distance(origin);
}
```

Declare a structure before using its name as a type. A structure can contain primitives, lists, and previously declared structures. Direct and indirect recursive structure definitions are not supported, including recursion through a list.

Each field name must be unique within its structure. A structure literal supplies every field exactly once, with matching types. Fields in a literal may appear in any order; unknown, duplicate, or missing fields are errors. List and structure literals allow an optional trailing comma.

Read fields with `value.field`. Field assignment is not supported, even when the containing variable uses `var`. To update data, construct a new value:

```c
Point move_right(Point point, int distance) {
    return Point {
        x: point.x + distance,
        y: point.y
    };
}
```

Structures use nominal typing: two different structure declarations are different types even if all their fields have the same names and types. There are no methods, constructors, inheritance, access modifiers, or observable memory-layout guarantees.

## Lists

`List<T>` contains elements of one declared type. `T` may be `int`, `bool`, `str`, or a previously declared structure type. Directly nested lists such as `List<List<int>>` are not supported in v0.1. A structure used as an element may itself contain a list, provided its type definition is not recursive.

```c
let numbers: List<int> = [10, 20, 30];
let names: List<str> = ["Ada", "Lin"];
let empty: List<int> = List<int>[];
```

Use `List<T>[]` for an empty list. Bare `[]` is not valid, even when a surrounding declaration names the type. A nonempty literal derives its element type from its elements, which must all have exactly the same type.

Read an element with an `int` index. Indices start at zero:

```c
int sum(List<int> values) {
    var index: int = 0;
    var total: int = 0;
    while (index < list_len(values)) {
        total = total + values[index];
        index = index + 1;
    }
    return total;
}
```

A negative index or an index greater than or equal to the list length causes a runtime error. No element is returned after that error.

Lists do not support element assignment, slicing, concatenation, appending, deletion, or equality comparison. A `var` list binding can be reassigned to another list of the same type, but its existing elements cannot be modified.

## Strings

String literals use double quotes and may contain Unicode text:

```c
let greeting: str = "Hello";
let message: str = greeting + ", agent!";
let lines: str = "first\nsecond";
let quoted: str = "Say \"hello\"";
```

Supported escape sequences are:

| Escape | Meaning |
| --- | --- |
| `\\` | Backslash |
| `\"` | Double quote |
| `\n` | Newline |
| `\r` | Carriage return |
| `\t` | Tab |

Other escape sequences and raw line breaks inside a string literal are errors. Unicode characters can be written directly; Unicode escape syntax is not supported.

Use `+` to concatenate two strings. Other types are not automatically formatted as strings. Strings support `==` and `!=`, comparing the exact Unicode sequence without normalization or case folding. Strings do not support ordering comparisons, indexing, slicing, interpolation, or in-place modification.

`str_len` returns the number of UTF-8 bytes, not the number of displayed characters or Unicode scalar values.

## Expressions and operators

Expressions produce typed values. Operands, function arguments, and literal elements or fields are evaluated left to right in source order, except for short-circuit Boolean operators. A runtime error stops evaluation immediately.

### Precedence

The following table lists operators from highest to lowest precedence:

| Level | Operators | Operands |
| --- | --- | --- |
| Postfix | `f(...)`, `.field`, `[index]` | Function call, field access, list indexing |
| Unary | `!`, `-` | `bool` for `!`; `int` for `-` |
| Multiplicative | `*`, `/`, `%` | Two `int` values |
| Additive | `+`, `-` | Two `int` values; `+` also accepts two strings |
| Ordering | `<`, `<=`, `>`, `>=` | Two `int` values |
| Equality | `==`, `!=` | Matching comparable types |
| Logical AND | `&&` | Two `bool` values |
| Logical OR | `||` | Two `bool` values |

Binary operators at the same level associate left to right; unary operators associate right to left. Parentheses override precedence. Comparisons are not chained: write `low < value && value < high`, not `low < value < high`.

### Checked arithmetic

Integer arithmetic never silently wraps. Addition, subtraction, multiplication, and unary negation fail at runtime if the result is outside the `int` range.

Integer division truncates toward zero. Remainder follows that division rule:

```c
let quotient: int = -7 / 3;   // -2
let remainder: int = -7 % 3;  // -1
```

Division or remainder by zero is a runtime error. Both `-9223372036854775808 / -1` and `-9223372036854775808 % -1` are treated as arithmetic overflow errors. Negating the minimum integer also overflows. Out-of-range literal spellings are rejected before execution.

### Equality

`int`, `bool`, and `str` support equality with values of exactly the same type. A structure supports equality only if all its fields support equality; fields are compared by value. A structure containing a list, directly or through another structure, does not support equality. Lists never support equality in v0.1.

### Short-circuit conditions

`&&` evaluates its right operand only when the left operand is `true`. `||` evaluates its right operand only when the left operand is `false`.

```c
bool starts_with_zero(List<int> values) {
    return list_len(values) > 0 && values[0] == 0;
}
```

An empty list is safe in this example because the index expression is not evaluated.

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

Conditions must have type `bool`. The `else` branch is optional. Each branch has its own lexical scope. `if` is a statement, not a value-producing expression.

### Repetition

```c
int count_to(int limit) {
    var count: int = 0;
    while (count < limit) {
        count = count + 1;
    }
    return count;
}
```

`while` checks its condition before each iteration, so its body may execute zero times. The condition must be a `bool`. There are no `for`, `break`, or `continue` statements. Use a condition variable or return from the function to end a loop early. Infinite loops remain subject to execution limits.

## Built-in functions

The language provides two pure length functions:

| Call | Result |
| --- | --- |
| `str_len(text)` | UTF-8 byte length of a `str`, as `int` |
| `list_len(values)` | Number of elements in any supported `List<T>`, as `int` |

Both return zero for an empty value. Their arguments are checked statically. `list_len` accepts each supported list element type as a built-in operation; it does not enable user-defined generic functions or function overloading.

```c
int main() {
    let title: str = "agent";
    let flags: List<bool> = [true, false];
    return str_len(title) + list_len(flags);
}
```

This program returns `7`. There are no built-in printing, parsing, numeric conversion, file, network, clock, or random-number functions.

## Execution and errors

### Host integration

AgLang runs inside a host environment. The host supplies the source-loading and execution interface; this guide does not prescribe a command-line tool or installation command.

Environment interaction is available only through explicitly authorized host functions. The host publishes each function's name, parameter types, return type, and behavior. Such functions become available after their module is imported, cannot be redeclared, and are called using ordinary function-call syntax. Source code cannot declare or grant itself a host capability.

Host function arguments and returned values must match their published types. An unauthorized call, invalid host result, or failed host operation stops execution with an explicit error rather than supplying a default value. Host calls are not rolled back automatically: an earlier successful external operation may remain visible even if a later statement fails.

### Resource limits

The host controls execution-work and memory budgets, maximum call depth, and maximum string and list lengths. Language code cannot disable or increase those limits. Built-in operations, aggregate processing, and host interactions are subject to host resource policies as well as ordinary statements; a small source expression does not imply unbounded work is allowed.

Exceeding a limit terminates the current execution with a resource error. Programs should keep recursion shallow and avoid uncontrolled loops or repeated growth through string concatenation.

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
    let values: List<int> = [10];
    return values[1];
}
```

This program passes type checking but fails at runtime because index `1` is outside a one-element list. It does not return zero, a null value, or an empty element.

There are no language-level exception handlers or recovery expressions. Validate inputs and guard operations before executing them; runtime errors propagate to the host.

## Language boundaries

AgLang v0.1 uses a function-oriented style, not an object-oriented or purely functional model. Functions transform values; local `var` bindings and authorized host effects remain available. Higher-order functions and closures are not part of this version. Imports are limited to host-registered modules; arbitrary source files, packages, and dynamic loading are not supported.

The following features are not supported:

- Classes, methods, inheritance, interfaces, or operator overloading.
- Pointers, references, address arithmetic, or explicit allocation and deallocation.
- Floating-point numbers, character values, null, tuples, enums, or union types.
- User-defined generics, function overloading, function values, or anonymous functions.
- Global mutable state, source-file imports, packages, macros, or dynamic loading.
- Exceptions, threads, asynchronous syntax, or unrestricted system access.
- Implicit type conversions, compound assignments, increment/decrement, or bitwise operators.

Keep reusable behavior in functions, represent related data with structures, prefer `let`, and return new values instead of modifying shared data.
