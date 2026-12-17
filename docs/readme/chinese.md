# AGLang

AgLang 是一门面向虚拟环境的 **Agent Sandbox Language（智能体沙箱语言）**。它的出发点是让 Agent 能编写、测试和迭代决策逻辑，而不必让这些逻辑直接访问宿主环境。脚本能看到什么、能做什么，由宿主显式授权；Agent 可以用熟悉的 C 风格语法编写决策。

AgLang 致力于降低智能体决策逻辑的复杂度，使智能体演化更可靠：

- **无需智能体管理复杂的开发工具链**：智能体在平台提供的稳定执行环境中编写、测试和运行决策逻辑，无需安装编译器、切换语言版本或管理依赖与配置。这样可以避免智能体修改开发环境导致的工具链冲突，也避免代码回滚后与当前工具链或依赖环境不匹配。
- **轻量执行**：小型运行时降低启动、部署和执行开销。
- **执行可控**：通过明确的能力接口和资源限制，约束决策逻辑与环境的交互。
- **Python 与 AgLang 双向衔接**：既方便为 AgLang 配置与环境交互的 API，也方便在现有 Python 项目中嵌入 AgLang 决策逻辑。Python 在同一个 `HostModule` 中注册结构体和回调，然后直接调用 AgLang 的具名决策函数；AgLang 可以返回结构化结果，也可以在运行中回调 Python。不需要通过 `main`、命令行或 JSON 来回传输。
- **低成本恢复与回滚**：小而简单的执行环境减少需要跟踪和恢复的依赖、配置及运行状态，避免未知的环境变化。决策逻辑可以与稳定的执行上下文一同替换或回退，无需重建复杂的开发环境。
- **LLM友好**: 使用熟悉的 C-style 语法，同时保留静态类型、值语义和受控执行边界，降低模型把语言写成 C++/JavaScript 的概率。

## 使用文档

语法、类型、函数、结构体、数组及执行规则见英文版 [AgLang 使用指南](../language-design.md)。

## 性能实测

测试于 **2026 年 12 月 17 日**，环境为 **AMD Ryzen AI 7 H 450**、Windows 11、
64 位 CPython 3.12.8 和 GCC 16.1.0（`-O2`）。以下是该机器上的单线程实测，
不代表跨机器的性能保证。共采集 **80 个独立进程样本**：每条路径 5 轮计时，
每种内存规模和路径 3 轮内存测试，所有计算结果均通过校验。

四条路径分别显式选择 Python VM、Python 经 `AgCVM` / `ctypes` 调用 C VM、
C 宿主经原生 C API 调用 C VM，以及不经过 VM 的等效原生 C。
两种宿主调用 C VM 时使用**同一个动态库、相同的前端生成字节码和资源限制**，
不触发后端回退。C 宿主接收预先编译好的字节码。

### 执行时间

单位为**微秒／单次顶层调用（µs，越低越好）**，取 5 轮批次均值的中位数。
包含各路径的宿主分发、参数及结果转换开销，不包含源代码编译、VM 创建和首次预热调用。
每个计时批次以至少 80 ms 为目标；完整报告另列各轮波动范围。

| 工作负载 | Python VM | Python → C VM | C SDK → C VM | 原生 C `-O2` |
|---|---:|---:|---:|---:|
| 返回 `n + 1` | 5.7650 | 107.3705 | 101.9162 | 0.0018 |
| 求和：0 次循环 | 12.3287 | 161.8330 | 158.8016 | 0.0022 |
| 求和：100 次循环 | 910.4480 | 169.8103 | 156.6137 | 0.0211 |
| 求和：5,000 次循环 | 52,219.7000 | 351.7996 | 375.9859 | 1.4535 |
| 求和：50,000 次循环 | 475,450.5000 | 2,150.0553 | 2,056.9113 | 15.4693 |
| 分支计算：5,000 次循环 | 67,374.9500 | 478.1298 | 453.1012 | 3.3735 |
| 写入并求和 2,048 项局部数组 | 44,871.7000 | 403.5172 | 385.7227 | 1.4808 |
| 递归 `fib(12)`（465 次函数调用） | 5,765.8375 | 23,315.2750 | 24,427.9500 | 0.4209 |

50,000 次求和中，C SDK → C VM 约比 Python VM 快 **231 倍**，比原生 C 慢 **133 倍**。
短调用和递归的情况不同：`n + 1` 和 `fib(12)` 用例中 Python VM 更快。
两种宿主调用 C VM 的计算耗时差异处于本轮样本波动范围内。
原生 C 允许正常编译器优化，也不包含 VM 的安全检查和执行预算计量，
因此这些倍率比较的是完整执行路径。

### 进程内存

单位为 **MiB**，统计 **Windows 工作集（近似 RSS）**，每条路径和规模各使用 3 个全新进程，
取中位数。数值包含宿主、加载的运行时和数据。分配清零的有符号 64 位槽位后，
每隔 512 项写入一次，触碰紧凑数据的每个 4 KiB 页面；0 行表示 VM 已预热但尚未分配测试数据。

| 64 位槽位数量 | Python VM | Python → C VM | C SDK → C VM | 原生 C |
|---:|---:|---:|---:|---:|
| 0 | 22.55 | 28.29 | 8.47 | 3.88 |
| 1,000 | 22.60 | 28.41 | 8.47 | 3.88 |
| 100,000 | 24.18 | 29.06 | 9.23 | 4.65 |
| 200,000 | 24.10 | 29.95 | 10.00 | 5.41 |
| 1,000,000 | 30.24 | 35.99 | 16.10 | 11.51 |

同一个 C VM 改用 C 宿主后，总工作集减少约 **20 MiB**。分配 100 万个槽位时，
C SDK → C VM 和原生 C 相对各自预热基线均增加约 **7.64 MiB**。
Python 中的零值共享整数对象；本测试使用稀疏逐页写入，不等同于存满互不相同的 Python 整数，
也不能据此推导通用的单值内存开销。

[完整报告](../../benchmarks/results/20261217-full/REPORT.md)包含样本波动范围、私有提交内存、
分配／触碰页面／释放耗时及完整测试环境。
另附[原始样本](../../benchmarks/results/20261217-full/raw.json)和
[基准复现说明](../../benchmarks/README.md)。

## 运行解释器

需要 Python 3.10 或更高版本，无第三方依赖。在项目根目录运行：

```powershell
python -m aglang examples/basics/energy.ag
```

源文件使用 `.ag` 后缀，入口强制为无参数、返回整数的 `int main()`。上述示例输出 `70`。
环境状态和动作通过宿主注册并由 `#include` 引入的函数取得，不从 `main` 参数传入；宿主负责调度，
并在多次执行之间保存状态。结构体和数组仍可用于普通函数以及类型化宿主函数调用，
但不会跨越 `main` 的入口边界。

解释器先检查整个程序，再执行并以 JSON 输出 `main()` 的返回值；成功时进程退出码为 0，
语言错误或文件读取失败时向标准错误输出诊断并以 1 退出。

## 从 Python 调用 AgLang

| 场景 | 入口 | 内存生命周期 |
| --- | --- | --- |
| 执行完整程序 | `aglang.run(source)` | 每次执行 `int main()` 时创建临时 VM |
| 重复调用纯值接口 | `program.function(name)` | 编译一次，每次调用创建临时 VM，签名中不能含指针 |
| 跨帧保存状态或共享指针 | `vm.function(name)` | 宿主决定 VM 何时关闭，每次调用重新计算执行预算 |

嵌入式脚本可以省略 `main`。下面的例子用同一块内存累计两次调用的结果。

开发 Agent 沙箱或游戏逻辑时，参见 [Python 宿主驱动的嵌入式开发指南](../embedding-workflow.md)，了解如何调用具名函数以及通过宿主回调发送事件。

```python
import aglang

program = aglang.compile("void add(int *total, int n) { *total += n; }")
with program.create_vm() as vm:
    add = vm.function("add")
    total = vm.alloc("int")
    add(total, 19)
    add(total, 23)
    assert total.read() == 42
assert not total.valid
```

[引擎示例](../../examples/engine/engine_demo.py) 在循环外创建 `AgentState` 和 `Observation`。每帧 Python 用 `obs.write()` 更新观测，AgLang 的 `decide(AgentState *state, const Observation *obs)` 更新帧数和位置，必要时回调 Python 的 `can_move`。返回的 `Decision` 是独立的字典。

## 从 AgLang 调用 Python

Python 用 `HostFunction` 声明参数类型、返回类型和实现，再用 `HostModule` 一起公开函数和结构体。AgLang 通过一条 `#include` 就能使用两者，不需要重复定义 Python 已注册的结构体。下面的回调在局部变量有效时修改它。

Python 注册模块时使用 `modules={"tools": tools}`，键名不带 `.h`。AgLang 在文件顶层单独写一行 `#include <tools.h>`，末尾不加分号。重复包含只生效一次。编译器不读取磁盘文件。

`compile` 和 `run` 还接受 `libraries={"utils": 源码字符串}`，通过 `#include "utils.h"` 引入 AgLang 库。库可以定义结构体和函数，也可以包含其他库或宿主模块，但不能定义 `main`。按需加载，重复引用自动去重，循环引用会报错。

```python
from aglang import HostFunction, HostModule, AgType, run

def increment(ref):
    ref.write(ref.read() + 1)

ptr = AgType.parse("int *")
tools = HostModule({}, {"increment": HostFunction((ptr,), AgType.void(), increment)})
source = "#include <tools.h>\nint main() { int n = 41; increment(&n); return n; }"
assert run(source, modules={"tools": tools}) == 42
```

双向调用都用 `dict` 表示结构体，用 `list` 表示数组值，用 `AgRef` 表示指针，用 `None` 表示 `NULL` 或 `void` 返回值。结构体和数组按值复制，指针字段仍指向原对象。`program.function()` 的公开签名限制也适用于嵌套字段。

## 共享内存与回收

- `vm.alloc("T", count)` 分配并初始化指定数量的元素，默认一个。`vm.array("T", values)` 把非空列表复制到 VM。空输入可传 `None` 和长度 `0`，被调函数要先检查长度。
- `ref.read()` 和 `ref.write(value)` 读写目标。`ref[i]` 读写元素，`ref.offset(i)` 和 `ref.field(name)` 返回引用。`len(ref)` 给出剩余元素数，`ref.type` 给出目标类型，`ref.valid` 检查引用是否仍然有效。
- 只能在同一 VM 内使用类型匹配的有效引用。Python 用 `vm.free(ref)` 释放自己分配的基址，AgLang 用 `free(p)` 释放 `alloc(T)` 的结果。局部变量在作用域结束时失效，关闭 VM 后所有引用失效。
- 可选工具 `from aglang.arena import Arena` 提供 `with Arena(vm) as frame`。退出时它会释放 `frame.alloc()` 和 `frame.array()` 创建的剩余对象，即使中途抛出异常也会清理。需要跨帧保留的数据直接用 `vm.alloc()` 分配。

## 字符与文本

`char` 保存一个 0 到 255 的无符号字节。`char name[] = "你好"` 创建可写数组，`const char *name = "你好"` 指向只读字面量。`strlen(name)` 返回 6 个 UTF-8 字节，数组的 `sizeof(name)` 为 7，包含末尾的 `\0`。比较内容用 `strcmp(a, b) == 0`，指针的 `==` 比较地址。

Python 侧使用 `buf = vm.alloc("char", 7)` 分配空间，`buf.write_cstr("你好")` 写入文本，`buf.read_cstr()` 读回文本。缓冲区需要为终止符多留一个字节。空间不足会报错。

## Python 类型声明

`aglang.compile()` 返回 `AgProgram`。`aglang.run()` 和 `program.function()` 默认优先使用 C runtime；C 无法构建或翻译程序时回退到 Python runtime，C 已开始执行后的错误不会重试。`program.create_vm()` / `AgVM` 显式选择 Python，`AgCVM` 显式选择 C。宿主函数签名使用 `AgType`。`AgType.parse()` 接受不带变量名的类型，结构体名称在具体程序中校验。

```python
from aglang import AgType

rows = AgType.parse("const int (*)[4]")
assert rows == AgType.pointer(AgType.array(AgType.int(const=True), 4))
```

`vm.alloc("int[4]", 3)` 可直接分配三行四列的矩阵。声明数组形参时使用退化后的指针类型。

## 类型限定符

普通形参是可修改的局部副本。`const int *p` 允许移动指针，只能读取元素。`int *const p` 固定指针，允许修改元素。`const int *const p` 同时限制两者。`int const` 和 `const int` 等价。

`const` 结构体的字段和内嵌数组只读，指针字段指向的数据仍按该字段的声明决定是否可写。Python 注册 `const int *` 使用 `AgType.parse("const int *")`。回调收到的只读 `AgRef` 不能写入，但宿主保留的可写引用仍能更新数据。

## C 风格声明与控制流

支持 `int x, y = 2, *p = &x;`，未初始化的局部变量和省略的结构体字段自动清零。内层作用域允许遮蔽外层局部变量。可用 `typedef` 定义别名，用函数原型声明后续定义的函数。

```c
typedef struct { float x, y; } Point;
typedef enum { IDLE, MOVE = 0x10 } Action;
int score(Point p);
int score(Point p) { return (int)(p.x * 1.5f + p.y); }
```

支持 `switch`、`case`、`default`、`do ... while` 和函数内 `goto`。分支默认贯穿；case 共用词法作用域，跳过声明初始化的局部变量使用零值；跳出作用域会释放局部变量。标签在函数内唯一，跳转也参与返回路径检查。`float` 和 `double` 分别为 32 位、64 位，拒绝非有限值。

## 整数模型

采用固定 LP64 模型：`char`、`short`、`int`、`long`、`long long` 分别占 1、2、4、8、8 字节。原先需要 64 位的 `int` 接口请在两端改用 `int64_t` 或 `long`。`sizeof` 和 `strlen` 返回 `size_t`，指针差为 `ptrdiff_t`。固定位宽别名无需包含头文件。

有符号溢出报错，无符号整数运算按位宽回绕。Python 传入的整数必须在声明范围内。`AgType.integer(32, signed=False)` 对应 `uint32_t`。整数支持十六进制、前导零八进制和 `U`、`L`、`LL` 后缀。

## 表达式

赋值表达式返回写入后的值，支持 `a = b = 0`。前置 `++i` 返回新值，后置 `i++` 返回旧值。`*p++` 读取当前元素后移动指针，`(*p)++` 则修改指针指向的元素。

AgLang 从左到右求值。`a[i++] += n` 只计算一次下标。`flag ? x : y` 接受数值和指针作为条件，只执行选中的分支。逗号表达式可以用于 `for` 的更新部分，例如 `i++, j--`。位运算和移位支持对应的复合赋值，移位次数必须非负且小于左操作数提升后的位宽。

## 定长数组和指针

```c
int sum(int a[], int count) {
    int total = 0;
    for (int i = 0; i < count; i++) { total += a[i]; }
    return total;
}

int main() {
    int a[] = {10, 20, 12};
    return sum(a, sizeof(a) / sizeof(a[0]));
}
```

- `int a[4]` 自动清零，`int a[4] = {1, 2}` 补齐两个零。多维数组可写 `int m[][3] = {{1}, {2}}`。维度可以使用整数常量表达式，例如 `int b[sizeof(a) / sizeof(a[0])]`，暂不支持变长数组。
- `int m[][3] = {1, 2, 3, 4}` 按行填充两行，最后两个元素为零。`int a[] = {[2] = 10, 20}` 推断长度为 4，也可以用 `[1][2] = 10` 指定多维下标。
- `int (*p)[3] = m` 指向一行，`p + 1` 前进一行。`int *p[3]` 则是包含三个指针的数组。
- `int *p = (int[]){1, 2, 3}` 指向可写的数组复合字面量。离开所在代码块后，该指针和借用该数组的 `AgRef` 都会失效。
- 函数参数 `int a[]` 和 `int a[4]` 都按 `int *a` 处理。请在调用方计算长度并传入。函数内的 `sizeof(a)` 只返回指针大小。`sizeof` 使用 VM 定义的逻辑字节数。
- `int *p = a` 等同于 `int *p = &a[0]`。指针按元素偏移，允许用 `&a[N]` 指向长度为 `N` 的数组末尾后一位以便比较，解引用时仍检查边界。数组不能整体赋值或直接返回。
- Python 注册数组参数使用 `AgType.parse("int *")`，调用时传入 `AgRef`。结构体内的 `int a[4]` 使用 `AgType.parse("int[4]")`，对应恰好四个元素的 Python 列表。

## 运行示例与测试

从仓库根目录运行以下离线示例。

| 命令 | 用途 |
| --- | --- |
| `python -m aglang examples/basics/state.ag` | 结构体和数组值，输出 `70` |
| `python -m aglang examples/basics/linked_list.ag` | 链表分配和释放，输出 `42` |
| `python -m examples.engine.engine_demo` | 连续三帧决策，到达位置零后充电 |
| `python -m examples.memory.demo` | 双向共享缓冲区，累计结果为 `42` |
| `python -m examples.react.react_demo` | 使用脚本模拟模型，查询开放时间和票价 |

完整测试包含 LLM 示例，需要安装它的可选依赖。测试使用模拟响应和本地 HTTP 服务，无需 API 密钥。

```powershell
python -m pip install -r examples/llm/requirements-llm.txt
python -m unittest -v
```

如需真实模型调用，在环境中设置 `DEEPSEEK_API_KEY` 后任选以下命令。它们会向外部服务发送请求，可能产生费用。

```powershell
python -m examples.llm.aglang_llm examples/llm/llm.ag
python -m examples.react.react_demo --live
```

执行预算限制解释器的工作量和分配量。宿主回调是受信任的 Python 代码，网络、文件和超时策略由宿主负责。运行不受信任的脚本时应另行隔离进程。详见 [Python 接口指南](../python-api.md) 和[语言规范](../language-design.md)。
