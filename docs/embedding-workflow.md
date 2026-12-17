# AgLang 嵌入式开发：Python 宿主驱动

在游戏引擎或 Agent 沙箱里，把 AgLang 当成由 Python 调用的决策模块。Python 决定什么时候调用、传什么数据、开放哪些能力；AgLang 负责计算，需要与外界通信时就调用宿主注册的函数。脚本不需要 `main`，也不依赖标准输入输出。

| 数据 | 接口 | 例子 |
| --- | --- | --- |
| 本次调用的输入 | Python 调用具名 AgLang 函数并传参 | 本帧观测、待排序数据 |
| 最终结果 | AgLang 入口函数的 `return` | 决策；多个字段用结构体返回，Python 收到 `dict` |
| 运行中通信 | AgLang 调用宿主注册的 `HostFunction` | 发日志、发事件、向宿主查询数据 |

## 最小可运行示例

在仓库根目录的 Python 环境中运行下面的代码。`<sandbox.h>` 对应 Python 注册的虚拟模块，不需要磁盘上的头文件。

```python
from aglang import AgError, AgRef, AgType, HostFunction, HostModule, compile

events: list[str] = []


def emit(text: AgRef | None) -> None:
    if text is None:
        raise AgError('emit requires a non-null string')
    events.append(text.read_cstr())


observation = AgType.struct('Observation')
sandbox = HostModule(structs={'Observation': {'position': AgType.int()}}, functions={
    'emit': HostFunction((AgType.parse('const char *'),), AgType.void(), emit),
})
program = compile('''
#include <sandbox.h>

struct Decision {
    int next_position;
    bool moved;
};

struct Decision step(struct Observation obs) {
    emit("step started");
    int position = obs.position;
    if (position >= 10) {
        return (struct Decision){position, false};
    }
    return (struct Decision){position + 1, true};
}
''', modules={'sandbox': sandbox})

step = program.function('step', params=(observation,), returns=AgType.struct('Decision'))
assert step({'position': 3}) == {'next_position': 4, 'moved': True}
assert events == ['step started']
```

`Observation` 的布局由 Python 注册，AgLang 直接使用；`Decision` 由 AgLang 定义，Python 直接收到字典。两端通过同一套类型规则传值，不需要序列化。示例把消息存到列表；接入沙箱时，换成宿主的事件发送函数即可。回调是同步执行的，Agent 能否在 `step` 返回前看到消息，取决于宿主是否即时转发。`HostFunction` 的参数和返回类型必须显式声明，Python 类型注解不能替代注册。

## 选择入口和状态模型

- **值传入、值返回**：用 `program.function(...)`。编译结果可以复用，每次调用使用新的临时 VM。跨帧状态可以由 Python 保存，下次作为参数传回。入口签名不能含指针（包括结构体里的指针），但 AgLang 内部和宿主回调仍可使用指针。
- **共享内存或持久状态**：由 Python 用 `with program.create_vm() as vm:` 持有 VM，再通过 `vm.function(...)` 绑定入口。用 `vm.alloc(...)` 或 `vm.array(...)` 创建 `AgRef`，在同一个 VM 中读写和复用。
- **独立运行**：`aglang.run(...)` 和 CLI 仍使用无参 `int main()`。这是另一种入口，不是嵌入式调用或通信的前提。

## 沙箱接入约定

- 在回调里先把需要转发的 `AgRef` 读成普通 Python 值，再放进队列。借用的引用可能随局部作用域结束或 VM 关闭而失效。
- 只注册脚本需要的能力。哪些事件允许发送、发给谁，以及输出配额，都由宿主管理。
- 不要在回调里重入正在执行的同一个 VM。让宿主在当前调用结束后调度下一次调用。
- 已发出的事件不会因后续抛出 `AgError` 而撤回。若只想在调用成功后发布，就先在宿主暂存，等函数正常返回再发送。

参见 [Python API](python-api.md)、[引擎逐帧调用示例](../examples/engine/engine_demo.py)和[共享缓冲区示例](../examples/memory/demo.py)。
