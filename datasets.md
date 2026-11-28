[README.md](https://github.com/user-attachments/files/35519684/README.md)
[01-编程语言基础.md](https://github.com/user-attachments/files/35519687/01-.md)
[02-数学基础.md](https://github.com/user-attachments/files/35519673/02-.md)
[03-Transformer架构详解.md](https://github.com/user-attachments/files/35519676/03-Transformer.md)
[04-PyTorch框架.md](https://github.com/user-attachments/files/35519677/04-PyTorch.md)
[05-GPU硬件概论.md](https://github.com/user-attachments/files/35519678/05-GPU.md)
[06-集合通信基础.md](https://github.com/user-attachments/files/35519683/06-.md)
[完成度与校验.md](https://github.com/user-attachments/files/35519685/default.md)

# 1.写一段代码复现浅拷贝共享内层列表的问题，并分别用数据重构和深拷贝修复。
**先建立直觉**：浅拷贝像复印了文件夹的目录页，里面的文件还是同一批；深拷贝像把每个文件也重新复印一份。

**一步一步看**：
1. 先构造 `source=[[1],[2]]`，`shallow=source.copy()`。
2. 修改 `shallow[0].append(9)`，观察 `source` 也变了，证明内层共享。
3. 方式一：`[row.copy() for row in source]`，为每行新建列表。
4. 方式二：`copy.deepcopy(source)`，递归复制；再修改就不再影响原对象。

**零基础补充**：本题的“数据重构”针对已知的两层结构：`[row.copy() for row in source]` 创建新外层，也为每行创建新列表。它不是通用的任意深度深拷贝，但对这种规则结构更直观，也能避免复制不需要复制的对象。


```python
# [代码说明] 目的：复现浅拷贝共享内层列表，并演示两种修复方式。
#            输入：二维列表。
#            输出：修改浅拷贝/重建/深拷贝后的不同结果。

import copy


def show_fixes() -> None:
    # 原始二维列表：外层装内层列表
    source = [[1], [2]]
    # 浅拷贝：只复制外层，内层仍共享
    shallow = source.copy()
    # 改内层，原对象也会变
    shallow[0].append(9)
    assert source == [[1, 9], [2]]
    assert shallow == [[1, 9], [2]]
    print("after shallow inner mutation:", source)

    source = [[1], [2]]
    # 修复方式一：为每一行新建列表
    rebuilt = [row.copy() for row in source]
    rebuilt[0].append(9)
    assert source == [[1], [2]]
    assert rebuilt == [[1, 9], [2]]

    source = [[1], [2]]
    # 修复方式二：递归复制所有层
    deep = copy.deepcopy(source)
    deep[0].append(9)
    assert source == [[1], [2]]
    assert deep == [[1, 9], [2]]
    # 确认内外层都已是不同对象
    assert all(left is not right for left, right in zip(source, deep))
    print("rebuild and deepcopy: source stayed unchanged")
```
**易错点**：`source[:]`、`source.copy()` 和 `list(source)` 对本题都只是一层浅拷贝。深拷贝会复制更多对象，可能带来显著时间和内存成本；不应把它当成所有大型数据结构的默认修复。


# 2.实现带参数的 @retry(max_attempts=3) 装饰器，只捕获调用方指定的异常类型。

用户偏好:函数说明紧贴代码、逐行注释、通俗易懂。下面按这个风格来。

## 一、先理解:带参数的装饰器是"三层嵌套"

普通装饰器是两层:`装饰器(函数) → wrapper`。
带参数的装饰器多一层,用来先接收参数:

```
retry(参数)  →  decorator(函数)  →  wrapper(调用时的参数)
 第1层:收配置     第2层:收被装饰函数     第3层:真正执行,带重试逻辑
```

**比喻**:`@retry(max_attempts=3)` 先执行 `retry(max_attempts=3)`,得到一个"真正的装饰器",再用它去包装函数。

```python
@retry(max_attempts=3)
def f(): ...

# 等价于
f = retry(max_attempts=3)(f)
```

---

## 二、完整实现(逐行注释)

```python
import functools   # 提供 wraps,用来保留原函数的名字和文档
import time        # 提供 sleep,用于重试之间的等待


def retry(max_attempts=3, exceptions=(Exception,), delay=0):
    """
    参数:
        max_attempts: 最多尝试次数(包含第一次),至少为 1
        exceptions:   只捕获这些异常类型,传单个类或元组都可以
        delay:        两次尝试之间等待的秒数
    """
    # 如果调用方传的是单个异常类(如 ValueError),转成元组,
    # 因为 except 后面既能写单个类也能写元组,统一成元组更方便检查
    if isinstance(exceptions, type):
        exceptions = (exceptions,)

    # 参数检查:在装饰时就报错,而不是等到运行时
    if max_attempts < 1:
        raise ValueError("max_attempts 必须 >= 1")

    def decorator(func):                      # 第2层:接收被装饰的函数
        @functools.wraps(func)                # 保留 func 的 __name__、__doc__ 等
        def wrapper(*args, **kwargs):         # 第3层:接收调用时的任意参数
            for attempt in range(1, max_attempts + 1):   # attempt 从 1 数到 max_attempts
                try:
                    return func(*args, **kwargs)         # 成功就直接返回结果,结束
                except exceptions:                       # 只捕获指定的异常类型
                    if attempt == max_attempts:          # 已经是最后一次
                        raise                            # 原样抛出,保留原始异常和堆栈
                    if delay > 0:
                        time.sleep(delay)                # 等一会儿再重试
        return wrapper                        # 返回包装后的函数
    return decorator                          # 返回真正的装饰器
```

### 关键点解释

| 代码 | 作用 |
|---|---|
| `except exceptions:` | 只匹配指定类型(含子类)。其他异常**不会被捕获**,会立刻向外抛出,不重试 |
| `raise`(不带参数) | 重新抛出当前异常,保留原始堆栈,比 `raise e` 更好 |
| `functools.wraps(func)` | 否则被装饰函数的 `__name__` 会变成 `wrapper` |
| `*args, **kwargs` | 不管原函数有什么参数,都原样转发 |
| `range(1, max_attempts + 1)` | `max_attempts=3` 时尝试第 1、2、3 次 |

---

## 三、使用演示

```python
import random

calls = 0

# 只对 ConnectionError 和 TimeoutError 重试
@retry(max_attempts=3, exceptions=(ConnectionError, TimeoutError))
def fetch():
    global calls
    calls += 1
    print(f"第 {calls} 次尝试")
    if calls < 3:
        raise ConnectionError("网络断了")   # 前两次失败
    return "成功"

print(fetch())
# 第 1 次尝试
# 第 2 次尝试
# 第 3 次尝试
# 成功
```

**验证"只捕获指定类型"**:

```python
@retry(max_attempts=3, exceptions=ConnectionError)
def bad():
    print("执行")
    raise ValueError("参数错误")   # 不在指定范围内

bad()
# 执行                          ← 只执行一次,没有重试
# ValueError: 参数错误          ← 直接抛出
```

`ValueError` 通常是代码逻辑错误,重试没意义,所以不该被吞掉。

**全部失败的情况**:

```python
@retry(max_attempts=3, exceptions=ConnectionError)
def always_fail():
    raise ConnectionError("一直失败")

always_fail()   # 尝试 3 次后,抛出最后一次的 ConnectionError
```

---

## 四、设计上的几个选择

1. **默认 `exceptions=(Exception,)`**:方便但偏宽。你要求"只捕获调用方指定的类型",推荐调用时**总是显式传入**。如果想强制调用方必须指定,可以去掉默认值:

   ```python
   def retry(exceptions, max_attempts=3, delay=0): ...
   ```

2. **不要捕获 `BaseException`**:否则 `KeyboardInterrupt`(Ctrl+C)也会被重试吞掉。使用 `Exception` 或更具体的类型。

3. **支持不带括号的写法?** 我没支持,`@retry` 必须写成 `@retry()` 或 `@retry(...)`,这样更清晰,避免歧义。

---

## 五、可选扩展:指数退避

重试间隔逐次翻倍,避免短时间内反复冲击服务:

```python
# 把 time.sleep(delay) 改成:
time.sleep(delay * (2 ** (attempt - 1)))   # delay=1 时依次等待 1s、2s、4s...
```

---

## 总结

- 带参数的装饰器是**三层**:`retry(配置)` → `decorator(函数)` → `wrapper(调用)`。
- **只捕获指定异常**靠 `except exceptions:`,未列出的异常原样向外抛,不重试。
- **最后一次失败用 `raise`**,把原始异常交还给调用方。
- 用 `functools.wraps` 保留函数元信息。


# 3.分别用线程池和进程池执行 I/O 等待任务、纯 Python CPU 任务，记录并解释耗时差异。
## 一、先说结论

| 任务类型 | 线程池 | 进程池 | 谁更好 |
|---|---|---|---|
| I/O 等待(sleep 模拟) | 快 | 快,但启动开销稍大 | 线程池(更轻量) |
| 纯 Python CPU 计算 | **几乎没提速** | 接近按核数提速 | 进程池 |

原因只有一句话:**GIL(全局解释器锁)让同一时刻只有一个线程在执行 Python 字节码**。

- I/O 等待(`sleep`、网络、读文件)时线程会**释放 GIL**,别的线程可以接着跑,所以线程能并发。
- 纯 Python 计算时线程一直占着 GIL,多线程只能轮流跑,没有并行。
- 进程各自有独立的解释器和 GIL,可以真正同时用多个 CPU 核。

## 二、完整代码

```python
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
# ThreadPoolExecutor:线程池,多个线程共享一个进程的内存
# ProcessPoolExecutor:进程池,多个独立进程,各有自己的 GIL

TASKS = 8          # 任务个数
WORKERS = 4        # 池里的工人数(线程数或进程数)


def io_task(_):
    """模拟 I/O 等待:sleep 期间线程会释放 GIL"""
    time.sleep(1)               # 等 1 秒,相当于等网络响应
    return 1


def cpu_task(_):
    """纯 Python CPU 计算:一直占用 GIL"""
    total = 0
    for i in range(10_000_000):  # 一千万次循环
        total += i * i
    return total


def run(pool_cls, func, label):
    """用指定类型的池执行 TASKS 个任务,打印耗时"""
    start = time.perf_counter()                 # 高精度计时起点
    with pool_cls(max_workers=WORKERS) as pool: # with 结束时自动等待并关闭池
        # pool.map:把 func 依次应用到 range(TASKS) 的每个元素上,
        # 返回结果迭代器;用 list() 强制等所有任务完成
        list(pool.map(func, range(TASKS)))
    cost = time.perf_counter() - start
    print(f"{label:<22} {cost:6.2f} 秒")
    return cost


if __name__ == "__main__":   # 进程池必须有这行,否则子进程重新导入本文件时会无限创建进程(Windows/macOS 尤其重要)

    # 基线:串行执行,不用任何池
    start = time.perf_counter()
    for i in range(TASKS):
        io_task(i)
    print(f"{'I/O 串行':<22} {time.perf_counter() - start:6.2f} 秒")

    start = time.perf_counter()
    for i in range(TASKS):
        cpu_task(i)
    print(f"{'CPU 串行':<22} {time.perf_counter() - start:6.2f} 秒")

    print("-" * 36)
    run(ThreadPoolExecutor,  io_task,  "I/O  + 线程池")
    run(ProcessPoolExecutor, io_task,  "I/O  + 进程池")
    run(ThreadPoolExecutor,  cpu_task, "CPU  + 线程池")
    run(ProcessPoolExecutor, cpu_task, "CPU  + 进程池")
```

### 用到的函数说明

| 函数 / 语法 | 作用 |
|---|---|
| `time.perf_counter()` | 高精度计时器,两次相减得耗时 |
| `ThreadPoolExecutor(max_workers=N)` | 创建含 N 个线程的池 |
| `pool.map(func, iterable)` | 并发地对每个元素调用 `func`,按输入顺序返回结果 |
| `with ... as pool` | 离开代码块时自动 `shutdown(wait=True)`,等所有任务结束 |
| `if __name__ == "__main__":` | 只有直接运行本文件时才执行;子进程导入时跳过 |

## 三、典型结果(4 核机器,参考值)

```
I/O 串行                 8.01 秒
CPU 串行                 6.40 秒
------------------------------------
I/O  + 线程池            2.01 秒
I/O  + 进程池            2.10 秒
CPU  + 线程池            6.50 秒
CPU  + 进程池            1.80 秒
```

## 四、逐项解释耗时

### 1. I/O + 线程池:约 2 秒

8 个任务,每个等 1 秒,4 个线程同时等:

```
第 1 轮:任务 1~4 同时 sleep 1 秒
第 2 轮:任务 5~8 同时 sleep 1 秒
总计 ≈ 2 秒  (8 ÷ 4 × 1)
```

`sleep` 时线程让出 GIL,4 个线程的等待可以**重叠**。串行要 8 秒,提速约 4 倍,上限由线程数决定。线程数开到 8 就只要约 1 秒。

### 2. I/O + 进程池:约 2.1 秒

同样重叠等待,所以也约 2 秒,但略慢,因为:
- 启动进程比启动线程重(要创建新解释器)。
- 任务和结果要经过**序列化(pickle)**在进程间传输。

任务本身很轻时,这些额外开销就显得明显。所以 **I/O 任务用线程池更合适**。

### 3. CPU + 线程池:约 6.5 秒(几乎没提速)

4 个线程都想执行 Python 计算,但 GIL 同一时刻只放行一个:

```
线程A 跑 ─┐
线程B 等   ├─ 轮流持有 GIL,总工作量不变
线程C 等   │
线程D 等 ─┘
```

总计算量没有变,还多了线程切换和抢锁的开销,所以耗时**约等于串行,甚至略慢**。

### 4. CPU + 进程池:约 1.8 秒

每个进程有自己的 GIL,4 个进程分布在 4 个核上**真正并行**:

```
理想值 ≈ 6.4 ÷ 4 = 1.6 秒
实际 ≈ 1.8 秒(多出的 0.2 秒是进程启动和数据传输的开销)
```

提速上限约等于 **CPU 核数**,不会超过。

## 五、常见疑问

| 问题 | 回答 |
|---|---|
| 进程池为什么不总是更好? | 启动慢、占内存多、参数和返回值必须能被 pickle 序列化,小任务不划算 |
| 线程池跑 CPU 任务一定没用吗? | 对**纯 Python 代码**没用。如果调用的是释放 GIL 的 C 扩展(如 NumPy 的部分运算、`hashlib`),线程仍可能提速 |
| 进程数设多少? | CPU 任务通常等于核数(`os.cpu_count()`);I/O 任务线程数可以远大于核数 |
| 想看自己机器的核数 | `import os; print(os.cpu_count())` |
| Python 3.13+ 的自由线程版? | 实验性去掉 GIL 的构建,线程可真并行,但目前不是默认配置,这里不展开 |

## 六、怎么选(总结)

```
任务大部分时间在"等"(网络、磁盘、sleep)?
├─ 是 → ThreadPoolExecutor(轻量,够用)
└─ 否,在"算"(纯 Python 计算)
        └─ ProcessPoolExecutor(绕开 GIL,真并行)
```

**一句话**:等待型任务线程池最划算,计算型任务必须用进程池才能真正利用多核。

# 4.用 cProfile 分析一个脚本，找出累计耗时最高的三个函数；优化其中一个并重新测量。

**说明:我没有在你的机器上运行代码。文中的耗时是示意的参考值,你的数字会不同,但"谁最慢"的规律一致。**

另外,我之前的示例输出里有一处小错误。`strip` 和 `lower` 各被调用 10 万次,不是 20 万次。下面已改正。

---

## 一、要解决什么问题

程序慢,你不知道是哪一段慢。凭感觉猜经常猜错,所以要先**测量**,再优化:

```
① 用 cProfile 跑一遍 → ② 找出最慢的函数 → ③ 优化它 → ④ 重新测量,确认变快了
```

两种工具,分工不同:

| 工具 | 回答什么问题 |
|---|---|
| `cProfile` | **哪个函数**慢?(找位置) |
| 不开 profiler 的计时 | **整体快了多少**?(量效果) |

---

## 二、先认识 3 个指标

profile 结果里最重要的三列:

| 列 | 含义 | 比喻 |
|---|---|---|
| `ncalls` | 函数被调用了几次 | 工人搬了几趟 |
| `tottime` | 函数**自己**花的时间,不含它调用的别的函数 | 工人亲手干活的时间 |
| `cumtime` | **累计**时间,包含它调用的所有子函数 | 工人干活加上他指挥别人干活的总时间 |

看一个例子:

```python
def a():
    b()          # b 花 5 秒
    do_work()    # a 自己花 1 秒
```

- `a` 的 `tottime` = 1 秒
- `a` 的 `cumtime` = 6 秒(1 + b 的 5)

"累计耗时最高的函数"就是按 `cumtime` 排序。入口函数(如 `main`)的 `cumtime` 永远最大,因为它包含一切,所以分析时要**跳过入口函数**。

---

## 三、完整脚本(逐行注释)

任务:生成 10 万个单词,清洗后统计词频,取出现最多的前 3 个。`count_words_slow` 里埋了一个常见的性能问题。

```python
import cProfile              # 性能分析器:记录每个函数的调用次数和耗时
import pstats                # 把 cProfile 的记录整理、排序、打印
import random
import time
from collections import Counter   # 专门用来计数的字典


def generate_data(n=100_000):
    """生成 n 个带空格、大小写混乱的单词"""
    random.seed(0)                              # 固定随机种子,每次数据都一样,方便对比
    vocab = [f"Word{i}" for i in range(500)]    # 500 种不同的词:Word0 ~ Word499
    return [random.choice(vocab) + " " for _ in range(n)]
    # random.choice(列表):随机挑一个元素;末尾加空格是为了让清洗有事可做


def normalize(words):
    """清洗:去首尾空格并转小写"""
    result = []
    for w in words:
        result.append(w.strip().lower())    # strip() 去空白;lower() 转小写
    return result


def count_words_slow(words):
    """慢版本:对每种词,都从头扫一遍整个列表"""
    counts = {}
    for w in set(words):                    # set(words) 去重,得到 500 种词
        counts[w] = words.count(w)          # list.count(w):扫整个 10 万个元素,数 w 出现几次
    return counts
    # 总工作量:500 种词 × 10 万个元素 = 5000 万次比较


def count_words_fast(words):
    """快版本:只扫一遍"""
    return Counter(words)                   # 遍历一次,边走边计数


def top_n(counts, n=3):
    """取出现次数最多的 n 个词"""
    # counts.items() 得到 (词, 次数) 对
    # key=lambda kv: kv[1]:kv 就是一个 (词, 次数),kv[1] 取"次数"作为排序依据
    # reverse=True:从大到小
    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:n]


def main(count_func):
    """整个流程。count_func 是"统计函数",传哪个版本就用哪个"""
    words = generate_data()
    words = normalize(words)
    counts = count_func(words)
    return top_n(counts)


def profile(count_func, label):
    """用 cProfile 分析 main,打印累计耗时最高的几行"""
    pr = cProfile.Profile()         # 创建分析器
    pr.enable()                     # 开始记录
    main(count_func)
    pr.disable()                    # 停止记录

    print(f"===== {label} =====")
    stats = pstats.Stats(pr)        # 把记录交给 pstats 整理
    stats.strip_dirs()              # 去掉文件路径,输出更短
    stats.sort_stats("cumulative")  # 按累计耗时(cumtime)从高到低排
    stats.print_stats(8)            # 只打印前 8 行


def wall_time(count_func, repeat=3):
    """不开 profiler,只测真实耗时;跑几次取最小值,减少系统波动的影响"""
    best = float("inf")             # inf = 无穷大,作为"最小值"的初始值
    for _ in range(repeat):
        start = time.perf_counter()                 # 高精度计时起点
        main(count_func)
        best = min(best, time.perf_counter() - start)
    return best


if __name__ == "__main__":
    # 先确认两个版本结果一致,否则"快了但错了"没有意义
    words = normalize(generate_data())
    assert count_words_slow(words) == dict(count_words_fast(words)), "结果不一致!"

    profile(count_words_slow, "优化前")     # 第一步:找瓶颈
    profile(count_words_fast, "优化后")     # 第三步:看瓶颈有没有消失

    t1 = wall_time(count_words_slow)        # 第四步:用真实耗时量化效果
    t2 = wall_time(count_words_fast)
    print(f"真实耗时  优化前 {t1:.3f}s   优化后 {t2:.3f}s   提速 {t1 / t2:.1f} 倍")
```

不改代码也能分析任意脚本,用命令行:

```bash
python -m cProfile -s cumulative your_script.py
```

---

## 四、读懂优化前的结果(参考值)

```
   ncalls  tottime  cumtime  function
        1    0.002    1.350  main
        1    1.200    1.200  count_words_slow
        1    0.045    0.090  generate_data
   100000    0.030    0.045  choice
        1    0.020    0.035  normalize
   100000    0.008    0.008  strip
   100000    0.007    0.007  lower
```

**第一步:跳过 `main`。** 它是入口,累计时间等于总时间,没有分析价值。

**第二步:看剩下的前三名。**

| 排名 | 函数 | 累计耗时 | 占比 |
|---|---|---|---|
| 1 | `count_words_slow` | 约 1.20 秒 | 约 89% |
| 2 | `generate_data` | 约 0.09 秒 | 约 7% |
| 3 | `normalize` | 约 0.035 秒 | 约 3% |

**第三步:判断值不值得优化。** 第一名占约 89%,优化它收益最大。把第二、三名优化到 0,最多也只省 10% 左右。

**第四步:找原因。** `count_words_slow` 的 `tottime` 约等于 `cumtime`,说明时间花在**它自己**身上,不是调用别的函数。对照代码,就是 `words.count(w)` 在循环里重复扫描 10 万个元素,共 5000 万次比较。

---

## 五、优化:从 500 遍扫描改成 1 遍

```
优化前:每种词各扫一遍列表     → 扫 500 遍
优化后:Counter 扫一遍,边扫边计数 → 扫 1 遍
```

```python
# 优化前
for w in set(words):
    counts[w] = words.count(w)

# 优化后
Counter(words)
```

这类问题的本质是**算法选错了**:该用"一次遍历 + 字典计数",却用了"重复查找"。

优化后的结果(参考值):

| 指标 | 优化前 | 优化后 |
|---|---|---|
| 统计函数耗时 | 约 1.20 秒 | 约 0.012 秒(快约 100 倍) |
| 整体耗时 | 约 1.28 秒 | 约 0.14 秒(快约 9 倍) |
| 新的最大开销 | `count_words_slow` | `generate_data` |

**为什么统计函数快了 100 倍,整体只快 9 倍?** 因为 `generate_data`、`normalize` 没变,它们占了剩下的时间。整体提速被"没优化的部分"限制,这叫 **Amdahl 定律**。想继续优化,就再跑一次 profile,看新的排名。

---

## 六、为什么说"cProfile 本身有开销"

### 比喻

你想知道工人搬 1000 块砖要多久:

- **不带监工**:工人自己搬,秒表计时,得到真实时间。
- **带监工**:监工每搬一块砖就记一笔(开始时间、结束时间)。记账也要花时间,工人被拖慢了。

cProfile 就是这个监工。

### 它具体做了什么

每次函数**被调用**和**返回**时,cProfile 都会插入记账动作:

```
不开 profiler:   调用 f → 执行 f 的代码 → 返回

开了 profiler:   记录"f 开始"(读时钟、更新统计表)
                    ↓
                 执行 f 的代码
                    ↓
                 记录"f 结束"(再读时钟、更新统计表)
```

### 谁受影响大

开销**按调用次数**收费,不按代码长度:

| 代码 | 调用次数 | 受 profiler 影响 |
|---|---|---|
| `words.count(w)` | 只有 500 次,时间花在 C 内部的长循环里 | **小** |
| `w.strip()`、`w.lower()` | 各 10 万次,每次极短 | **大**,记账可能比函数本身还慢 |

所以开着 profiler 时,调用次数多的小函数被"放大"了,它们在排名里的占比会比真实情况偏高。

### 所以分工是

- **cProfile** 用来看**相对排名**:谁最慢、值不值得优化。
- **`wall_time`**(不开 profiler)用来看**真实耗时**和**提速倍数**。

不要用开着 profiler 时的时间去算提速倍数。比如 profile 下是 1.35 秒变 0.15 秒,而真实是 1.28 秒变 0.14 秒,倍数就不准了。

---

## 七、常见坑

| 问题 | 说明 |
|---|---|
| 把 `main` 当成瓶颈 | 入口函数的 `cumtime` 总是最大,要跳过它 |
| 只看 `cumtime` | 还要对照 `tottime`:`tottime` 高说明时间花在函数自己身上,`cumtime` 高但 `tottime` 低说明慢在它调用的子函数 |
| 用 profile 时间算提速 | 要用 `wall_time` 这类不开 profiler 的测量 |
| 只跑一次 | 系统有波动,多跑几次取最小值 |
| 优化后不核对结果 | 一定要先确认输出一致(脚本里的 `assert`) |
| 想知道函数里哪一行慢 | cProfile 只到函数粒度,需要 `line_profiler` 等工具 |
| 数据太小 | 数据量太小时,差距不明显,瓶颈也可能不是同一个 |

---

## 八、总结

```
1. cProfile 按 cumulative 排序  → 找累计耗时最高的函数(跳过 main)
2. 对照 tottime                 → 判断时间花在函数自己,还是子函数
3. 找原因并优化                 → 这里是 list.count 重复扫描,改成 Counter
4. 再 profile 一次              → 确认瓶颈消失,看新的排名
5. 用 wall_time 测真实耗时      → 得到可信的提速倍数(不开 profiler)
```

**一句话**:cProfile 负责告诉你"该改哪里",不开 profiler 的计时负责告诉你"改完到底快了多少"。

# 5.写一个持有文件句柄的 C++ RAII 类，禁用复制并支持移动。
用"借书证"的故事讲 RAII 文件类

这次不讲术语,只讲一个故事,再把故事对应到代码。

## 一、问题:文件打开了,必须关

打开文件就像**借了一本书**,用完必须还。手写容易忘:

```cpp
FILE* f = fopen("a.txt", "r");   // 借书
if (出错) return;                // 直接走了,忘了还书!
fclose(f);                       // 还书(根本没执行到)
```

**想法**:能不能让程序**自动还书**?可以。C++ 有一个规则:

> 一个对象**离开作用域**(走出 `{ }`)时,它的**析构函数**一定会自动运行。

所以把"还书"写进析构函数,就不会忘了。这就是 **RAII**。

## 二、最简版本:只会自动关

先不管复制、移动,只看最核心的:

```cpp
class File {
public:
    File(const char* path) {
        fp_ = fopen(path, "r");    // 构造函数:借书
    }
    ~File() {
        if (fp_) fclose(fp_);      // 析构函数(名字前有 ~):自动还书
    }
private:
    FILE* fp_;                     // 手里拿着的"书"
};

int main() {
    {
        File f("a.txt");   // 借书
        // ...随便用,中途 return 或出错都行
    }                      // 走出大括号,自动还书
}
```

到这里,你已经掌握了 RAII 的 90%。

## 三、新问题:如果有两个人拿着同一本书?

```cpp
File a("a.txt");
File b = a;      // 如果允许复制:a 和 b 手里是同一本书
```

结果:`a` 离开时还一次书,`b` 离开时**又还一次**。同一本书还两次,程序崩溃。

**解决**:禁止复制。

```cpp
File(const File&) = delete;              // 不许 File b = a;
File& operator=(const File&) = delete;   // 不许 b = a;
```

`= delete` 就是"这个操作不存在",谁敢写就编译报错。

## 四、又一个问题:我想把书**转交**给别人

禁了复制,但有时确实需要**换人拿**。比如函数里打开文件,要交给调用者。

**移动**就是"转交":我把书给你,**我手里就空了**。

```
移动前:  a ──拿着──> 书       b 空手
移动后:  a 空手       b ──拿着──> 书
```

对应代码:

```cpp
File(File&& other) noexcept {
    fp_ = other.fp_;        // ① 把对方手里的书拿过来
    other.fp_ = nullptr;    // ② 对方手里置空(很关键!)
}
```

**为什么第 ② 步关键?** 如果不置空,对方还以为自己拿着书,离开时又去还一次,又变成"还两次"。置空后,对方的析构函数看到 `fp_` 是空的,就什么都不做。

这也解释了析构函数里为什么要写 `if (fp_)`:被转交过的对象手里是空的,不该再还书。

## 五、语法小白话

| 写法 | 白话 |
|---|---|
| `File&& other` | "一个即将被搬空的对象",专门用来接收转交 |
| `nullptr` | "空",表示手里没书 |
| `noexcept` | "我保证转交过程不出错",标准容器才会放心用它 |
| `std::move(c)` | 只是喊一声"c,你可以被搬空了",真正搬的是上面的移动构造函数 |

## 六、完整代码

下面就是把前面几块拼起来,加上读写功能:

```cpp
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

class File {
public:
    // 借书:打不开就报错,保证"对象存在 = 文件已打开"
    File(const std::string& path, const char* mode)
        : fp_(std::fopen(path.c_str(), mode)) {
        if (!fp_) throw std::runtime_error("无法打开文件: " + path);
    }

    // 自动还书(手里有书才还)
    ~File() {
        if (fp_) std::fclose(fp_);
    }

    // 禁止复制:一本书只能一个人拿
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    // 转交(构造):接过对方的书,对方置空
    File(File&& other) noexcept : fp_(other.fp_) {
        other.fp_ = nullptr;
    }

    // 转交(赋值):先还掉自己手里的书,再接过对方的
    File& operator=(File&& other) noexcept {
        if (this != &other) {            // 排除"自己转交给自己"
            if (fp_) std::fclose(fp_);   // 自己手里原来的书先还掉
            fp_ = other.fp_;             // 接过新书
            other.fp_ = nullptr;         // 对方置空
        }
        return *this;
    }

    void write(const std::string& text) { std::fputs(text.c_str(), fp_); }
    bool is_open() const { return fp_ != nullptr; }

private:
    std::FILE* fp_ = nullptr;   // 手里的书,默认没有
};
```

## 七、使用:看一遍就懂

```cpp
int main() {
    File a("demo.txt", "w");
    a.write("hello\n");

    // File b = a;              // 编译错误:不许复制

    File b = std::move(a);      // 转交:a 空手,b 拿着
    // a.is_open() 是 false,b.is_open() 是 true

}   // 离开 main:b 自动还书;a 是空的,什么也不做。只还了一次
```

## 八、三个记忆点

1. **构造时借,析构时还**:不用手动关文件,也不会漏。
2. **禁复制**:同一本书不能两个人拿,否则还两次。
3. **移动 = 转交**:拿过来后,**一定把对方置空**。
