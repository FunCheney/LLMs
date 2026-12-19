记忆系统（Memory）作为框架的核心基础设施，和 Model、Tool、Agent、Runtime 处于同一层级。

记忆系统用来解决如下问题：

- 连续性：Agent 能够跨会话、跨任务继续工作。
- 个性化：Agent 能逐渐了解用户的偏好和习惯。
- 经验积累：Agent 能从过去的成功和失败中学习。
- 上下文管理：在有限的 Context Window 中提供最有价值的信息。
- 协作：多个 Agent 能够共享知识，同时保持各自的记忆边界。

在设计上借鉴人类认知科学中的记忆分类，但在工程实现上保持简单、可控、可插拔。

### 一、整体架构

```mermaid
flowchart TB
    User[User] --> Agent[Agent Runtime]

    Agent --> Context[Context Manager]
    Context --> LLM[LLM]
    LLM --> Action[Action / Tool]
    Action --> Agent

    Context <--> Memory[Memory Manager]

    subgraph MemorySystem[Memory System]
        Memory --> WM[Working Memory<br/>工作记忆]
        Memory --> EM[Episodic Memory<br/>情景记忆]
        Memory --> SM[Semantic Memory<br/>语义记忆]
        Memory --> PM[Procedural Memory<br/>程序性记忆]

        Memory --> Retrieval[Retrieval Engine<br/>检索引擎]
        Memory --> Consolidation[Consolidation<br/>记忆整合]
        Memory --> Forgetting[Forgetting<br/>遗忘机制]
    end

    Agent --> Event[Event Stream]
    Event --> Memory

    WM --> Store[Storage Layer]
    EM --> Store
    SM --> Store
    PM --> Store

    Store --> KV[KV Store]
    Store --> SQL[Relational DB]
    Store --> Vector[Vector DB]
    Store --> Graph[Graph DB]
```

明确区分三个概念。

| 概念 | 职责 |
|---|---|
| State | Agent 当前执行到哪里了 |
| Memory | Agent 从过去保留了什么信息 |
| Context | Agent 在这一次推理时能够看到什么 |

这三个概念很容易被混在一起，尤其是开发初期。

例如，一个 Agent 拥有 10 万条历史记忆，当前任务有 20 个执行步骤，而本次模型调用可能只需要其中 5 条记忆和最近 3 个步骤。

Memory 负责保存和检索，Context Manager 负责选择和组装，Runtime 负责执行。

### 二、记忆的四种类型
从信息的用途来划分记忆类型。

| 记忆类型 | 英文 | 存储内容 | 生命周期 |
|---|---|---|---|
| 工作记忆 | Working Memory | 当前目标、计划、中间结果 | 当前任务 |
| 情景记忆 | Episodic Memory | 历史事件、执行过程、任务结果 | 中长期 |
| 语义记忆 | Semantic Memory | 事实、知识、用户偏好 | 长期 |
| 程序性记忆 | Procedural Memory | 方法、策略、操作经验 | 长期 |

#### 2.1 工作记忆（Working Memory）

工作记忆负责维护 Agent 当前正在处理的事情。

例如用户要求 Agent 分析一个代码仓库。

```python
class WorkingMemory(BaseModel):
    goal: str
    plan: list[Step]
    current_step: int
    observations: list[Observation]
    artifacts: dict[str, Any]
    constraints: list[str]
    pending_questions: list[str]
```

实际内容可能是：

```json
{
  "goal": "分析项目中的性能瓶颈",
  "plan": [
    "分析项目结构",
    "定位核心调用链",
    "检查数据库查询",
    "生成优化建议"
  ],
  "current_step": 2,
  "observations": [
    "项目使用 FastAPI",
    "数据库使用 PostgreSQL",
    "订单查询存在 N+1 问题"
  ],
  "constraints": [
    "不修改现有代码"
  ]
}
```

它有几个特点：

- 高频读写。
- 支持结构化更新。
- 支持 Snapshot 和任务恢复。
- 任务结束后可以清理或归档。
- 必要时可以持久化。

我会让 Working Memory 与 Runtime State 紧密集成，避免两边重复维护执行进度。

#### 2.2 情景记忆（Episodic Memory）

情景记忆记录 Agent 曾经经历过什么。

例如：

```json
{
  "type": "episodic",
  "task": "优化订单查询性能",
  "situation": "订单列表接口响应耗时过长",
  "actions": [
    "检查 SQL 日志",
    "发现 N+1 查询",
    "使用 selectinload 优化"
  ],
  "outcome": "success",
  "result": "响应时间从 2.3s 降低到 180ms",
  "timestamp": "2026-12-01T10:00:00+08:00"
}
```
当 Agent 下次遇到类似的问题时，就可以检索这段经历。

这里保留两种粒度的数据：
- 原始事件：消息、工具调用、执行结果、用户反馈。
- 情景摘要：从一次完整经历中提取的关键过程和结果。
原始事件用于追溯、调试和重新处理，情景摘要用于日常检索。

#### 2.3 语义记忆（Semantic Memory）

语义记忆记录 Agent 知道什么。

例如

```text
用户偏好使用中文交流。
用户主要使用 Python 开发。
当前项目使用 PostgreSQL。
当前项目的测试框架是 pytest。
用户倾向于使用组合而非继承。
```
尽可能让这类记忆结构化。

```json
{
  "type": "semantic",
  "subject": "user:10001",
  "predicate": "preferred_language",
  "object": "zh-CN",
  "confidence": 1.0,
  "source": "explicit_user_statement",
  "valid_from": "2026-12-01"
}
```

这样做的一个重要原因是方便处理记忆更新和冲突。

例如：
```text
12 月 1 日：用户喜欢使用 Poetry。
12 月 10 日：用户说以后统一使用 uv。
```
系统应该知道旧偏好已经失效，同时保留必要的历史关系。

如果只是把两句话分别存入向量数据库，检索时很可能同时返回两条互相冲突的信息。


#### 2.4 程序性记忆（Procedural Memory）
这是 Agent 框架非常值得投入的一个方向。

它记录 Agent 知道如何做一件事情。

例如 Agent 经过多次任务后总结出了一套排查数据库性能问题的方法。

```yaml
name: diagnose_database_performance

trigger:
  - 数据库查询缓慢
  - 接口响应时间异常

preconditions:
  - 可以访问数据库查询日志

steps:
  - 收集慢查询记录
  - 检查查询执行计划
  - 检查是否存在 N+1 查询
  - 检查索引使用情况
  - 验证优化前后的性能差异

success_criteria:
  - 查询耗时降低
  - 查询结果保持一致

statistics:
  attempts: 12
  successes: 10
```

这类记忆可以逐步演化

```text
历史经历
   ↓
经验总结
   ↓
可复用策略
   ↓
Workflow
   ↓
Skill
```
这也是我理解的 Agent 持续学习的一种工程实现方式，可以在不更新模型权重的情况下积累经验。

当然，自动总结出来的策略需要经过验证和版本管理，尤其是能够触发工具执行的策略。


### 三、记忆的作用域（Scope）

记忆类型解决的是“记住什么”，作用域解决的是“谁可以使用”。

我会将这两个维度独立设计。
```mermaid
flowchart TD
    Tenant[Tenant Memory<br/>租户记忆]
    Tenant --> Workspace[Workspace Memory<br/>工作空间记忆]
    Tenant --> User[User Memory<br/>用户记忆]

    Workspace --> Project[Project Memory<br/>项目记忆]
    Project --> Team[Team Memory<br/>团队共享记忆]
    Team --> AgentA[Agent A Memory]
    Team --> AgentB[Agent B Memory]

    User --> Session[Session Memory<br/>会话记忆]
    Session --> Task[Task Memory<br/>任务记忆]
```

| Scope | 示例 |
|---|---|
| Tenant | 公司内部规范 |
| Workspace | 工作空间中的共享知识 |
| Project | 当前项目的架构、技术选型 |
| User | 用户的个人偏好 |
| Team | 多 Agent 共享的研究结果 |
| Agent | 某个 Agent 独有的经验 |
| Session | 当前对话的上下文 |
| Task | 当前任务的中间结果 |

实际实现中，我会使用 Namespace 和访问控制策略来组合这些作用域，避免把它们限制成严格的树状继承关系。

```python
@dataclass
class MemoryScope:
    tenant_id: str
    user_id: str | None = None
    workspace_id: str | None = None
    project_id: str | None = None
    agent_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
```
例如一个 Coding Agent 可以同时读取：

```text
用户的个人偏好
    +
当前项目的架构知识
    +
团队共享的开发规范
    +
自身积累的编程经验
    +
当前任务的工作记忆
```
读取时必须先完成权限过滤，再进行相关性检索。尤其是在多租户和多 Agent 场景下。


#### 四、统一的记忆数据模型

底层我会定义一个统一的 MemoryRecord，各种记忆通过不同的 Payload 扩展。

```python
from datetime import datetime
from enum import StrEnum
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryType(StrEnum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    DELETED = "deleted"


T = TypeVar("T")


class MemoryRecord(BaseModel, Generic[T]):
    id: str = Field(default_factory=lambda: uuid4().hex)

    # 分类与归属
    type: MemoryType
    scope: MemoryScope

    # 内容
    content: str
    payload: T
    tags: list[str] = Field(default_factory=list)

    # 记忆属性
    importance: float = Field(default=0.5, ge=0, le=1)
    confidence: float = Field(default=1.0, ge=0, le=1)

    # 来源与关联
    source_ids: list[str] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)
    supersedes: str | None = None

    # 生命周期
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    expires_at: datetime | None = None

    access_count: int = 0
    version: int = 1
    status: MemoryStatus = MemoryStatus.ACTIVE

    metadata: dict[str, Any] = Field(default_factory=dict)
```

这里有几个字段我认为非常重要。

| 字段 | 作用 |
|---|---|
| importance | 这条记忆有多重要 |
| confidence | 这条记忆有多可信 |
| source_ids | 这条记忆是从哪里来的 |
| supersedes | 这条记忆替代了哪条旧记忆 |
| expires_at | 这条记忆什么时候失效 |
| last_accessed_at | 最近什么时候使用过 |
| version | 支持并发更新与版本管理 |

重要性、可信度、相关性是三个独立的概念。

一条信息可能非常重要，但可信度很低。也可能非常可信，但与当前任务完全无关。

另外，我不会把 Embedding 直接放进核心 MemoryRecord。Embedding 属于索引层，可以根据模型变化重新构建。

### 五、记忆的写入机制

不会让 Agent 把所有对话内容直接写入长期记忆。

记忆写入本身应该是一个独立的处理流程。

```mermaid
flowchart LR
    A[Message / Event] --> B[记忆候选提取]
    B --> C[敏感信息过滤]
    C --> D[价值评估]
    D --> E[相似记忆检索]
    E --> F{记忆决策}

    F -->|ADD| G[新增]
    F -->|UPDATE| H[更新]
    F -->|MERGE| I[合并]
    F -->|INVALIDATE| J[失效]
    F -->|IGNORE| K[忽略]

    G --> L[持久化与索引]
    H --> L
    I --> L
    J --> L
```

#### 5.1 两种写入方式
显式记忆
用户或者开发者明确要求记住某些内容。

```python
await memory.remember(
    content="用户希望所有回答都使用中文",
    type=MemoryType.SEMANTIC,
    scope=user_scope,
    importance=0.9,
)
```
例如用户说：
记住，以后我的 Python 项目都使用 uv 管理依赖。

这类记忆可以立即写入，并且具有较高的来源可信度。

隐式记忆

Agent 自动从事件中提取有价值的信息。

```python
await memory.observe(
    event=TaskCompleted(
        task_id="task_001",
        result=result,
        feedback=feedback,
    )
)
```
例如：
- 用户多次纠正 Agent 的代码风格。
- Agent 发现某个项目特有的目录结构。
- 某种解决方案连续多次成功。
- 某个工具在特定环境下经常失败。

隐式记忆可以异步处理，避免增加主推理链路的延迟。

#### 5.2 记忆写入决策

我会把写入决策定义成一种明确的操作。

```python
class MemoryOperation(StrEnum):
    ADD = "add"
    UPDATE = "update"
    MERGE = "merge"
    INVALIDATE = "invalidate"
    IGNORE = "ignore"
```
| 已有记忆 | 新信息 | 操作 |
|---|---|---|
| 用户喜欢 Python | 用户喜欢 Python | IGNORE |
| 用户使用 Python | 用户还使用 Go | ADD |
| 用户喜欢 Poetry | 用户现在改用 uv | UPDATE |
| 用户喜欢简洁回答 | 用户希望少一些废话 | MERGE |
| 项目使用 MySQL | 项目已迁移至 PostgreSQL | INVALIDATE + ADD |

这部分可以采用规则与 LLM 相结合的方式。

对于结构化事实，优先使用确定性规则。对于自然语言偏好、经验总结等内容，再使用 LLM 判断。

### 六、记忆的检索机制

这是整个系统最影响 Agent 实际效果的地方之一。

我会采用混合检索（Hybrid Retrieval）。

```mermaid
flowchart TD
    Query[当前任务与查询] --> Filter[权限与作用域过滤]

    Filter --> Vector[语义向量检索]
    Filter --> Keyword[关键词检索]
    Filter --> Structured[结构化查询]
    Filter --> Time[时间检索]
    Filter --> Graph[关联关系检索]

    Vector --> Fusion[候选结果融合]
    Keyword --> Fusion
    Structured --> Fusion
    Time --> Fusion
    Graph --> Fusion

    Fusion --> Rank[重排序]
    Rank --> Dedup[去重与冲突处理]
    Dedup --> Budget[Token 预算分配]
    Budget --> Context[Context Manager]
```

#### 6.1 不同类型的记忆使用不同检索策略
| 记忆类型 | 优先检索方式 |
|---|---|
| Working | 精确读取、状态查询 |
| Episodic | 向量检索、时间检索、关键词检索 |
| Semantic | 结构化查询、向量检索、关系查询 |
| Procedural | 任务匹配、前置条件匹配、历史成功率 |

例如用户问： 上次我们是怎么解决这个问题的？

这里时间关系和情景记忆会比较重要。

用户问： 按照我的习惯创建一个 Python 项目。

这里应该优先查询用户偏好和程序性记忆。

#### 6.2 记忆评分
初期我会使用一个可配置、可解释的评分公式。

$$
\ Score(m,q) = w_r R(m,q) + w_i I(m) + w_t T(m) + w_c C(m) + w_u U(m)\
$$
其中：

| 因子 | 含义 | 示例权重 |
|---|---|---:|
| R | 与当前任务的相关性 | 0.45 |
| I | 重要性 | 0.20 |
| T | 时间新鲜度 | 0.15 |
| C | 可信度 | 0.15 |
| U | 历史使用价值 | 0.05 |

时间衰减可以使用半衰期模型。
$$
\
T(m)=2^{-\frac{\Delta t}{h}}
\
$$
不同记忆可以设置不同的半衰期。

| 记忆 | 示例半衰期 |
|---|---:|
| 临时环境信息 | 1 天 |
| 普通任务经历 | 30 天 |
| 项目知识 | 90 天 |
| 用户长期偏好 | 365 天 |
| 用户明确要求永久保留的信息 | 不衰减 |

这些权重和时间都是初始配置，后续需要通过实际任务评测调整。

对于已失效、无权限或已被替代的记忆，应该在评分前过滤。

#### 6.3 Token 感知的检索

提供这样的接口：

```python
memories = await memory.recall(
    query="创建一个新的 Python 项目",
    scope=scope,
    types=[
        MemoryType.SEMANTIC,
        MemoryType.PROCEDURAL,
    ],
    max_tokens=3000,
    min_score=0.6,
)
```

而普通的 top_k=10 只能控制记忆数量，很难控制实际上下文开销。

最终选择记忆时，还需要考虑：
- 信息价值。
- Token 成本。
- 信息重复程度。
- 记忆之间的依赖关系。
- 不同记忆类型的覆盖程度。

### 七、记忆整合与遗忘机制
我会给 Memory System 增加一个后台运行的 Consolidator（记忆整合器）。

它类似于人类在休息过程中整理记忆的机制。
```mermaid
flowchart TD
    A[原始事件] --> B[情景记忆]

    B --> C[Reflection<br/>反思]
    C --> D[提取事实]
    C --> E[总结经验]

    D --> F[语义记忆]
    E --> G[程序性记忆]

    F --> H[合并与冲突消解]
    G --> I[验证与策略优化]

    B --> J[压缩与归档]
    H --> K[长期记忆]
    I --> K
```

#### 7.1 Reflection（反思）

一次任务完成后，可以让系统回答以下问题：

1. 这次任务解决了什么问题？
2. 哪些操作有效？
3. 哪些操作失败了？
4. 为什么失败？
5. 是否发现了新的事实？
6. 有没有可以复用的方法？
7. 是否需要修正已有记忆？

例如：

```text
第一次经历：
使用某个接口失败，发现需要分页。

第二次经历：
获取大量数据时再次需要分页。

第三次经历：
使用分页成功获取所有数据。
```
整合后可以形成：
```text
语义记忆：
该接口单次最多返回 100 条记录。

程序性记忆：
获取该接口的完整数据时，使用分页迭代。
```
每条总结都应该关联原始证据，避免模型将一次偶然经历泛化为永久规则。

#### 7.2 遗忘（Forgetting）

我会支持几种不同的遗忘机制。

| 机制 | 说明 |
|---|---|
| TTL | 到达指定时间后失效 |
| Decay | 随时间降低检索优先级 |
| Compression | 将大量相似记忆压缩为摘要 |
| Supersession | 使用新记忆替代旧记忆 |
| Archiving | 将低价值记忆转移到归档层 |
| Explicit Delete | 用户主动要求删除 |

需要特别区分检索降权、归档和物理删除。

当用户要求真正忘记某项信息时，还需要处理相关的向量索引、缓存、摘要和由它派生出的其他记忆

### 八、框架层面的接口设计

一个通用 Python Agent 框架，我会采用组合式设计。

```mermaid
classDiagram
    class MemoryManager {
        +remember()
        +recall()
        +observe()
        +forget()
        +consolidate()
    }

    class MemoryStore {
        <<interface>>
        +put()
        +get()
        +update()
        +delete()
        +search()
    }

    class MemoryExtractor {
        <<interface>>
        +extract()
    }

    class MemoryPolicy {
        <<interface>>
        +decide()
    }

    class MemoryRetriever {
        <<interface>>
        +retrieve()
    }

    class MemoryRanker {
        <<interface>>
        +rank()
    }

    class MemoryConsolidator {
        <<interface>>
        +consolidate()
    }

    MemoryManager --> MemoryStore
    MemoryManager --> MemoryExtractor
    MemoryManager --> MemoryPolicy
    MemoryManager --> MemoryRetriever
    MemoryManager --> MemoryRanker
    MemoryManager --> MemoryConsolidator
```

核心接口可以设计得非常简单。

```python
from typing import Protocol


class Memory(Protocol):

    async def remember(
        self,
        content: str,
        *,
        scope: MemoryScope,
        type: MemoryType,
        **kwargs,
    ) -> MemoryRecord:
        """显式写入记忆。"""
        ...

    async def recall(
        self,
        query: str,
        *,
        scope: MemoryScope,
        types: list[MemoryType] | None = None,
        max_tokens: int = 2048,
        **kwargs,
    ) -> list[MemoryRecord]:
        """检索相关记忆。"""
        ...

    async def observe(
        self,
        event: Event,
    ) -> None:
        """观察运行时事件，提取隐式记忆。"""
        ...

    async def forget(
        self,
        memory_id: str,
        *,
        scope: MemoryScope,
    ) -> None:
        """遗忘指定记忆。"""
        ...

    async def consolidate(
        self,
        scope: MemoryScope,
    ) -> None:
        """整合已有记忆。"""
        ...
```
开发者可以根据自己的需求进行组装。
```python
memory = MemoryManager(
    store=PostgresMemoryStore(),
    extractor=LLMMemoryExtractor(model=model),
    policy=DefaultMemoryPolicy(),
    retriever=HybridRetriever(
        vector=VectorRetriever(),
        keyword=BM25Retriever(),
    ),
    ranker=WeightedMemoryRanker(),
    consolidator=ReflectionConsolidator(),
)
```

也可以只使用一个简单的实现。

```python
memory = InMemoryMemory()
```
或者替换成外部记忆服务。

```python
memory = ExternalMemoryAdapter(client=client)
```

框架使用者不需要关心底层存储和检索细节。

### 九、如何与 Agent Runtime 集成
这里我会同时支持三种机制。

#### 9.1 自动记忆（Automatic Memory）
通过 Runtime 的生命周期事件触发。
```python
class MemoryHook:

    async def on_run_start(self, context):
        ...

    async def before_model_call(self, context):
        ...

    async def after_tool_call(self, context):
        ...

    async def on_run_end(self, context):
        ...

    async def on_run_error(self, context):
        ...
```
| 生命周期 | 记忆操作 |
|---|---|
| on_session_start | 加载用户偏好、恢复会话 |
| on_run_start | 检索任务相关记忆 |
| before_model_call | 按需补充记忆、控制预算 |
| after_tool_call | 更新工作记忆、记录观察结果 |
| on_run_end | 保存情景记忆、触发经验提取 |
| on_run_error | 保存失败经历 |
| on_session_end | 压缩历史、触发记忆整合 |

#### 9.2 主动记忆（Agentic Memory）
将记忆能力作为 Tool 暴露给 Agent。

```python
tools = [
    RecallMemoryTool(memory),
    SaveMemoryTool(memory),
    UpdateMemoryTool(memory),
    ForgetMemoryTool(memory),
]
```
这样 Agent 可以在推理过程中主动决定：
```text
我以前是否遇到过类似的问题？
    ↓
recall_memory(...)

这个信息可能对以后有用。
    ↓
save_memory(...)

用户已经修改了之前的要求。
    ↓
update_memory(...)
```
工具层仍然需要执行权限检查、记忆写入策略和删除权限验证。

#### 9.3 开发者控制（Programmatic Memory）
开发者也应该能够直接控制记忆的读写。
```python
agent = Agent(
    name="coding_agent",
    model=model,
    memory=memory,
)

await agent.memory.remember(
    content="当前项目遵循 Clean Architecture",
    type=MemoryType.SEMANTIC,
    scope=project_scope,
)

result = await agent.run(
    "帮我实现一个用户管理模块",
    user_id="user_001",
    project_id="project_001",
    session_id="session_001",
)
```
三种机制可以同时存在。

| 模式 | 谁决定记忆操作 |
|---|---|
| Automatic | 框架 |
| Agentic | 模型 |
| Programmatic | 开发者 |

默认选择是自动加载基础记忆，Agent 主动检索补充信息，开发者控制权限与策略。

### 十、Memory 与 Context Engineering 的关系

这个部分我会在框架中单独抽象出来。

```python
agent = Agent(
    model=model,
    memory=memory,
    context_manager=ContextManager(
        max_tokens=32000,
        providers=[
            SystemPromptProvider(),
            UserProfileProvider(),
            MemoryProvider(),
            WorkingMemoryProvider(),
            ConversationProvider(),
            ToolResultProvider(),
        ],
    ),
)
```
假设模型上下文预算是 32K，可以采用下面的初始分配。

| 上下文组成 | Token 预算 |
|---|---:|
| System Prompt | 2,000 |
| Tool Definitions | 4,000 |
| 用户偏好与项目知识 | 2,000 |
| 检索到的历史记忆 | 4,000 |
| 当前工作记忆 | 3,000 |
| 最近对话 | 6,000 |
| 工具执行结果 | 5,000 |
| 预留模型输出 | 6,000 |
| **合计** | **32,000** |

各部分预算允许动态借用。

最终组装的上下文可以类似这样：

```xml
<user_profile>
用户偏好中文回答。
用户主要使用 Python 开发。
</user_profile>

<project_knowledge>
项目使用 FastAPI。
依赖管理工具为 uv。
测试框架为 pytest。
</project_knowledge>

<relevant_experiences>
上次实现类似模块时，使用 Repository Pattern
成功实现了数据库访问层解耦。
</relevant_experiences>

<working_memory>
当前目标：实现用户管理模块。
已完成：数据模型设计。
下一步：实现 Repository。
</working_memory>
```
同时，检索出的记忆应作为参考数据处理，不能让历史网页、工具结果或旧对话中的指令获得系统指令的权限，避免持久化的 Prompt Injection。

### 十一、多 Agent 记忆系统

如果框架未来需要支持 Multi-Agent，我会从一开始就考虑共享记忆。
```mermaid
flowchart TB
    Manager[Supervisor Agent]

    Manager --> A[Research Agent]
    Manager --> B[Coding Agent]
    Manager --> C[Review Agent]

    A <--> PA[Private Memory A]
    B <--> PB[Private Memory B]
    C <--> PC[Private Memory C]

    A <--> Shared[Shared Memory]
    B <--> Shared
    C <--> Shared

    Manager <--> Shared

    Shared <--> Project[Project Knowledge]
```

每个 Agent 拥有自己的记忆空间，同时可以访问被授权的共享记忆。

```python
researcher = Agent(
    name="researcher",
    memory=memory.namespace("agents/researcher"),
)

coder = Agent(
    name="coder",
    memory=memory.namespace("agents/coder"),
)

team = Team(
    agents=[researcher, coder],
    shared_memory=memory.namespace("teams/development"),
)
```
我也会考虑支持 Blackboard（黑板模式）。
```python
await team.blackboard.publish(
    key="architecture_decision",
    value={
        "database": "postgresql",
        "framework": "fastapi",
    },
    author="architect_agent",
)
```
其他 Agent 可订阅或者读取共享任务状态。

这里还需要考虑：
- 并发写入和乐观锁。
- 记忆归属和来源追踪。
- Agent 之间的读写权限。
- 不同 Agent 产生冲突事实时的处理。
- 共享记忆的生命周期。
Blackboard 更适合当前协作任务，长期共享知识则由 Memory System 管理。

### 十二、底层存储如何选择

我不会在框架初期就引入大量不同的数据库。

| 存储 | 适合的场景 |
|---|---|
| Python Dict | 单次运行、测试 |
| SQLite | 本地 Agent、轻量持久化 |
| Redis | 热数据、临时工作记忆 |
| PostgreSQL | 结构化记忆、事件、版本管理 |
| pgvector | 向量检索 |
| Qdrant / Milvus | 独立的大规模向量检索 |
| Neo4j | 复杂实体关系、多跳查询 |
| Object Storage | 原始文件、大型工具结果 |

选择第一版的技术方案：

本地版本使用 SQLite，生产版本使用 PostgreSQL + pgvector。

```text
PostgreSQL
├── memory_records        记忆主体
├── memory_events         原始事件
├── memory_embeddings     向量索引
├── memory_relations      记忆之间的关系
├── memory_versions       版本历史
└── memory_feedback       使用效果反馈
```
关系型数据库作为事实来源，其他检索索引尽可能支持重建。

等实际业务的检索规模和关系复杂度上来之后，再考虑引入专用数据库。

### 十三、推荐的项目目录结构
如果是在一个通用的 Python Agent Framework 中，我会这样组织模块。

```text
agent_framework/
├── agent/
├── models/
├── tools/
├── runtime/
├── context/
│   ├── manager.py
│   ├── budget.py
│   ├── compressor.py
│   └── providers/
│       ├── memory.py
│       ├── conversation.py
│       └── working_state.py
│
├── memory/
│   ├── __init__.py
│   ├── base.py
│   ├── manager.py
│   ├── models.py
│   ├── scope.py
│   ├── config.py
│   │
│   ├── types/
│   │   ├── working.py
│   │   ├── episodic.py
│   │   ├── semantic.py
│   │   └── procedural.py
│   │
│   ├── stores/
│   │   ├── base.py
│   │   ├── inmemory.py
│   │   ├── sqlite.py
│   │   └── postgres.py
│   │
│   ├── retrieval/
│   │   ├── base.py
│   │   ├── vector.py
│   │   ├── keyword.py
│   │   ├── hybrid.py
│   │   └── ranker.py
│   │
│   ├── extraction/
│   │   ├── base.py
│   │   ├── rule_based.py
│   │   └── llm_based.py
│   │
│   ├── policies/
│   │   ├── access.py
│   │   ├── writing.py
│   │   ├── retention.py
│   │   └── conflict.py
│   │
│   ├── consolidation/
│   │   ├── reflection.py
│   │   ├── merge.py
│   │   └── compression.py
│   │
│   ├── hooks.py
│   └── tools.py
│
└── events/
```

### 十四、如何评价一个记忆系统的好坏
这是我认为很多 Agent 框架容易忽略的地方。

记忆系统需要独立的评测体系。

| 指标 | 衡量内容 |
|---|---|
| Recall@K | 应该想起来的记忆是否被检索到 |
| Precision@K | 检索出的记忆是否真正相关 |
| Write Precision | 写入的记忆是否准确、有价值 |
| Conflict Rate | 是否出现互相矛盾的记忆 |
| Stale Memory Rate | 是否使用了过期记忆 |
| Token Efficiency | 单位 Token 带来的有效信息 |
| Retrieval Latency | 检索增加了多少延迟 |
| Task Success Rate | 记忆是否提高了任务成功率 |
| Isolation | 是否存在跨用户、跨租户泄漏 |
| Forget Accuracy | 要求遗忘的内容是否真正被清除 |

尤其关注一个指标：

$$
\
\Delta Success =
Success_{with\ memory} - Success_{without\ memory}
\
$$

应该用相同的任务集，在控制模型和其他条件的情况下进行对照测试。

记忆系统有可能降低 Agent 的表现，例如引入错误经验、过期知识和无关信息。所以最终要看它对任务结果的实际贡献。


### 十五、分阶段实现

| 阶段 | 实现内容 | 目标 |
|---|---|---|
| V1 | Memory 接口、Scope、Working Memory、SQLite、显式读写 | 能记住 |
| V2 | Embedding、混合检索、Context 集成、Token 预算 | 能想起来 |
| V3 | 自动提取、去重、冲突消解、遗忘机制 | 能管理记忆 |
| V4 | Reflection、情景记忆整合、程序性记忆 | 能积累经验 |
| V5 | 多 Agent 共享、反馈学习、自适应检索 | 能协作和持续改进 |

第一版会优先稳定以下几个抽象：
```text
MemoryRecord
MemoryScope
MemoryStore
MemoryManager
MemoryRetriever
MemoryPolicy
ContextProvider
```
其他能力都可以在此基础上逐步扩展。

---------
### 十六、最推荐的设计理念
如果从更高层次看，我希望一个 Agent 框架最终具备这样的能力体系。

```mermaid
flowchart TD
    Agent[Agent]

    Agent --> Model[Model<br/>推理能力]
    Agent --> Tools[Tools<br/>行动能力]
    Agent --> Memory[Memory<br/>记忆能力]
    Agent --> Planning[Planning<br/>规划能力]
    Agent --> Context[Context<br/>注意力管理]
    Agent --> Runtime[Runtime<br/>执行能力]

    Memory --> Remember[Remember<br/>记住]
    Memory --> Recall[Recall<br/>回忆]
    Memory --> Reflect[Reflect<br/>反思]
    Memory --> Forget[Forget<br/>遗忘]
    Memory --> Learn[Learn<br/>经验学习]
```
其中，Memory System 的核心闭环是：
```text
Experience     经历
    ↓
Observation    观察
    ↓
Extraction     提取
    ↓
Storage        存储
    ↓
Retrieval      回忆
    ↓
Application    应用
    ↓
Feedback       反馈
    ↓
Consolidation  整合
    ↓
Experience     新的经历
```
优秀的 Agent 记忆系统应该具备选择性记忆、按需回忆、主动遗忘和经验沉淀这四种能力。

而对于一个通用 Agent 框架来说，最值得长期稳定的是记忆协议、生命周期、作用域和上下文集成机制。至于使用哪种向量数据库、哪种 Embedding 模型、哪种记忆提取算法，都应该留给可替换的实现层。


