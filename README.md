# Aegis（埃癸斯）· 保险多智能体顾问

一个面向保险场景的多智能体系统：在同一个入口承接**产品推荐、条款问答、理赔咨询、人工转接**四类请求，由 LangGraph 按意图分派到不同工作流。

> 技术栈：FastAPI · LangGraph · LangChain · Milvus · PostgreSQL · Vue 3

---

## 一、为什么需要意图路由

保险场景的请求性质差异极大：

| 用户这句话 | 该去哪里 | 如果走错会怎样 |
|---|---|---|
| 「30 岁买什么重疾险」 | 产品推荐 | 拿条款回答，用户拿不到结论 |
| 「这款产品等待期多久」 | 条款检索 | 泛泛而谈，答不出具体天数 |
| 「出车祸了怎么报案」 | 理赔流程 | 给一堆产品参数，用户更慌 |
| 「我要投诉你们」 | 人工坐席 | 继续用 AI 回答，激化情绪 |

一套提示词做不到四件事，所以拆成路由 + 四个子图。

## 二、架构

```
                    ┌──────────────┐
   用户消息  ─────► │  route_node  │  LangGraph Command 路由
                    └──────┬───────┘
         ┌──────────┬──────┼───────┬──────────┐
         ▼          ▼      ▼       ▼          ▼
   recommend      claim  chitchat handoff  fallback
   产品顾问      理赔顾问  闲聊    人工工单   引导兜底
         └──────────┴──────┴───────┴──────────┘
                          ▼
                   AsyncPostgresSaver
```

### 2.1 路由：Command 而非条件边

```python
def route_node(state) -> Command[Intent]:
    result = router.route(messages[-1].text, context)
    return Command(update={"active_workflow": result.intent}, goto=result.intent)
```

用 `Command` 的好处：**更新状态和跳转在同一步完成**，条件边需要额外一次 `add_conditional_edges` 回调，且状态更新要另写 return。

上下文来源是 `active_workflow` + 上一轮 AI 回复，让「那它多少钱」这类追问能落到上一轮的工作流里。

### 2.2 路由的两条通道

```python
# 1. 规则优先：寒暄用正则直接截住，不进模型
if re.fullmatch(SOCIAL_PATTERN, normalize(text)):
    return CHITCHAT_REPLY

# 2. 模型兜底：结构化输出，约束 schema 并打 nostream 标签
route_model = model.with_structured_output(RouteResult).with_config({"tags": ["nostream"]})
```

「在吗」「谢谢」这类占实际流量不小的比例，用正则拦掉省一次模型调用，也省掉一次延迟。

### 2.3 检索：Parent-Child 两级

条款 PDF 有两个矛盾需求：**召回要细**（否则一段话太粗，匹配不准）、**生成要全**（否则模型只看到半条免责条款就下结论）。

```
PDF ─► MinerU 解析 ─► LLM 重建 Markdown 标题层级
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
  按 #/##/### 切父块                    再按 500/50 切子块
  存 PostgreSQL (ParentChunk)          存 Milvus (带 parent_id)
        ▲                                   │
        └──────── 按 parent_id 回查 ◄───────┘
```

子块正文前置 `section_path`（如「第三章 保险责任 > 第三条 等待期」），把章节语义带进向量，解决片段脱离上下文后语义漂移的问题。

### 2.4 重排用库内 RERANK

```python
Function(
    name="dashscope_semantic_ranker",
    function_type=FunctionType.RERANK,
    params={"reranker": "model", "provider": "ali", "model_name": "gte-rerank-v2"},
)
```

Milvus 2.5+ 支持把 rerank 下推到库内执行，省掉「召回 → 取回本地 → 再调 rerank 服务 → 重排」这一轮跨服务往返。

### 2.5 会话持久化

`AsyncPostgresSaver` 挂独立连接池（`autocommit=True`、`prepare_threshold=0`、`row_factory=dict_row`），与业务库连接池分开，避免长事务拖住对话写入。

## 三、目录

```
agent-service/
  app/
    agents/
      orchestrator.py      # StateGraph 定义与节点编排
      intent_router.py     # 规则 + 模型双通道意图识别
      insurance_advisor.py # 产品顾问子图
      claim_advisor.py     # 理赔顾问子图
      chitchat.py          # 闲聊（限轮次）
      tools.py             # 两个 @tool：产品查询、条款检索
      schemas.py           # State 与意图枚举
    rag/
      pipeline.py          # PDF → Markdown → 父子块 → 双写
      retriever.py         # 子块召回 + 父块回查
    infra/
      checkpointer.py      # AsyncPostgresSaver + 连接池
      database.py          # 业务库引擎
    modules/               # 产品、会话等业务模块
deploy/                    # docker-compose（Milvus + etcd + MinIO + PostgreSQL）
frontend/                  # Vue 3 + Vite
```

## 四、跑起来

```bash
# 1. 起依赖
cd deploy && docker compose up -d

# 2. 配环境（复制模板后填自己的 key）
cp agent-service/.env.example agent-service/.env
# 必填：DEEPSEEK_API_KEY、DASHSCOPE_API_KEY、MINERU_TOKEN

# 3. 起服务
cd agent-service && uv sync && uv run python -m app.main
# → http://localhost:8001/docs

# 4. 前端
cd frontend && npm install && npm run dev
```

## 五、当前完成度

| 能力 | 状态 |
|---|---|
| 意图路由（规则 + 模型双通道） | ✅ |
| 产品推荐（工具调用 + 候选筛选） | ✅ |
| 条款检索（Parent-Child + 库内重排） | ✅ |
| 理赔咨询（独立子图，三段式回答） | ✅ |
| 闲聊（限 2 轮后引导回业务） | ✅ |
| 人工转接（工单号 + 结构化日志） | ✅ 工单仅落日志，未接坐席系统 |
| 兜底（四条入口引导） | ✅ |

**已知限制**：人工工单目前写在结构化日志里（`handoff.enqueued`），坐席侧的系统对接未实现；理赔结论仅基于条款文本，不含核赔规则。
