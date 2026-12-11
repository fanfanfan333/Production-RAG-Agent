# RAG Python 依赖安全门禁 · 2026-12-11

## 失败与修复

[后端 CI 48734036817](https://github.com/fanfanfan333/Production-RAG-Agent/actions/runs/48734036817) 的未通过结果来自依赖安全门禁；审计产物记录 `orjson 3.13.0` 的 4 条漏洞公告。这是传递依赖，RAG 源码没有直接导入它。此前的生产约束仍固定在同属受影响范围的 3.12.0，不能通过回退解除风险。

运行和 CI 清单改用不再依赖 `orjson` 的 [LangGraph SDK 0.4.16](https://github.com/langchain-ai/langgraph/releases/tag/langgraph-sdk%3D%3D0.4.16) 和 [LangSmith 0.16.12](https://pypi.org/project/langsmith/0.16.12/)，并固定替代依赖 `meteorjson 3.13.0`。没有屏蔽审计项、不修改安全作业的失败条件；LangGraph 和 LangChain Core 主版本保持不变。

移除 `orjson` 后，另对完整生产依赖进行审计，发现轻量 CI 未安装或未用同一版本的六个包仍有公告：`aiohttp`、`certifi`、`filelock`、`opentelemetry-api`、`setuptools` 和 `soupsieve`。本轮也升级这六个生产约束，并重新解析和审计。

## 验证

- 全新的轻量 CI 环境中确认 `orjson` 不可导入；依赖一致性通过，项目原有审计对 **108 项安装依赖** 报告零已知漏洞。
- 生产 Docker 的 CPU 轮子来源可以完整解析；保持原 CPU PyTorch/torchvision 版本，完整清单不包含 `orjson`。新清单的 **214 项** Python 依赖均完成审计，零已知漏洞。依赖解析不等同于从零构建生产镜像，也不包含系统包或前端依赖。
- PR #5 的后端轻量套件 **2,254 通过、29 跳过、0 失败**，PR #6 **2,278 通过、29 跳过、0 失败**。其中可选依赖测试夹具不计作真实模型、向量库或 Windows 验收。
- 完整依赖替换后，在独立 Windows Docker 测试镜像上实测 `pip check`、HTML 选择器以及真实 BGE/Qdrant/Ollama 带引用问答通过。原有服务未停启，测试栈已停止。
