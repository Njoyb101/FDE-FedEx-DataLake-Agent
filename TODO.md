# TODO — FDE-FedEx-DataLake-Agent Productionization

## Phase 1: Security & Access Control (Critical)

- [ ] Replace static `AWS_ACCESS_KEY`/`AWS_SECRET_KEY` with IAM roles / STS
- [ ] Move secrets to AWS Secrets Manager or SSM Parameter Store
- [ ] Add `.env` to `.gitignore`
- [ ] Sandbox the analyst agent (container / Firejail, no network egress, read-only FS)
- [ ] Input validation & allowlisting on S3 bucket names and key prefixes
- [ ] Add a `--confirm` flag / dry-run mode for destructive S3 ops

## Phase 2: Observability & Reliability

- [ ] Structured JSON logging with correlation IDs → CloudWatch
- [ ] Add tracing (LangSmith / OpenTelemetry / Langfuse) for full agent graph
- [ ] Retry + circuit-breaker on S3, MiniMax, and Tavily calls
- [ ] Health-check endpoint (`/health`)
- [ ] Cost guardrails: token-budget caps per conversation, spend alerting

## Phase 3: Testing & CI/CD

- [ ] Unit tests for each tool (mock S3 with `moto`, fixture CSVs for Pandas)
- [ ] Integration tests against MinIO
- [ ] Prompt/eval suite — golden test cases for router classification
- [ ] GitHub Actions pipeline: lint → type-check → test → build → deploy
- [ ] `pip-audit` in CI

## Phase 4: Deployment & Scaling

- [ ] `Dockerfile` + `docker-compose.yml` for local dev
- [ ] FastAPI layer (HTTP interface instead of CLI-only)
- [ ] LangGraph checkpointer (Postgres/Redis) for conversation state
- [ ] Deploy target: ECS Fargate / EKS / Cloud Run
- [ ] Rate limiting on API (protect LLM & Tavily quotas)

## Phase 5: Ops & Safety

- [ ] Audit log of every S3 mutation (who/what/when)
- [ ] Feature flags per sub-agent (disable webber / analyst independently)
- [ ] Alerting on error rates, latency, and cost spikes
- [ ] Runbook / runbook.md for on-call

## Phase 6: Config & Packaging

- [ ] Pydantic Settings layer (env var overrides, no code changes per env)
- [ ] Pin dependencies, add `requirements.lock` or `poetry.lock`
- [ ] `Makefile` or `justfile` for common dev tasks
- [ ] Update README with production deployment instructions

---

## Final System Architecture

```mermaid
flowchart TB
    subgraph Edge["Edge Layer"]
        ALB["ALB / API Gateway"]
        FA["FastAPI<br/>Auth + Rate Limiter"]
    end

    subgraph Orchestration["Orchestration Layer"]
        LG["LangGraph StateGraph"]
        CP[("Checkpointer<br/>Postgres / Redis")]
    end

    subgraph Agents["Agent Layer"]
        S3A["S3 Agent<br/>boto3 + IAM Role<br/>Allowlist + Audit Log"]
        AA["Analyst Agent<br/>Pandas (Sandboxed)<br/>gVisor / Firejail"]
        WA["Webber Agent<br/>Tavily API<br/>Rate-limited + Cached"]
    end

    subgraph LLM["LLM Layer"]
        MM["MiniMax API<br/>Circuit Breaker + Backoff"]
    end

    subgraph Data["Data Layer"]
        S3[("S3 Buckets")]
        EP[("Ephemeral Compute<br/>Read-only FS")]
        NET["Internet<br/>(via Tavily)"]
    end

    subgraph Obs["Observability Plane"]
        LOG["CloudWatch<br/>Structured Logs"]
        TRACE["LangSmith / OTel<br/>Traces"]
        MET["Metrics + Cost Alerts"]
    end

    subgraph Infra["Infrastructure"]
        ECS["ECS Fargate / EKS"]
        SM["Secrets Manager"]
        CT["CloudTrail"]
    end

    ALB --> FA
    FA --> LG
    LG --> CP
    LG --> S3A
    LG --> AA
    LG --> WA
    S3A --> S3
    AA --> EP
    WA --> NET
    S3A --> MM
    AA --> MM
    WA --> MM
    LG --> LOG
    LG --> TRACE
    LG --> MET
    S3A -.-> CT
    FA -.-> SM
    ECS -.-> LG   
```


### Component Responsibilities

| Layer | Component | Responsibility |
|-------|-----------|----------------|
| Edge | FastAPI + ALB | Auth, rate-limit, request routing |
| Orchestration | LangGraph | State machine, routing, retries, checkpointing |
| S3 Agent | boto3 + IAM | Read/write S3 with least-privilege, audit every mutation |
| Analyst Agent | Pandas in sandbox | Data transformation, aggregation, viz — no network, read-only FS |
| Webber Agent | Tavily | External web search, cached results, token-budget capped |
| LLM | MiniMax API | All inference; circuit-breaker + backoff on 429/5xx |
| State | Postgres / Redis | Conversation persistence, resumable after restart |
| Observability | CloudWatch + LangSmith | Logs, traces, metrics, cost tracking |
| Security | IAM + Secrets Mgr | No static creds, short-lived tokens, encrypted at rest |   