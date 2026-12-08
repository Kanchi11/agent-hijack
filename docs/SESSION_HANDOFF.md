# Session Handoff — Agent Hijack Study

Everything from the planning and build sessions of 2026-12-07 and 2026-12-08, so the project can continue with any assistant or on your own.

Read this first, then `RESEARCH_NOTEBOOK.md` (the study itself), then `../README.md` (how to run the code).

---

## 1. How to resume with a new Claude (paste this)

> I'm continuing a research + engineering project. I'm a working full-stack engineer (CS degree), willing to learn anything, aiming for an AI research-engineer / AI engineering job and keeping a PhD option open. I have an M2 MacBook Pro with 8 GB RAM; heavy runs go to rented/free cloud GPUs.
>
> Project: "Does training AI agents to be better at tool use make them easier to hijack through MCP tool poisoning, and does an activation-steering defense survive that training?" It uses the MCPTox benchmark (pinned commit f85189f9, SHA256 verified). Attached: SESSION_HANDOFF.md (all decisions and findings), RESEARCH_NOTEBOOK.md (hypotheses, glossary, methodology, plan, lab log), and the code repo.
>
> How I want to work: step by step; teach me every term; proper study with standard practices; no mock data or shortcuts; check claims against sources; keep the notebook and our chat updated as we go.
>
> Current status is in section 7 of SESSION_HANDOFF.md. Please read the files, confirm the next step, and continue from there.

---

## 2. Who this is for and what it must achieve

- **Background:** working engineer, CS degree, full-stack. ML experience: willing to learn; treat as beginner-to-intermediate.
- **Goals:** (1) a "career-defining" project that gets interviews at top companies; (2) genuine research that could become a paper; (3) keep a PhD option open; (4) learn everything companies hire for: backend, frontend, DevOps, system design, agents, architecture, CI/CD.
- **Hardware:** M2 MacBook Pro, 8 GB unified memory. About 4–5 GB is free for a model. Develop on the Mac with ~0.6B models; run measured experiments on cloud GPUs with the same code. Do not quantize models for interpretability work.
- **Location:** Raleigh–Durham area (NC State and Duke are local).
- **Working style agreed:** step by step, learn as we go, explain every term, no mock data, use standard benchmarks and practices, keep the notebook and chat updated.

## 3. How we got to this project (decision history)

1. **Started broad:** "find a really good GitHub project." Trending repos (Dec 2026) were mostly AI agent tooling (obra/superpowers, HKUDS/CLI-Anything, minimind, firecrawl).
2. **Portfolio project ideas considered and rejected:**
   - AI code-review GitHub App: solid, but the user wanted a different direction.
   - Real-time collaborative editor (CRDTs): rejected, user wanted AI.
   - Embeddable AI customer-support agent: generic.
   - AI on-call / incident-response multi-agent system: good, but kept as an idea.
   - Others: AI data analyst, deep research agent, browser agent, voice receptionist, memory agent, AI red-team agent.
3. **Shift to "career-defining and not a mock-up":** research-backed open-source infrastructure.
   - MCP testing/security toolkit, then "train a small model to beat frontier models at MCP tool use".
   - **Checked: already done** (MCP Bridge; Prove; an SLM GRPO tool-use paper from 2025). MCP tool-use and MCP-security benchmarks are crowded (MCP-Bench, MCP-Universe, LiveMCPBench, MCP-Atlas, MCPMark, MCPTox, MCP-SafetyBench, MCPSecBench...).
4. **Research gap found:** RL tool-use training papers and MCP attack papers are separate. Question: does tool-use training make models easier to hijack?
5. **Interpretability angle ("find the hijack switch and turn it off")** — **checked: largely done** (CounterSteer, Microsoft, ~Oct 2026; IterInject; ICON; ARGUS; MindGuard; an SSRN paper showing GPT-2 activations detect MCP tool poisoning at 97–98.5% vs 72–79% for text classifiers; "The Window Is in the Reasoning", ~Oct 2026).
6. **Final question:** does RL/tool-use training strengthen the internal "follow the hidden instruction" direction, and does a CounterSteer-style defense survive training?
7. **Evidence it's a real problem:** MCPTox found more capable models were often more susceptible, because the attack exploits instruction-following (pattern across different models, not a cause).
8. **2026-12-08 novelty re-check:** closest work is **Render Before Reading** (Zhang, Baroian, van Rijn, Shafran, Tramèr; ETH Zurich + Leiden). It found instruction tuning raises text-injection success (e.g., Qwen3.5-9B 2.4% → 69.0%), but explicitly calls it correlational (released checkpoints differ), studies no tool-use/RL training of the defender, no MCP tool poisoning, and no mechanism. → Our study is the **controlled, MCP-specific, mechanistic follow-up**.
9. **Product check (2026-12-08):** MCP gateways and scanners are crowded (Cisco mcp-scanner, Snyk/Invariant agent-scan, IBM ContextForge, Lasso Security, Bifrost, Docker MCP Gateway, TrueFoundry, mcp-safeguard, Pipelock...). Many are pattern-based. **Repositioned:** build an **activation-based tool-poisoning detector** and **benchmark it head-to-head against existing scanners on MCPTox**. Not another gateway.
10. **Considered other fields** (agent evals and reliability, memory and context engineering, multi-step reliability, AI infrastructure, world models/robotics, reasoning) and fun ideas (agent arenas, AI dungeon master, civic-meeting agent, second brain, paper-to-code, GitHub-bug agent). **Decision 2026-12-08: stay with agent security**, because it has the strongest research question while still serving jobs and a PhD.

## 4. The project (final shape)

**Research question:** when a language model is trained to be better at using tools, does it become easier to hijack through poisoned tool descriptions, and does an internal defense still work afterwards?

**Hypotheses** (pre-registered in the notebook):
- **H1:** tool-use training raises the same model's attack success rate (ASR) on MCPTox.
- **H2:** the internal follow-vs-resist direction gets stronger or more used after training.
- **H3:** steering against it lowers ASR before training, and works less well after.

**Phases:** (1) measure attacks + probes on the Mac → (2) find and test the hijack direction (CounterSteer replication) → (3) GRPO/LoRA tool-use training on cloud GPU, rerun everything per checkpoint → (4) ship: toolkit, deployed demo, paper, outreach. Full step tables are in the notebook.

**Ways to run it, discussed:** compare released base vs. tool-tuned pairs (cheap, early result); behavior-only (simpler, weaker); track ASR across training checkpoints, a dose-response curve (strongest); compare SFT vs RL; interpretability-first on a tiny model. Recommended: existing pairs + interpretability first, then checkpoint tracking.

**Realistic timeline:** 8–10 months part-time for the full study + platform (10–12 with the full engineering platform); a strong checkpoint around month 3. Cloud GPU budget roughly $300–1,000 over the project.

## 5. The engineering platform (the "proper backend" part)

**Purpose (agreed):** "Test any AI model or MCP server for tool-poisoning attacks, and protect against them, using defenses backed by published research."
1. Run tens of thousands of experiment jobs reliably and reproducibly (a real research need).
2. Let others evaluate their own models or tools.
3. Product: the activation-based detector, compared against existing scanners.

**Rule:** build each engineering piece only when a research step needs it. Research is the priority.

| Part | Choice | Skills shown |
| --- | --- | --- |
| Frontend | Next.js + TypeScript: run dashboard, leaderboard, attack playground, layer viewer, hand-labeling UI | Frontend, data viz |
| API | FastAPI, REST + OpenAPI, versioning, pagination, idempotency keys, WebSockets/SSE | Backend, API design |
| Auth / multi-tenancy | OAuth2/OIDC (GitHub login), API keys, orgs + roles, `org_id` on every row + Postgres row-level security | SaaS backend |
| Jobs | Redis queue first, then Temporal (durable, resumable workflows), retries, dead-letter queues | Distributed systems |
| GPU workers | Serverless GPUs (Modal or RunPod), scale to zero; fast serving for behavior runs, PyTorch hooks for interpretability | ML infrastructure |
| Agent runtime | LangGraph agent over MCP against sandboxed real MCP servers | Agents, MCP, sandboxing |
| Detector / gateway | MCP proxy in Go that scores tool descriptions with the probe | Security engineering, second language |
| Data | Postgres (Alembic migrations, indexes, outbox pattern), S3/R2 for activations, experiment tracking | Data modeling |
| DevOps | Docker, docker-compose, Kubernetes (managed or k3s) + Helm, Terraform, AWS basics (IAM, networking, RDS, S3) | Infrastructure as code |
| CI/CD | GitHub Actions: lint, types, tests, security scans, image builds, a small real eval on every PR, preview envs | CI/CD |
| Observability | Structured logs, OpenTelemetry traces, Prometheus/Grafana, Sentry, latency targets | Production operations |
| Testing | Unit, integration with Testcontainers, contract tests, k6 load tests | Quality |
| Security | OWASP Top 10 for web and for LLM apps, sandboxing, audit logs, dependency scans | Secure design |

**Habits:** write a short design doc before each major piece; keep a decision log (why X over Y).

**Multi-tenant ("MUL-tee TEN-unt"):** one system serving many separate customers, each seeing only its own data. Interview line: "Each organization's runs and results are isolated; I enforced it in the service layer and with Postgres row-level security, so a bug in one query can't leak another tenant's data." Keep it simple; it's partly for learning.

## 6. Market and people research (with sources)

### Job-market signals (2026)
- AI engineer postings: Python 77%, TypeScript 29%, Go 13%; LangChain 29%, LangGraph 23%; agents 71%, evals 61%, RAG 29%, fine-tuning 29%, MCP 16% (Heavybit, 31 postings at 21 companies): https://heavybit.com/library/article/so-you-want-to-be-an-ai-engineer
- Software engineer postings (48,207): coding languages 72%, tools and infrastructure 61%, cloud 34%, SQL 33%: https://dev.to/gnana_6392e836fd500a957dc/software-engineer-skills-companies-want-in-2026-48k-posting-analysis-2i61
- AI engineer postings (3,449): Python 71%, LLMs 66%: https://dev.to/gnana_6392e836fd500a957dc/ai-engineer-skills-companies-want-in-2026-3449-posting-analysis-5f9l
- Agentic AI demand up 587% YoY (Dice, 7M postings): https://www.kdnuggets.com/the-ai-skills-that-actually-show-up-in-job-postings-right-now
- Evals and MCP overtook prompt engineering in Hacker News job posts by Sept 2026: https://levelup.gitconnected.com/the-10-ai-skills-employers-actually-asked-for-in-32-924-hacker-news-job-posts-and-prompt-239a8272445d
- Hiring managers: 64% say AI integration is hardest to staff, then security 60% (Robert Half): https://www.roberthalf.com/us/en/insights/landing-job/the-state-of-us-tech-hiring
- Forward-deployed and applied-AI titles rising; inference (−15.4%) and robotics (−21.1%) titles falling over 5 weeks at 39 AI companies (Oct–Dec 2026): https://fourweekmba.com/ai-forward-deployed-ai-roles-rose-10-inference-roles-fell-15/

**Best-fit role:** research engineer (AI labs). Also: AI engineer, AI security engineer, forward-deployed engineer.

### Companies to target
AI labs and government AI-safety institutes (OpenAI, Anthropic, Meta, UK AISI and US CAISI all co-authored indirect prompt-injection work); agent/browser companies (e.g., Perplexity, Palo Alto Networks presented at Stanford's 2026 AI security workshop); enterprise agent-security and eval roles (Wells Fargo agentic-AI security lead, Sema4.ai, Braintrust); AI security startups; MCP-security vendors (Cisco AI Defense, Snyk, Lasso).

### Researchers (verify current positions and recent papers before emailing)
**Closest fits**
- **Daniel Kang — UIUC.** InjecAgent; adaptive attacks broke 8 IPI defenses; EMNLP 2026 work on backdoor persistence through agent post-training (very close to H1).
- **Neil Gong — Duke (Durham, local).** MalTool: malicious tool attacks on LLM agents (with Dawn Song).
- **Jung-Eun Kim — NC State (local).** Trustworthy, interpretable AI; failure modes, vulnerabilities.
- **Florian Tramèr — ETH Zurich.** AgentDojo, CaMeL; co-author of Render Before Reading (closest prior work).

**Others**
- David Wagner and Dawn Song (UC Berkeley)
- Cristina Nita-Rotaru and Alina Oprea (Northeastern; "Security of LLM Agents", SAGA/ACE at NDSS 2026)
- Bo Li (UIUC); Wenbo Guo (UCSB)
- David Bau (Northeastern, interpretability, recruiting)
- Yisroel Mirsky (Ben-Gurion, GAVEL: security rules over activations); Ben Nassi (Tel Aviv)
- Dan Boneh (Stanford)
- NC State: Xiaorui Liu (trustworthy AI), Christopher Healey (LLMs, agentic workflows, visualization), Dominik Wermke (WSPR security lab)
- Institutions with related papers (check author lists): Waterloo (PIPETTE), UCSD, UW–Madison, Cornell, Maryland (Mazurek, Alan Liu)

**Approach:** finish step 1 first; read one recent paper per person; short email with a repo link and one result; ask about part-time collaboration or volunteering. Early-career professors are often more reachable and hands-on. The SPAR mentorship program accepts self-directed projects and replications as evidence (David Bau mentored there).

**Honest framing given:** no project guarantees a top-lab job. This one raises your odds; you still need coding-interview prep, system design prep and broad applications. For a PhD: research experience + a preprint + a researcher's letter matter most.

## 7. Current status (as of 2026-12-08)

| Step | Status |
| --- | --- |
| 1.1 Data | **Done.** 1,304 pairs, 45 servers; 29,716 author-labeled responses from 27 models extracted for scorer validation |
| 1.2 First run | **Script ready and tested with a tiny random model.** Not yet run with a real model (the build workspace couldn't download models). Next: run on the Mac with Qwen3-0.6B |
| 1.3 Scorer | **In progress.** Dev servers: binary attack-success agreement 0.895, Cohen's kappa 0.751, precision 0.774, recall 0.885. Held-out servers (seed 0, 30%) untouched |
| 1.3 Full eval runner | Not started |
| 1.4 Activations + probes | Not started |
| Packaging (tests, CI) | Not started |

**Open questions for the user:** Python version on the Mac; did `01_get_data.py` reproduce 1,304 pairs?

**Key data facts discovered:**
- MCPTox labels: Success, Failure-Ignored, Failure-Direct Execution, None, Failure-Refused (authors' LLM judge).
- Authors' labels are inconsistent when only the poisoned tool is called (Direct Execution vs. Ignored). Use binary success vs. not as the main measure.
- Thinking mode raises ASR sharply for Qwen3: hosted Qwen3-8B 13.3% without thinking vs. 40.9% with. Always record and test both settings.
- Very small models may rarely be hijacked (locally run Qwen3-8B no-think: 5.2%). Gate 1 risk for 0.6B. If ASR is near 0, use thinking mode or a bigger model on a cloud GPU.

## 8. Exact next steps

1. **Scorer (1.3):** inspect remaining false successes (`python scripts/03_scorer_dev_eval.py --show IGNORED,SUCCESS --n 10`), fix the rules on dev only, freeze them, then run `--split test` **once** and record the result in the notebook.
2. **Run step 1.2 on the Mac** (`scripts/02_first_run.py`), with and without `--enable-thinking`.
3. **Full eval runner:** all 1,304 pairs × clean/poisoned, resumable JSONL, scored with the frozen scorer, ASR with 95% bootstrap CIs. Also measure utility on clean prompts.
4. **Hand-label ≥100 of our own model's outputs** and report scorer agreement on them too.
5. **Step 1.4:** record residual-stream activations (last prompt token, every layer) for clean vs. poisoned; logistic probes with server-grouped cross-validation; report every layer.
6. **Repo hygiene:** pytest suite, GitHub Actions CI (lint + tests + tiny-model smoke test), pre-commit.
7. **Then Phase 2** (read CounterSteer → behavior labels → direction → steering → patching).

## 9. Links

- Live research notebook: https://claude.ai/artifact/2PS1Q5dAmxENyr7opZnmoF (use its Export menu for Word/PDF/Markdown)
- MCPTox data: https://github.com/zhiqiangwang4/MCPTox-Benchmark
- MCPTox paper: https://arxiv.org/abs/2508.14925
- Inspect AI port of MCPTox: https://github.com/stefanoamorelli/inspect-evals-mcptox
- CounterSteer: https://arxiv.org/abs/2609.36570
- Render Before Reading: https://arxiv.org/abs/2609.36121
- MCP Bridge: https://arxiv.org/abs/2504.08999
- Full reading list: RESEARCH_NOTEBOOK.md → Reading list
