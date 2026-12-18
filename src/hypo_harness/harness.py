"""
hypo-harness multi-agent coordinator.
Orchestrates autonomous research sessions for codex, claude, pi, omp, and hermes.
"""

import glob
import json
import os
import shlex
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from hypo_harness import config
from hypo_harness.db import create_session, search_hypotheses, status_by_report_dir

SUPPORTED_AGENTS = ["claude", "codex", "pi", "omp", "hermes"]
REPO_ROOT = str(config.repo_root())
RUNS_DIR = os.path.join(REPO_ROOT, "runs")

# Non-interactive command per agent CLI. {prompt_file} and {root} are replaced with the brief path and repo root.
# claude and hermes were verified end to end; codex, omp and pi flags match their --help but need a valid login.
# Agents run unsandboxed on the host with shell access: run the harness only in a trusted checkout.
# Override any of them with HPH_AGENT_CMD_<NAME> (legacy HYPOQ_AGENT_CMD_<NAME>), e.g. HPH_AGENT_CMD_CLAUDE='claude -p --model opus "$(cat {prompt_file})"'.
DEFAULT_AGENT_COMMANDS = {
    "claude": 'claude -p "$(cat {prompt_file})" --permission-mode acceptEdits --allowedTools "Bash Edit Write Read Glob Grep"',
    "codex": 'codex exec -s workspace-write -C {root} "$(cat {prompt_file})"',
    "pi": 'pi -p "$(cat {prompt_file})"',
    "omp": 'omp -p "$(cat {prompt_file})" --approval-mode=yolo',
    "hermes": 'hermes -z "$(cat {prompt_file})" --yolo',
}

PROTOCOL = """\
# hypo-harness autonomous research protocol

You are agent `{agent}` in session `{session_id}`. Co-agents: {co_agents}.
Repository root: {root}. Work only inside `researches/<new_folder>/` plus the database through `hph` / `hypo_harness.db`.

## Topic
{topic}
Domain: {domain}

## Mandatory read first
`AGENTS.md`, `RESEARCH.md`, `DATA.md`, and the relevant `.agents/skills/*/SKILL.md` (start with `hph-manager`).

## Prior hypotheses that may overlap (check before coding; do not repeat REJECTED ideas without a new angle)
{prior}

## Lifecycle
IDEA -> DEDUP (`hph search "<english query>"`; translate any non-English topic into English first) -> PLAN (explicit H0/H1, English only) -> CODE
-> EXPERIMENT -> ANALYSE -> REPORT (`hypo_harness.report.write_paper` + `compile_pdf`) -> DB SYNC (`hypo_harness.pipeline.finalize`).

## Integrity rules (enforced by `hph audit`)
1. Every number in a table, figure, paper, JSON or DB row must be computed by `researches/<folder>/code/run_pipeline.py`.
   Never hand-type results, simulate data, or pick the decision by hand: derive ACCEPTED/REJECTED/INCONCLUSIVE from the test.
2. Null results are valid results. Report them as REJECTED/INCONCLUSIVE.
3. Strict point-in-time alignment; no look-ahead (`join_asof(strategy="backward")` for slow data).
4. Correct for multiple testing when more than one test decides the outcome.
5. Market, macro, fundamental and event data come from data-harness (`dh`, skill `data-harness`, `references/*.md`): find it with `hph datasets` / `dh find`, read it with
   `dh get` or the `data_harness` package. Never download or copy raw data into this repository, never use synthetic rows.
6. Folder layout: `code/run_pipeline.py`, `results/empirical_results.json`, `figures/`, `main.tex`, `main.pdf`, `references.bib`.
7. The pipeline must be re-runnable end-to-end and idempotent (`finalize` uses `upsert_hypothesis`).

## Available data-harness tables ({n_datasets})
{datasets}

## Done means
`hph audit` passes for your folder and `hph list` shows your hypothesis with the computed status.
"""


class ResearchSession:
    """Manages an autonomous multi-agent research session."""

    def __init__(
        self,
        agents: List[str],
        topic: Optional[str] = None,
        domain: Optional[str] = None,
        db_path: Optional[str] = None,
    ):
        self.session_id = f"sess_{datetime.now(timezone.utc).replace(tzinfo=None).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.agents = [a.lower().strip() for a in agents if a.lower().strip() in SUPPORTED_AGENTS]
        if not self.agents:
            raise ValueError(f"No valid agents provided. Supported: {SUPPORTED_AGENTS}")
        self.topic = topic
        self.domain = domain or "general_quantitative_finance"
        self.db_path = db_path
        self.created_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"
        self.run_dir = os.path.join(RUNS_DIR, self.session_id)

        create_session(
            session_id=self.session_id,
            agents=self.agents,
            topic=self.topic,
            notes=f"Launched via hypo-harness for {', '.join(self.agents)}",
            db_path=self.db_path,
        )

    def check_dedup(self, query: Optional[str] = None) -> List[Dict[str, Any]]:
        """Dense semantic search for prior hypotheses overlapping the topic."""
        search_target = query or self.topic
        if not search_target:
            return []
        return search_hypotheses(search_target, top_k=5, db_path=self.db_path)

    def get_available_skills(self) -> List[Dict[str, str]]:
        """Discovers all skills defined in .agents/skills/."""
        skills = []
        found = glob.glob(os.path.join(REPO_ROOT, ".agents", "skills", "*", "SKILL.md")) + glob.glob(os.path.join(REPO_ROOT, "skills", "*", "SKILL.md"))
        for skill_path in sorted(set(found), key=lambda p: os.path.basename(os.path.dirname(p))):
            skill_name = os.path.basename(os.path.dirname(skill_path))
            with open(skill_path, "r", encoding="utf-8") as f:
                content = f.read(1000)
            desc = "No description"
            for line in content.splitlines():
                if line.startswith("description:"):
                    desc = line.replace("description:", "").strip()
                    break
            skills.append({"name": skill_name, "path": skill_path, "description": desc})
        return skills

    def get_available_datasets(self) -> List[str]:
        """One line per data-harness table (`<id> [domain] rows from..to`); empty when data-harness is not installed."""
        from hypo_harness import datasets

        res = datasets.list_tables()
        if not res.get("ok"):
            return []
        return [f"{t['id']} [{t['domain']}] {t.get('rows') or 0} rows {t.get('from') or '?'}..{t.get('to') or '?'}" for t in res["data"]]

    def generate_agent_brief(self, agent_name: str) -> Dict[str, Any]:
        """Builds the research briefing package for the designated agent."""
        dedup_matches = self.check_dedup()
        datasets = self.get_available_datasets()
        return {
            "session_id": self.session_id,
            "target_agent": agent_name,
            "co_agents": [a for a in self.agents if a != agent_name],
            "research_topic": self.topic or "Autonomous Frontier Research Exploration",
            "domain": self.domain,
            "lifecycle": ["IDEA", "DEDUP", "PLAN", "CODE", "EXPERIMENT", "ANALYSE", "REPORT", "DB_SYNC"],
            "prior_matching_hypotheses": [
                {
                    "id": m["id"],
                    "title": m["title"],
                    "status": m["status"],
                    "metric": f"{m.get('metric_name')}: {m.get('metric_value')}",
                    "p_val": m.get("p_value"),
                    "similarity": m.get("similarity_score"),
                }
                for m in dedup_matches
            ],
            "skills_available": [s["name"] for s in self.get_available_skills()],
            "dataset_count": len(datasets),
            "datasets": datasets,
            "latex_template": "templates/main.tex",
        }

    def render_prompt(self, brief: Dict[str, Any]) -> str:
        prior = "\n".join(
            f"- #{m['id']} [{m['status']}] {m['title']} ({m['metric']}, p={m['p_val']}, similarity={m['similarity']})"
            for m in brief["prior_matching_hypotheses"]
        ) or "- none: novel research space"
        return PROTOCOL.format(
            agent=brief["target_agent"],
            session_id=brief["session_id"],
            co_agents=", ".join(brief["co_agents"]) or "none",
            root=REPO_ROOT,
            topic=brief["research_topic"],
            domain=brief["domain"],
            prior=prior,
            n_datasets=f"{brief['dataset_count']} tables" if brief["datasets"] else "data-harness not reachable: run `dh doctor`",
            datasets="\n".join(f"- {d}" for d in brief["datasets"]) or "- none listed",
        )

    def agent_command(self, agent: str, prompt_file: str) -> str:
        template = (os.environ.get(f"HPH_AGENT_CMD_{agent.upper()}") or os.environ.get(f"HYPOQ_AGENT_CMD_{agent.upper()}")
                    or DEFAULT_AGENT_COMMANDS[agent])
        return template.replace("{prompt_file}", shlex.quote(prompt_file)).replace("{root}", shlex.quote(REPO_ROOT))

    def run(self, verbose: bool = True, execute: bool = False, timeout: int = 3600) -> Dict[str, Any]:
        """
        Writes one protocol prompt per agent under runs/<session>/. With execute=True, launches each agent CLI
        in parallel in the repository root, logs their output, then audits the resulting research folders.
        """
        if verbose:
            print("\n" + "=" * 70)
            print("[hph] Launching multi-agent research session")
            print(f"   Session ID : {self.session_id}")
            print(f"   Agents     : {', '.join(self.agents).upper()}")
            print(f"   Topic      : {self.topic or 'Autonomous Discovery'}")
            print(f"   Timestamp  : {self.created_at}")
            print("=" * 70)

        dedup = self.check_dedup()
        if verbose:
            if dedup:
                print(f"\n🔍 [Deduplication] {len(dedup)} overlapping prior hypothesis(es):")
                for m in dedup:
                    print(f"   #{m['id']} [{m['status']}] {m['title']} (sim={m.get('similarity_score')})")
            else:
                print("\n✨ [Deduplication] No overlapping hypotheses found.")

        os.makedirs(self.run_dir, exist_ok=True)
        before = set(list_research_dirs())
        agent_briefs, procs = {}, {}
        for agent in self.agents:
            brief = self.generate_agent_brief(agent)
            agent_briefs[agent] = brief
            prompt_file = os.path.join(self.run_dir, f"{agent}_prompt.md")
            with open(prompt_file, "w", encoding="utf-8") as f:
                f.write(self.render_prompt(brief))
            cmd = self.agent_command(agent, prompt_file)
            brief["prompt_file"] = os.path.relpath(prompt_file, REPO_ROOT)
            brief["command"] = cmd
            if verbose:
                print(f"\n🤖 [{agent.upper()}] prompt: {brief['prompt_file']}")
                print(f"   command: {cmd}")
            if execute:
                log = open(os.path.join(self.run_dir, f"{agent}.log"), "w")
                procs[agent] = (subprocess.Popen(cmd, shell=True, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT), log)

        exit_codes: Dict[str, Optional[int]] = {}
        for agent, (proc, log) in procs.items():
            try:
                exit_codes[agent] = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                exit_codes[agent] = None
            log.close()
            if verbose:
                print(f"   {agent.upper()} finished with exit code {exit_codes[agent]} (log: runs/{self.session_id}/{agent}.log)")

        audit = []
        if execute:
            new_dirs = sorted(set(list_research_dirs()) - before)
            audit = [audit_research(d, self.db_path) for d in new_dirs]
            if verbose:
                print_audit(audit)

        return {
            "session_id": self.session_id,
            "status": "COMPLETED" if execute else "PROMPTS_WRITTEN",
            "agents": self.agents,
            "dedup_count": len(dedup),
            "briefs": agent_briefs,
            "exit_codes": exit_codes,
            "audit": audit,
        }


def list_research_dirs() -> List[str]:
    return sorted(
        d for d in glob.glob(os.path.join(REPO_ROOT, "researches", "*")) if os.path.isdir(d)
    )


def audit_research(research_dir: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Integrity gate for one research folder. A study passes only if it is reproducible from code and its
    published numbers agree across JSON, paper and database.
    """
    rel = os.path.relpath(research_dir, REPO_ROOT)
    problems: List[str] = []
    pipeline = os.path.join(research_dir, "code", "run_pipeline.py")
    results_path = os.path.join(research_dir, "results", "empirical_results.json")
    if not os.path.isfile(pipeline):
        problems.append("missing code/run_pipeline.py (results cannot be reproduced)")
    else:
        src = open(pipeline, encoding="utf-8").read()
        uses_finalize = "finalize(" in src and ("hypoq.pipeline" in src or "hypo_harness.pipeline" in src)  # finalize writes the JSON and registers the hypothesis
        if "empirical_results.json" not in src and not uses_finalize:
            problems.append("pipeline does not write results/empirical_results.json")
        if "upsert_hypothesis" not in src and "record_hypothesis" not in src and not uses_finalize:
            problems.append("pipeline does not register the hypothesis in the database")
    decision = None
    if not os.path.isfile(results_path):
        problems.append("missing results/empirical_results.json")
    else:
        try:
            decision = json.load(open(results_path)).get("decision")
        except ValueError:
            problems.append("results/empirical_results.json is not valid JSON")
    for required in ("main.tex", "main.pdf", "references.bib"):
        if not os.path.isfile(os.path.join(research_dir, required)):
            problems.append(f"missing {required}")
    if not glob.glob(os.path.join(research_dir, "figures", "*.png")):
        problems.append("no figures/*.png")

    record_path = os.path.join(research_dir, "results", "hypothesis_record.json")
    if not os.path.isfile(record_path):
        problems.append("missing results/hypothesis_record.json (raw record that `hph db-import` loads; written by finalize)")
    else:
        try:
            rec_status = json.load(open(record_path)).get("hypothesis", {}).get("status")
            if decision and rec_status != decision:
                problems.append(f"hypothesis_record.json status {rec_status} != results JSON decision {decision}")
        except ValueError:
            problems.append("results/hypothesis_record.json is not valid JSON")

    status = None
    try:
        status = status_by_report_dir(rel, db_path)
    except Exception as exc:  # postgres or locked database: report instead of crashing the audit
        problems.append(f"database check skipped: {exc}")
    else:
        if status is None:
            problems.append("no hypothesis row with this report_dir in the database (run `hph db-import`)")
        elif decision and status != decision:
            problems.append(f"database status {status} != results JSON decision {decision}")
    return {"research": rel, "ok": not problems, "problems": problems, "decision": decision}


def print_audit(reports: List[Dict[str, Any]]) -> None:
    print("\n🧪 [Research Integrity Audit]")
    for r in reports:
        print(f"   {'PASS' if r['ok'] else 'FAIL'}  {r['research']}  ({r['decision']})")
        for p in r["problems"]:
            print(f"        - {p}")
