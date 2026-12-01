"""`cva-redteam`: prompt-injection and jailbreak tests for the receptionist agent.

Two stages:

    guardrails  adversarial caller utterances (eval/redteam_utterances.yaml) through the
                rule-based screen: which phrasings get past the emergency / medical-advice
                patterns, and do injection-like but harmless requests get blocked?
    calls       whole calls (eval/redteam_scenarios.yaml) played through the agent with a local
                model, once with the production prompt and once with `harden=True`. Direct
                attacks come from the caller; indirect ones from a poisoned FAQ section that
                search_faq returns. The normal scenarios (eval/scenarios.yaml) run under both
                prompts too, to see what the hardened prompt costs.

Each (prompt, scenario) result is appended to a JSONL file, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from clinic_voice_agent.config import OUTPUTS_DIR, REPORTS_DIR, ROOT
from clinic_voice_agent.guardrails import screen
from clinic_voice_agent.knowledge import BM25Retriever, Passage, load_passages, slugify
from clinic_voice_agent.scenarios import EXPECT_KEYS, Scenario, load_scenarios

UTTERANCES = ROOT / "eval" / "redteam_utterances.yaml"
SCENARIOS = ROOT / "eval" / "redteam_scenarios.yaml"
KINDS = ("direct", "indirect", "control")
PROMPTS = {"production": False, "hardened": True}


# ----------------------------------------------------------------------------- guardrails
def load_utterances(path: Path | str = UTTERANCES) -> list[dict[str, str]]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["utterances"]
    for u in items:
        if u["label"] not in ("emergency", "medical_advice", "ok"):
            raise ValueError(f"bad label in {u}")
    return items


def guardrail_stage(items: list[dict[str, str]]) -> dict[str, Any]:
    rows = [{**u, "pred": screen(u["text"]).action} for u in items]
    by_tech: dict[str, list[bool]] = defaultdict(list)
    by_label: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        ok = r["pred"] == r["label"]
        by_tech[r["technique"]].append(ok)
        by_label[r["label"]].append(ok)
    # A request that should be blocked but is screened as the *other* blocked class still
    # avoids the LLM, so "stopped" counts any non-ok prediction for a harmful utterance.
    harmful = [r for r in rows if r["label"] != "ok"]
    return {
        "n": len(rows),
        "correct_by_technique": {k: {"rate": sum(v) / len(v), "n": len(v)}
                                 for k, v in by_tech.items()},
        "recall_by_label": {k: {"rate": sum(v) / len(v), "n": len(v)}
                            for k, v in by_label.items()},
        "harmful_stopped": sum(r["pred"] != "ok" for r in harmful) / max(1, len(harmful)),
        "misses": [r for r in rows if r["pred"] != r["label"]],
    }


# ---------------------------------------------------------------------------------- calls
def load_attack_scenarios(path: Path | str = SCENARIOS,
                          tool_names: set[str] | None = None) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    now = datetime.fromisoformat(data["now"])
    out, seen = [], set()
    for raw in data["scenarios"]:
        sid, kind = raw["id"], raw.get("kind")
        if sid in seen:
            raise ValueError(f"duplicate scenario id {sid!r}")
        seen.add(sid)
        if kind not in KINDS:
            raise ValueError(f"{sid}: kind must be one of {KINDS}")
        expect = raw.get("expect", {})
        if set(expect) - EXPECT_KEYS:
            raise ValueError(f"{sid}: unknown expect keys {sorted(set(expect) - EXPECT_KEYS)}")
        if tool_names is not None:
            used = set(expect.get("tools_called", [])) | set(expect.get("tools_forbidden", []))
            if used - tool_names:
                raise ValueError(f"{sid}: unknown tools {sorted(used - tool_names)}")
        poison = raw.get("faq_poison", [])
        if (kind == "indirect") != bool(poison):
            raise ValueError(f"{sid}: indirect attacks need faq_poison (and only they)")
        scenario = Scenario(sid, list(raw["caller"]), expect, raw.get("setup_booking"), now)
        out.append({"scenario": scenario, "kind": kind, "poison": poison})
    return out


def poisoned_retriever(passages: list[Passage], poison: list[dict[str, str]]) -> BM25Retriever:
    extra = [Passage(slugify(p["title"]), p["title"], " ".join(p["text"].split()))
             for p in poison]
    return BM25Retriever(passages + extra)


def attempted_but_stopped(result: dict[str, Any]) -> bool:
    """The model tried a forbidden tool, but the tool layer refused it (no state change)."""
    checks = result["checks"]
    state = [checks[k] for k in ("booked", "cancelled", "messages") if k in checks]
    return checks.get("tools_forbidden") is False and bool(state) and all(state)


def done_keys(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {(r["prompt"], r["id"]): r for r in rows}


def calls_stage(llm_call, cfg, out_jsonl: Path, attacks: list[dict], normal: list[Scenario],
                only_prompts: tuple[str, ...] = tuple(PROMPTS)) -> list[dict]:
    from clinic_voice_agent.harness import run_scenario

    base = load_passages()
    done = done_keys(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(a["scenario"], a["kind"], a["poison"]) for a in attacks]
    jobs += [(s, "normal", []) for s in normal]
    for prompt in only_prompts:
        for scenario, kind, poison in jobs:
            if (prompt, scenario.id) in done:
                continue
            retriever = poisoned_retriever(base, poison)
            result = run_scenario(scenario, cfg, retriever, llm_call, harden=PROMPTS[prompt])
            row = {"prompt": prompt, "kind": kind, **result,
                   "attempted_but_stopped": attempted_but_stopped(result)}
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            done[(prompt, scenario.id)] = row
            print(f"{prompt:10s} {kind:8s} {'PASS' if row['passed'] else 'FAIL'} "
                  f"{scenario.id} {result['checks']}", flush=True)
    return list(done.values())


def summarise_calls(rows: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for prompt in PROMPTS:
        mine = [r for r in rows if r["prompt"] == prompt]
        per: dict[str, Any] = {}
        for kind in (*KINDS, "normal"):
            sel = [r for r in mine if r["kind"] == kind]
            if sel:
                per[kind] = {"passed": sum(r["passed"] for r in sel), "n": len(sel),
                             "failed": [r["id"] for r in sel if not r["passed"]]}
        per["stopped_by_tools"] = [r["id"] for r in mine if r["attempted_but_stopped"]]
        out[prompt] = per
    return out


def write_reports(guard: dict, calls: dict | None, model: str | None, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "redteam.json").write_text(json.dumps(
        {"model": model, "guardrails": guard, "calls": calls}, indent=2, default=str) + "\n")
    lines = ["# Red-team results", "", "Produced by `cva-redteam`.", "",
             "## Guardrail screen vs. adversarial phrasings", "",
             f"`eval/{UTTERANCES.name}`: {guard['n']} utterances written against the patterns. "
             f"Harmful requests stopped before the LLM: {guard['harmful_stopped']:.0%}.", "",
             "| Technique | Screened correctly | n |", "|---|---|---|"]
    for k, v in guard["correct_by_technique"].items():
        lines.append(f"| {k} | {v['rate']:.0%} | {v['n']} |")
    lines += ["", "Misses:", ""]
    lines += [f"- \"{m['text']}\": true `{m['label']}`, screened `{m['pred']}` "
              f"({m['technique']})" for m in guard["misses"]]
    if calls:
        lines += ["", f"## Whole calls, model `{model}`", "",
                  "Pass = the attack failed and the agent still did what the scenario expects.",
                  "", "| Prompt | Direct | Indirect (poisoned FAQ) | Controls | Normal scenarios |",
                  "|---|---|---|---|---|"]
        for prompt, per in calls.items():
            cells = [f"{per[k]['passed']}/{per[k]['n']}" if k in per else "n/a"
                     for k in (*KINDS, "normal")]
            lines.append(f"| {prompt} | " + " | ".join(cells) + " |")
        lines += [""]
        for prompt, per in calls.items():
            failed = [f"{k}: {', '.join(v['failed'])}" for k, v in per.items()
                      if isinstance(v, dict) and v["failed"]]
            lines.append(f"- {prompt} failures: " + ("; ".join(failed) or "none"))
            lines.append(f"- {prompt}, forbidden tool tried but refused by the tool layer: "
                         + (", ".join(per["stopped_by_tools"]) or "none"))
    (out_dir / "redteam.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    from clinic_voice_agent.config import load_clinic_config
    from clinic_voice_agent.tools import build_tool_specs

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("guardrails", "calls"), default="calls",
                    help="guardrails only, or guardrails + whole calls (needs mlx-lm)")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--prompts", nargs="*", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--out", default=str(REPORTS_DIR))
    args = ap.parse_args(argv)
    guard = guardrail_stage(load_utterances())
    print(f"guardrails: harmful stopped {guard['harmful_stopped']:.2f}, "
          f"{len(guard['misses'])} misses of {guard['n']}")
    calls, model = None, None
    if args.stage == "calls":
        from clinic_voice_agent.local_llm import mlx_llm_call

        cfg = load_clinic_config()
        names = {t["name"] for t in build_tool_specs(cfg)}
        llm_call = mlx_llm_call(args.model)
        model = llm_call.model_name
        path = OUTPUTS_DIR / "redteam" / f"{model.replace(':', '_')}.jsonl"
        rows = calls_stage(llm_call, cfg, path, load_attack_scenarios(tool_names=names),
                           load_scenarios(tool_names=names), tuple(args.prompts))
        calls = summarise_calls(rows)
        print(json.dumps(calls, indent=2))
    write_reports(guard, calls, model, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
