import sys, json, requests
from pathlib import Path
from dataclasses import dataclass
from typing import List
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.common import cfg, logger


RULES = [
    (10, "CRITICAL_DEFECT_HIGH_RISK",
     lambda v, f: v.get("defect_found") and v.get("max_confidence", 0) >= 0.80 and f.get("failure_risk") in ("critical", "high"),
     "HALT_PRODUCTION"),
    (8, "DEFECT_MEDIUM_RISK",
     lambda v, f: v.get("defect_found") and f.get("failure_risk") in ("medium", "high"),
     "SCHEDULE_MAINTENANCE"),
    (7, "HIGH_FORECAST_NO_DEFECT",
     lambda v, f: not v.get("defect_found") and f.get("failure_risk") in ("critical", "high"),
     "PREDICTIVE_INSPECTION"),
    (4, "DEFECT_LOW_RISK",
     lambda v, f: v.get("defect_found") and f.get("failure_risk") == "low",
     "MONITOR_AND_LOG"),
    (1, "ALL_CLEAR",
     lambda v, f: not v.get("defect_found") and f.get("failure_risk") == "low",
     "NORMAL_OPERATION"),
]

ACTION_META = {
    "HALT_PRODUCTION":      ("critical", "Stop production immediately. Dispatch maintenance. Do not resume until cleared by QC."),
    "SCHEDULE_MAINTENANCE": ("warning",  "Schedule maintenance within 48h. Reduce load by 20%. Monitor defect propagation."),
    "PREDICTIVE_INSPECTION":("warning",  "No visual defect, but sensor risk is high. Full inspection within 72h."),
    "MONITOR_AND_LOG":      ("info",     "Defect logged. Risk is low. Increase inspection frequency to every 8h."),
    "NORMAL_OPERATION":     ("info",     "All systems nominal. Maintain standard monitoring schedule."),
}


def apply_rules(vision, forecast):
    triggered = [(p, name, action) for p, name, cond, action in RULES if _safe_eval(cond, vision, forecast)]
    if not triggered:
        return {"action": "NORMAL_OPERATION", "rule": "DEFAULT", "priority": 0}
    p, name, action = max(triggered, key=lambda x: x[0])
    return {"action": action, "rule": name, "priority": p}


def _safe_eval(cond, v, f):
    try: return cond(v, f)
    except: return False


@dataclass
class Decision:
    action: str
    confidence: float
    severity: str
    rule: str
    trace: List[str]
    evidence: List[str]
    recommendation: str
    llm_explanation: str


class ReasoningEngine:
    def __init__(self, config=None):
        self.config = config or cfg()
        self.host = self.config["reasoning"]["host"]
        self.llm = self.config["reasoning"]["model"]

    def _ollama_up(self):
        try:
            return requests.get(f"{self.host}/api/tags", timeout=2).status_code == 200
        except:
            return False

    def _call_llm(self, vision, forecast, knowledge, symbolic):
        kb_ctx = "\n".join(
            f"  [{c['source']} p.{c['page']}]: {c['content'][:280]}"
            for c in knowledge.get("chunks", [])
        )
        prompt = f"""SENTINEL REASONING REQUEST
---
VISION: {vision.get('summary')}
Detections: {json.dumps(vision.get('detections', [])[:3])}

FORECAST: RUL={forecast.get('current_rul')} | Risk={forecast.get('failure_risk','?').upper()} | Trend={forecast.get('trend','?')}
{forecast.get('summary')}

KNOWLEDGE BASE:
{kb_ctx or '  No documents retrieved.'}

SYMBOLIC RULE TRIGGERED: {symbolic['rule']} → {symbolic['action']}
---
Provide:
1. DECISION (one of: HALT_PRODUCTION / SCHEDULE_MAINTENANCE / PREDICTIVE_INSPECTION / MONITOR_AND_LOG / NORMAL_OPERATION)
2. CONFIDENCE (0.0-1.0)
3. REASONING (3-4 concise steps)
4. EVIDENCE (what drove this)
5. ACTION (specific instruction for plant operator)
"""
        try:
            r = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.llm,
                    "messages": [
                        {"role": "system", "content": self.config["reasoning"]["system_prompt"]},
                        {"role": "user", "content": prompt},
                    ],
                    "options": {"temperature": self.config["reasoning"]["temperature"], "num_predict": self.config["reasoning"]["max_tokens"]},
                    "stream": False,
                },
                timeout=120,
            )
            return r.json()["message"]["content"]
        except Exception as e:
            return f"[LLM unavailable — symbolic reasoning applied]\nRun: ollama serve && ollama pull {self.llm}\nError: {e}"

    def decide(self, vision: dict, forecast: dict, knowledge: dict) -> Decision:
        symbolic = apply_rules(vision, forecast)
        action = symbolic["action"]
        severity, recommendation = ACTION_META.get(action, ACTION_META["NORMAL_OPERATION"])

        trace = [
            f"[Perception] {'Defect detected' if vision.get('defect_found') else 'No defect'}: {vision.get('dominant_defect', 'none')} @ {vision.get('max_confidence', 0):.1%}",
            f"[Forecast] RUL={forecast.get('current_rul', 'N/A')} — risk={forecast.get('failure_risk','?').upper()}, trend={forecast.get('trend','?')}",
            f"[Symbolic] Rule '{symbolic['rule']}' triggered (priority {symbolic['priority']}) → {action}",
            f"[KB] {len(knowledge.get('chunks', []))} relevant chunks retrieved from industrial knowledge base",
            f"[Decision] Converged on '{action}' based on neural + symbolic evidence",
        ]

        evidence = []
        if vision.get("defect_found"):
            evidence.append(f"Vision: {vision.get('dominant_defect')} @ {vision.get('max_confidence', 0):.1%}")
        if forecast.get("failure_risk") in ("high", "critical"):
            evidence.append(f"Forecast: RUL={forecast.get('current_rul')} ({forecast.get('failure_risk').upper()})")
        for c in knowledge.get("chunks", [])[:2]:
            evidence.append(f"KB: {c['source']} p.{c['page']} (score={c['score']})")

        risk_map = {"low": 0.2, "medium": 0.5, "high": 0.8, "critical": 0.95}
        vc = vision.get("max_confidence", 0.5) if vision.get("defect_found") else 0.5
        fc = risk_map.get(forecast.get("failure_risk", "low"), 0.5)
        rc = symbolic["priority"] / 10.0
        confidence = round(0.4*vc + 0.35*fc + 0.25*rc, 3)

        llm_out = self._call_llm(vision, forecast, knowledge, symbolic) if self._ollama_up() else (
            f"[Ollama offline]\nRule: {symbolic['rule']}\nAction: {action}\nStart Ollama: ollama serve && ollama pull {self.llm}"
        )

        return Decision(action, confidence, severity, symbolic["rule"], trace, evidence, recommendation, llm_out)

    def decide_dict(self, vision, forecast, knowledge) -> dict:
        d = self.decide(vision, forecast, knowledge)
        return {
            "action": d.action, "confidence": d.confidence, "severity": d.severity,
            "rule": d.rule, "trace": d.trace, "evidence": d.evidence,
            "recommendation": d.recommendation, "llm_explanation": d.llm_explanation,
        }
