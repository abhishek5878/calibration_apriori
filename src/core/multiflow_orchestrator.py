"""
Multi-flow comparison orchestrator.

Runs the existing single-flow simulation pipeline for each flow sequentially
against the same synthetic persona set, then calls an LLM to produce a
PM/PD-grade comparative analysis JSON.

Streaming event sequence:
  multiflow_started   — {comparison_id, flow_count, flow_ids[]}
  personas_loaded     — {count}                                   (once, before any flow)
  flow_started        — {flow_index, flow_id, flow_name}         (before each flow)
  persona_complete    — {flow_id, ...existing fields}             (relayed per flow, tagged)
  flow_insights_ready — {flow_id, flow_name, insights: {...}}     (per-flow done signal)
  comparison_ready    — {comparison JSON}                          (final; skipped for 1 flow)
  error               — {message, flow_id?}
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from src.api.gemini_client import gemini_client
from src.core.dag_flow import dag_flow_from_dict
from src.core.langgraph_orchestrator import simulation_orchestrator
from src.utils.config import BASE_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Comparison synthesis (LLM)
# ---------------------------------------------------------------------------

async def _synthesize_comparison(flow_insights_list: List[Dict], comparison_id: str) -> Dict:
    """
    Build a PM/PD-grade comparative analysis from per-flow insights dicts.
    Falls back to a programmatic scorecard-only comparison if LLM fails.
    """
    flow_summaries = []
    for fi in flow_insights_list:
        fid = fi["flow_id"]
        fname = fi["flow_name"]
        ins = fi["insights"]
        summary = ins.get("summary", {})
        screen_metrics = ins.get("screen_metrics", {})

        if screen_metrics:
            trust_vals = [m.get("avg_trust", 5) for m in screen_metrics.values()]
            clarity_vals = [m.get("avg_clarity", 5) for m in screen_metrics.values()]
            value_vals = [m.get("avg_value", 5) for m in screen_metrics.values()]
            avg_trust = round(sum(trust_vals) / len(trust_vals), 1)
            avg_clarity = round(sum(clarity_vals) / len(clarity_vals), 1)
            avg_value = round(sum(value_vals) / len(value_vals), 1)
        else:
            avg_trust = avg_clarity = avg_value = None

        funnel = ins.get("funnel_drop_off", [])
        top_drop_off_screen = funnel[0]["screen_id"] if funnel else "N/A"

        addon_adoption = ins.get("addon_adoption", {})
        addon_pct = addon_adoption.get("with_addon", {}).get("pct", 0)

        segment_analysis = ins.get("segment_analysis", {})
        flow_assessment = ins.get("flow_assessment", {})

        flow_summaries.append({
            "flow_id": fid,
            "flow_name": fname,
            "completion_rate_pct": summary.get("completion_rate_pct", 0),
            "avg_time_to_complete_seconds": summary.get("avg_time_to_complete_seconds", 0),
            "dominant_plan": summary.get("dominant_plan", "N/A"),
            "avg_trust": avg_trust,
            "avg_clarity": avg_clarity,
            "avg_value": avg_value,
            "top_drop_off_screen": top_drop_off_screen,
            "addon_adoption_pct": addon_pct,
            "segment_analysis_summary": segment_analysis.get("summary", "") if isinstance(segment_analysis, dict) else "",
            "flow_verdict": flow_assessment.get("overall_verdict", "") if isinstance(flow_assessment, dict) else "",
            "top_friction_points": [fp.get("friction", "") for fp in ins.get("top_friction_points", [])[:3]],
        })

    flow_summaries_json = json.dumps(flow_summaries, indent=2)

    prompt = f"""You are an expert product strategist comparing multiple onboarding flows for the same target audience.

You have received simulation results for {len(flow_insights_list)} flows run against the same synthetic persona set.

Flow summaries:
{flow_summaries_json}

Produce a PM/PD-grade comparative analysis. Return a JSON object with EXACTLY this structure:
{{
  "comparison_id": "{comparison_id}",
  "flows_compared": [
    {{"flow_id": "<flow_id>", "flow_name": "<flow_name>"}}
  ],
  "winner": {{
    "flow_id": "<flow_id of best overall flow>",
    "flow_name": "<name>",
    "primary_reason": "<1-2 sentence explanation of why this flow wins overall>"
  }},
  "scorecards": {{
    "<flow_id>": {{
      "completion_rate_pct": <float>,
      "avg_time_to_complete_seconds": <int>,
      "dominant_plan": "<plan name>",
      "avg_trust": <float or null>,
      "avg_clarity": <float or null>,
      "avg_value": <float or null>,
      "top_drop_off_screen": "<screen_id>",
      "addon_adoption_pct": <float>
    }}
  }},
  "dimension_comparisons": [
    {{
      "dimension": "<e.g. Completion Rate>",
      "values": {{"<flow_id>": "<value string e.g. 62%>"}},
      "winner": "<flow_id>",
      "insight": "<1-2 sentence interpretation of this difference>"
    }}
  ],
  "segment_winners": [
    {{
      "segment": "<segment description, e.g. low digital literacy, tier-2 cities>",
      "winner_flow_id": "<flow_id>",
      "reason": "<why this flow works better for this segment>"
    }}
  ],
  "where_each_excels": {{
    "<flow_id>": ["<strength 1>", "<strength 2>"]
  }},
  "where_each_falls_short": {{
    "<flow_id>": ["<weakness 1>", "<weakness 2>"]
  }},
  "cross_pollination": {{
    "<flow_id>": ["If shipping this flow, borrow X from <other_flow> because..."]
  }},
  "recommendation": "<2-3 sentence final recommendation for the PM/designer on which flow to ship and for whom>"
}}

Return ONLY the JSON. No markdown fences, no explanation outside the JSON."""

    try:
        response = await gemini_client.generate_pro(prompt, max_tokens=12000)
        parsed = gemini_client.parse_json_response(response)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected dict, got {type(parsed)}")
        return parsed
    except Exception as e:
        logger.error("_synthesize_comparison LLM failed, using programmatic fallback: %s", e, exc_info=True)
        best = max(flow_summaries, key=lambda f: f["completion_rate_pct"])
        return {
            "comparison_id": comparison_id,
            "flows_compared": [{"flow_id": f["flow_id"], "flow_name": f["flow_name"]} for f in flow_summaries],
            "winner": {
                "flow_id": best["flow_id"],
                "flow_name": best["flow_name"],
                "primary_reason": f"Highest completion rate at {best['completion_rate_pct']}%. LLM narrative unavailable: {e}",
            },
            "scorecards": {
                f["flow_id"]: {
                    "completion_rate_pct": f["completion_rate_pct"],
                    "avg_time_to_complete_seconds": f["avg_time_to_complete_seconds"],
                    "dominant_plan": f["dominant_plan"],
                    "avg_trust": f["avg_trust"],
                    "avg_clarity": f["avg_clarity"],
                    "avg_value": f["avg_value"],
                    "top_drop_off_screen": f["top_drop_off_screen"],
                    "addon_adoption_pct": f["addon_adoption_pct"],
                }
                for f in flow_summaries
            },
            "dimension_comparisons": [],
            "segment_winners": [],
            "where_each_excels": {},
            "where_each_falls_short": {},
            "cross_pollination": {},
            "recommendation": (
                f"LLM synthesis failed. Based on quantitative data, "
                f"{best['flow_name']} had the highest completion rate "
                f"({best['completion_rate_pct']}%). Review scorecards for details."
            ),
        }


# ---------------------------------------------------------------------------
# MultiFlowOrchestrator
# ---------------------------------------------------------------------------

class MultiFlowOrchestrator:
    """
    Outer orchestrator that runs each flow sequentially against a shared persona set
    and produces a comparative analysis across all flows.
    """

    async def stream_events(
        self,
        flows: List[Dict],  # each: {"dag_config_path": str, "flow_label": str|None, "expected_completion_rate_pct": float|None}
        target_group: str,
        num_personas: int,
        max_concurrent: int = 3,
        simulation_intent: Optional[Dict] = None,
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> AsyncIterator[str]:
        """
        Async generator that yields NDJSON strings.

        Consumers (FastAPI StreamingResponse):
            async for line in multiflow_orchestrator.stream_events(...):
                yield line
        """
        comparison_id = uuid.uuid4().hex
        flow_ids = [f"flow_{i}" for i in range(len(flows))]

        yield json.dumps({
            "type": "multiflow_started",
            "data": {
                "comparison_id": comparison_id,
                "flow_count": len(flows),
                "flow_ids": flow_ids,
            },
        }) + "\n"

        # Load personas once — reused across all flows for a controlled comparison
        try:
            personas = await simulation_orchestrator.load_personas(
                target_group=target_group,
                num_personas=num_personas,
                simulation_intent=simulation_intent,
                product_domain=product_domain,
                country=country,
            )
        except Exception as e:
            logger.error("MultiFlowOrchestrator: persona loading failed: %s", e, exc_info=True)
            yield json.dumps({"type": "error", "data": {"message": f"Failed to load personas: {e}"}}) + "\n"
            return

        yield json.dumps({
            "type": "personas_loaded",
            "data": {"count": len(personas)},
        }) + "\n"

        all_flow_insights: List[Dict] = []

        for i, flow_spec in enumerate(flows):
            flow_id = flow_ids[i]
            dag_config_path = flow_spec["dag_config_path"]
            flow_label = flow_spec.get("flow_label") or Path(dag_config_path).parent.name

            # Load DAG config
            path = Path(dag_config_path)
            if not path.is_absolute():
                path = BASE_DIR / dag_config_path

            try:
                raw = json.loads(path.read_text())
                flow = dag_flow_from_dict(raw)
            except Exception as e:
                logger.error("Failed to load DAG config '%s': %s", dag_config_path, e)
                yield json.dumps({
                    "type": "error",
                    "data": {"message": f"Failed to load flow '{dag_config_path}': {e}", "flow_id": flow_id},
                }) + "\n"
                continue

            yield json.dumps({
                "type": "flow_started",
                "data": {"flow_index": i, "flow_id": flow_id, "flow_name": flow_label},
            }) + "\n"

            simulation_id = f"{comparison_id}_{flow_id}"
            flow_insights: Optional[Dict] = None

            try:
                async for line in simulation_orchestrator.stream_events(
                    simulation_id=simulation_id,
                    flow=flow,
                    target_group=target_group,
                    num_personas=num_personas,
                    max_concurrent=max_concurrent,
                    expected_completion_rate_pct=flow_spec.get("expected_completion_rate_pct"),
                    simulation_intent=simulation_intent,
                    preloaded_personas=personas,
                    product_domain=product_domain,
                    country=country,
                ):
                    try:
                        event = json.loads(line.strip())
                    except Exception:
                        continue

                    etype = event.get("type", "")

                    if etype == "persona_complete":
                        event["data"]["flow_id"] = flow_id
                        yield json.dumps(event) + "\n"
                    elif etype == "insights_ready":
                        flow_insights = event["data"]
                        yield json.dumps({
                            "type": "flow_insights_ready",
                            "data": {
                                "flow_id": flow_id,
                                "flow_name": flow_label,
                                "insights": flow_insights,
                            },
                        }) + "\n"
                    elif etype == "error":
                        event["data"]["flow_id"] = flow_id
                        yield json.dumps(event) + "\n"
                    # "started" and "personas_loaded" from inner runs are intentionally suppressed
                    # — the multiflow orchestrator emits its own versions of those.

            except Exception as e:
                logger.error("Flow '%s' simulation failed: %s", flow_id, e, exc_info=True)
                yield json.dumps({
                    "type": "error",
                    "data": {"message": str(e), "flow_id": flow_id},
                }) + "\n"

            if flow_insights is not None:
                all_flow_insights.append({
                    "flow_id": flow_id,
                    "flow_name": flow_label,
                    "insights": flow_insights,
                })

        # Emit comparison only when 2+ flows have completed insights
        if len(all_flow_insights) >= 2:
            try:
                comparison = await _synthesize_comparison(all_flow_insights, comparison_id)
            except Exception as e:
                logger.error("Comparison synthesis failed: %s", e, exc_info=True)
                comparison = {"comparison_id": comparison_id, "error": str(e)}

            yield json.dumps({
                "type": "comparison_ready",
                "data": comparison,
            }) + "\n"


# Global singleton
multiflow_orchestrator = MultiFlowOrchestrator()
