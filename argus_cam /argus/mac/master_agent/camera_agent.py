"""LangGraph StateGraph for a single camera agent pipeline."""
import logging
from typing import Dict

from langgraph.graph import StateGraph, END

from argus.mac.master_agent.state import CameraState
from argus.mac.master_agent.nodes import base_vlm, parallel_models, aggregator, alert

logger = logging.getLogger(__name__)

# Cache compiled agents per camera
_agents: Dict[str, object] = {}


def _should_alert(state: CameraState) -> str:
    """Conditional edge: route to alert or log_only based on threat_level."""
    if state.get("threat_level", "none") != "none":
        return "alert"
    return "log_only"


def get_camera_agent(cam_id: str):
    """Get or create a compiled LangGraph agent for a camera."""
    if cam_id in _agents:
        return _agents[cam_id]

    # Build the graph
    graph = StateGraph(dict)  # Use dict since CameraState is a TypedDict

    # Add nodes
    graph.add_node("base_vlm", base_vlm.run)
    graph.add_node("parallel_models", parallel_models.run)
    graph.add_node("aggregator", aggregator.run)
    graph.add_node("alert", alert.run)
    graph.add_node("log_only", alert.run_log_only)

    # Set entry point
    graph.set_entry_point("base_vlm")

    # Add edges
    graph.add_edge("base_vlm", "parallel_models")
    graph.add_edge("parallel_models", "aggregator")

    # Conditional edge from aggregator
    graph.add_conditional_edges(
        "aggregator",
        _should_alert,
        {
            "alert": "alert",
            "log_only": "log_only",
        },
    )

    # Terminal edges
    graph.add_edge("alert", END)
    graph.add_edge("log_only", END)

    # Compile without checkpointer for simplicity (avoids extra DB files)
    compiled = graph.compile()
    _agents[cam_id] = compiled

    logger.info(f"Camera agent compiled for {cam_id}")
    return compiled
