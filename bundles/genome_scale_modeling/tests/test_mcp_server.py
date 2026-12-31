"""Test contract: the provider advertises and serves only its reviewed MCP operations.

How: connect an in-process FastMCP client, compare discovery with the bundle
allowlist, call each tool with arguments the catalog answers or refuses before
any solver starts, and replace the two analysis functions with recorders to
check which values each analysis call receives.
Out of scope: solver results, the OPAL outer investigator and Bedrock planning
loop.
"""

from __future__ import annotations

import inspect

import anyio
import pytest
from fastmcp import Client

from genome_scale_modeling import analyses, mcp_server
from genome_scale_modeling.mcp_server import mcp


REQUIRED_AND_OPTIONAL_PARAMETERS = {
    "list_models": (set(), {"query"}),
    "inspect_model": ({"model"}, set()),
    "run_cobra_task": (
        {"task", "model"},
        {"reactions", "objective", "fraction_of_optimum", "loopless"},
    ),
    "list_micom_presets": (set(), {"query"}),
    "run_micom_tradeoff": (
        set(),
        {"models", "abundances", "medium", "fraction", "fluxes", "pfba", "preset"},
    ),
}


def test_mcp_server_discovers_exact_reviewed_tool_set():
    """MCP discovery returns the five catalog, COBRA, and MICOM operations.

    Each tool advertises its documented parameters and requires no others.
    """

    async def discover():
        async with Client(mcp) as client:
            return await client.list_tools()

    tools = anyio.run(discover)

    assert sorted(tool.name for tool in tools) == sorted(REQUIRED_AND_OPTIONAL_PARAMETERS)
    for tool in tools:
        required, optional = REQUIRED_AND_OPTIONAL_PARAMETERS[tool.name]
        assert set(tool.inputSchema.get("required", [])) == required
        assert set(tool.inputSchema["properties"]) >= required | optional


def test_mcp_list_calls_filter_by_the_requested_name(preset_workspace):
    """Each list tool returns only the entries that match the caller's query."""
    preset_workspace()

    models = _call_tool("list_models", {"query": "IDP"})
    matching_presets = _call_tool("list_micom_presets", {"query": "tiny"})
    other_presets = _call_tool("list_micom_presets", {"query": "absent"})

    assert [model["model_id"] for model in models["models"]] == ["IDP_Cit"]
    assert [preset["preset_id"] for preset in matching_presets["presets"]] == ["tiny_default"]
    assert other_presets["presets"] == []


@pytest.mark.parametrize(
    ("tool_name", "arguments", "refusal"),
    [
        ("inspect_model", {"model": "absent model"}, "absent model"),
        ("run_cobra_task", {"task": "fba", "model": "absent model"}, "absent model"),
        ("run_cobra_task", {"task": "pfba", "model": "absent model"}, "absent model"),
        ("run_cobra_task", {"task": "fva", "model": "absent model"}, "absent model"),
        (
            "run_micom_tradeoff",
            {
                "models": ["WT_Cit", "IDP_Cit"],
                "abundances": [0.5, 0.6],
                "medium": {"EX_substrate_m": 10.0},
                "fraction": 0.5,
            },
            "sum to 1.0",
        ),
        ("run_micom_tradeoff", {"preset": "tiny_default", "fraction": 1.5}, "fraction"),
    ],
)
def test_mcp_analysis_calls_report_the_refused_argument(
    preset_workspace,
    tool_name,
    arguments,
    refusal,
):
    """An analysis call with one invalid value names it and claims no solver receipt.

    The invalid values are a model absent from the catalog, abundances that sum
    to 1.1, and a tradeoff fraction above one.
    """
    preset_workspace()

    result = _call_tool(tool_name, arguments)

    assert result["ok"] is False
    assert result["successful_solver_receipt"] is False
    assert refusal in result["error"]


@pytest.mark.parametrize(
    ("task", "fluxes", "pfba"),
    [("fva", True, False), ("pfba", False, True)],
)
def test_mcp_analysis_calls_forward_every_argument(monkeypatch, task, fluxes, pfba):
    """Each analysis tool passes every caller value to the matching analysis parameter.

    Recorders replace the COBRA and MICOM analysis functions, so no model loads
    and no solver runs. Every optional value other than the two flags differs
    from its default. The two cases change the COBRA task and set the MICOM flux and pFBA
    flags to opposite values, so a fixed task or a dropped or swapped flag
    fails one of them.
    """
    received = {}
    monkeypatch.setattr(
        mcp_server,
        "execute_cobra_task",
        _recording_stand_in(analyses.run_cobra_task, received),
    )
    monkeypatch.setattr(
        mcp_server,
        "execute_micom_tradeoff",
        _recording_stand_in(analyses.run_micom_tradeoff, received),
    )

    _call_tool(
        "run_cobra_task",
        {
            "task": task,
            "model": "WT_Cit",
            "reactions": ["GND", "ZWF"],
            "objective": "BIOMASS",
            "fraction_of_optimum": 0.9,
            "loopless": True,
        },
    )
    _call_tool(
        "run_micom_tradeoff",
        {
            "models": ["WT_Cit", "IDP_Cit"],
            "abundances": [0.25, 0.75],
            "medium": {"EX_substrate_m": 10.0},
            "fraction": 0.5,
            "fluxes": fluxes,
            "pfba": pfba,
            "preset": "tiny_default",
        },
    )

    assert received["run_cobra_task"] == {
        "task": task,
        "model_name": "WT_Cit",
        "reactions": ["GND", "ZWF"],
        "objective": "BIOMASS",
        "fraction_of_optimum": 0.9,
        "loopless": True,
    }
    assert received["run_micom_tradeoff"] == {
        "model_names": ["WT_Cit", "IDP_Cit"],
        "abundances": [0.25, 0.75],
        "medium": {"EX_substrate_m": 10.0},
        "fraction": 0.5,
        "fluxes": fluxes,
        "pfba_fluxes": pfba,
        "preset_name": "tiny_default",
    }


def _recording_stand_in(analysis, received: dict):
    def record(*args, **kwargs):
        call = inspect.signature(analysis).bind(*args, **kwargs)
        call.apply_defaults()
        received[analysis.__name__] = dict(call.arguments)
        return {"ok": True}

    return record


def _call_tool(tool_name: str, arguments: dict) -> dict:
    async def call():
        async with Client(mcp) as client:
            return await client.call_tool(tool_name, arguments)

    return anyio.run(call).structured_content
