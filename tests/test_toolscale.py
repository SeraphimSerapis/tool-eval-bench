"""Toolscale: catalog validation, grid construction, grading, scoring, and CLI wiring."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import sys
from itertools import combinations_with_replacement

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.plugins._runner import wilson_interval
from tool_eval_bench.plugins.registry import available_plugins, get_plugin
from tool_eval_bench.plugins.toolscale import aggregate
from tool_eval_bench.plugins.toolscale import plugin as plugin_mod
from tool_eval_bench.plugins.toolscale import report as report_mod
from tool_eval_bench.plugins.toolscale.catalog import (
    CatalogError,
    lint_catalog,
    load_builtin_catalog,
    parse_catalog,
)
from tool_eval_bench.plugins.toolscale.grid import (
    CONTROL,
    CORRECT,
    ERROR,
    HALLUCINATED,
    NO_CALL,
    TRUNCATED,
    WRONG_FILLER,
    WRONG_NEIGHBOUR,
    GridError,
    build_items,
    grade,
    max_count,
    openai_tools,
    select_targets,
    validate_counts,
)
from tool_eval_bench.plugins.toolscale.plugin import ToolscalePlugin, similarity_check
from tool_eval_bench.plugins.toolscale.similarity import TfidfSpace, ToolSimilarity
from tool_eval_bench.plugins.toolscale.stats import (
    bootstrap_mean_interval,
    repeat_design_effect,
    sample_stddev,
    slope_per_doubling,
)

_QUALIFIERS = ("alpha", "beta", "gamma", "delta")
_ORDINALS = {"alpha": "first", "beta": "second", "gamma": "third", "delta": "fourth"}


def _catalog_data(domains=5, families=4, variants=4):
    out = []
    for d in range(domains):
        fams = []
        for f in range(families):
            vs = []
            for v in range(variants):
                q = _QUALIFIERS[v % len(_QUALIFIERS)] + ("" if v < 4 else str(v))
                vs.append(
                    {
                        "name": f"op{f}_dom{d}_{q}",
                        "qualifier": q,
                        "description": f"Operation {f} in domain {d}, {q} flavour only.",
                        "parameters": {f"key{d}": {"type": "string", "description": "Key"}},
                        "required": [f"key{d}"],
                        "query": f"Please run the {q} operation {f} for key K-{d}{f}{v}.",
                        "query_implied": f"Please run operation {f} the {_ORDINALS.get(q, 'other')} way for key K-{d}{f}{v}.",
                    }
                )
            fams.append(
                {
                    "id": f"fam{f}",
                    "description_terse": f"Run operation {f} in domain {d}.",
                    "variants": vs,
                }
            )
        out.append({"id": f"dom{d}", "families": fams})
    return {"version": "test", "domains": out}


def _parse_cat(data, source="builtin"):
    return parse_catalog(json.dumps(data).encode(), source=source)


def _catalog(**kwargs):
    return _parse_cat(_catalog_data(**kwargs))


def _items(catalog=None, **overrides):
    params = {
        "counts": [1, 4, 8, 16],
        "similarities": ["near", "related", "distinct"],
        "limit": None,
        "trials": 1,
        "seed": 7,
        **overrides,
    }
    return build_items(catalog or _catalog(), **params)


def _by_name(catalog):
    return {t.name: t for t in catalog.tools}


def _response(name, *, finish="tool_calls"):
    calls = [ProviderToolCall(id="c1", name=name, arguments_str="{}")] if name else []
    return ChatCompletionResult(content="", tool_calls=calls, finish_reason=finish)


class TestCatalogParsingAndLint:
    def test_valid_catalog_hash_strict_schema_and_degraded_levels(self):
        cat = _catalog()
        assert (len(cat.domains), len(cat.families), len(cat.tools)) == (5, 20, 80)

        data = _catalog_data()
        first = _parse_cat(data).sha256
        assert first == parse_catalog(json.dumps(data, indent=2).encode(), source="builtin").sha256
        data["domains"][0]["families"][0]["variants"][0]["description"] += " Changed."
        assert _parse_cat(data).sha256 != first

        tool = cat.tools[0]
        clean, terse, bare = (
            tool.to_openai_tool()["function"],
            tool.to_openai_tool("terse")["function"],
            tool.to_openai_tool("bare")["function"],
        )
        assert tool.to_openai_tool()["type"] == "function"
        assert clean["parameters"]["additionalProperties"] is False and clean["parameters"][
            "required"
        ] == ["key0"]
        assert (
            clean["description"] == tool.description
            and terse["description"] == "Run operation 0 in domain 0."
            and "description" not in bare
        )
        for deg in (terse, bare):
            assert (
                deg["name"] == tool.name
                and deg["parameters"]["required"] == clean["parameters"]["required"]
            )
            assert all("description" not in p for p in deg["parameters"]["properties"].values())
        assert "description" in tool.parameters["key0"]
        with pytest.raises(ValueError, match="unknown description level"):
            tool.to_openai_tool("vague")

        data2 = _catalog_data()
        data2["domains"][0]["families"][0]["variants"][0]["parameters"]["key0"].update(
            title="Alpha key", examples=["alpha flavour"], enum=["K-000", "K-001"]
        )
        t2 = _parse_cat(data2, "custom").tools[0]
        for lvl in ("terse", "bare"):
            assert t2.to_openai_tool(lvl)["function"]["parameters"]["properties"]["key0"] == {
                "type": "string",
                "enum": ["K-000", "K-001"],
            }
        assert (
            t2.to_openai_tool()["function"]["parameters"]["properties"]["key0"]["title"]
            == "Alpha key"
        )
        with pytest.raises(CatalogError, match="not valid JSON"):
            parse_catalog(b"{nope", source="custom")

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda d: d["domains"][0]["families"][0]["variants"].pop(), "at least 4 are needed"),
            (lambda d: d["domains"][0]["families"].pop(), "at least 4 are needed"),
            (
                lambda d: d["domains"][1]["families"][0]["variants"][0].update(
                    name=d["domains"][0]["families"][0]["variants"][0]["name"]
                ),
                "duplicate tool name",
            ),
            (
                lambda d: d["domains"][0]["families"][0]["variants"][0].update(name="bad name!"),
                "name must match",
            ),
            (
                lambda d: d["domains"][0]["families"][0]["variants"][0].update(required=["nope"]),
                "not declared",
            ),
            (
                lambda d: d["domains"][0]["families"][0]["variants"][0].update(
                    parameters={"x": {"type": "object"}}
                ),
                "needs a 'type'",
            ),
            (
                lambda d: d["domains"][0]["families"][0]["variants"][0].update(query=" "),
                "'query' must be a non-empty string",
            ),
            (lambda d: d.pop("version"), "version"),
            (lambda d: d.update(domains=d["domains"][:1]), "two"),
        ],
    )
    def test_rejects_invalid_catalogs(self, mutate, message):
        data = _catalog_data()
        mutate(data)
        with pytest.raises(CatalogError, match=message):
            _parse_cat(data, "custom")

    def test_lint_rules(self):
        assert lint_catalog(_catalog()) == []
        for field_updates, expected in (
            ({"query": "Run operation 0 for key K-1."}, "does not name qualifier 'alpha'"),
            (
                {"query": "Run the alpha operation 0, not beta, for K-1."},
                "sibling qualifier 'beta'",
            ),
            ({"query": "Call op0_dom0_alpha with alpha for key K-1."}, "contains tool name"),
            (
                {"query_implied": "Run the alpha operation 0 for K-1."},
                "implied query names its qualifier 'alpha'",
            ),
            (
                {"query_implied": "Run operation 0, not the beta one, for K-1."},
                "implied query names sibling qualifier 'beta'",
            ),
            ({"name": "op0_dom0_generic"}, "does not carry qualifier"),
        ):
            d = _catalog_data()
            d["domains"][0]["families"][0]["variants"][0].update(field_updates)
            assert any(expected in f for f in lint_catalog(_parse_cat(d, "custom")))

        d_sub = _catalog_data()
        d_sub["domains"][0]["families"][0]["variants"][1].update(
            name="op0_dom0_super_alpha",
            qualifier="super alpha",
            query="Please run the super alpha operation 0 for key K-001.",
        )
        assert lint_catalog(_parse_cat(d_sub, "custom")) == []

        d_word = _catalog_data()
        v = d_word["domains"][0]["families"][0]["variants"][1]
        v.update(
            name="op0_dom0_same_day",
            qualifier="same day",
            query="Please run the same day operation 0 for key K-001.",
            query_implied="Please run operation 0 so it is done the same evening, key K-001.",
        )
        assert any("qualifier word 'same'" in f for f in lint_catalog(_parse_cat(d_word, "custom")))
        v["query_implied"] = "Please run operation 0 before the day ends, key K-001."
        assert lint_catalog(_parse_cat(d_word, "custom")) == []

        for terse_txt, needle in (
            ("Run the alpha operation.", "terse description names qualifier 'alpha'"),
            ("Run op0_dom0_alpha for a key.", "terse description contains tool name"),
        ):
            dt = _catalog_data()
            dt["domains"][0]["families"][0]["description_terse"] = terse_txt
            assert any(needle in f for f in lint_catalog(_parse_cat(dt, "custom")))


class TestGridAndGrading:
    def test_validation_and_targets(self):
        cat = _catalog()
        assert max_count(cat) == 17 and max_count(cat, "crowded") == 56
        d5 = _catalog_data()
        extra = {
            **d5["domains"][1]["families"][0]["variants"][0],
            "name": "op0_dom1_epsilon",
            "qualifier": "epsilon",
            "query": "epsilon op K-1.",
        }
        d5["domains"][1]["families"][0]["variants"].append(extra)
        assert max_count(_parse_cat(d5, "custom"), "crowded") == 56

        with pytest.raises(GridError, match="crowded fillers reach 56"):
            validate_counts([32], cat)
        assert validate_counts([32], cat, ["sparse", "crowded"]) == [32]
        assert validate_counts([8, 1, 4, 8], cat) == [1, 4, 8]
        with pytest.raises(GridError, match="maximum of 56"):
            validate_counts([57], cat, ["sparse", "crowded"])
        for bad in (0, 2, 3, 18):
            with pytest.raises(GridError):
                validate_counts([bad], cat)

        beyond = _items(cat, counts=[16, 32, 56], densities=["sparse", "crowded"])
        assert {i.count for i in beyond if i.density == "sparse"} == {16}
        assert {i.count for i in beyond if i.density == "crowded"} == {16, 32, 56}
        assert all(
            len(i.tools) == i.count == len({t.name for t in i.tools})
            and [r for _, r in i.roles].count("neighbour") == 3
            for i in beyond
        )
        assert {len(i.tools) for i in _items(counts=[17], similarities=["distinct"], limit=4)} == {
            17
        }

        t20 = select_targets(cat, None, seed=1)
        assert len(t20) == 20 and len({(t.domain, t.family) for t in t20}) == 20
        assert sorted(t.domain for t in select_targets(cat, 5, seed=1)) == [
            f"dom{d}" for d in range(5)
        ]
        assert len({t.name for t in select_targets(cat, 40, seed=1)}) == 40
        with pytest.raises(GridError):
            select_targets(cat, 0, seed=1)

    def test_grid_construction_tiers_nesting_cues_crowded_and_descriptions(self):
        cat = _catalog()
        tools = _by_name(cat)
        items = _items(cat)
        groups = {}
        for item in items:
            roles = [r for _, r in item.roles]
            assert (
                len(item.tools) == item.count == len({t.name for t in item.tools})
                and roles.count("target") == 1
            )
            if item.similarity == CONTROL:
                assert item.tools == (item.target,)
                continue
            assert roles.count("neighbour") == 3 and roles.count("filler") == item.count - 4
            groups.setdefault((item.target.name, item.trial, item.count), {})[item.similarity] = (
                item
            )
            nbs = [tools[n] for n, r in item.roles if r == "neighbour"]
            fls = [tools[n] for n, r in item.roles if r == "filler"]
            t = item.target
            if item.similarity == "near":
                assert all(n.domain == t.domain and n.family == t.family for n in nbs)
            elif item.similarity == "related":
                assert (
                    all(n.domain == t.domain and n.family != t.family for n in nbs)
                    and len({n.family for n in nbs}) == 3
                )
            else:
                assert all(n.domain != t.domain for n in nbs)
            assert all(f.domain != t.domain for f in fls)
            out = [(x.domain, x.family) for x in fls + nbs if x.domain != t.domain]
            assert len(out) == len(set(out))

        for by_lvl in groups.values():
            its = list(by_lvl.values())
            assert len({frozenset(n for n, r in i.roles if r == "filler") for i in its}) == 1
            assert len({tuple(dict(i.roles)[t.name] for t in i.tools) for i in its}) == 1
            assert (
                len(
                    {
                        tuple(t.name for t in i.tools if dict(i.roles)[t.name] == "filler")
                        for i in its
                    }
                )
                == 1
            )

        for tgt in {i.target.name for i in items}:
            f_cnt = {
                i.count: {n for n, r in i.roles if r == "filler"}
                for i in items
                if i.target.name == tgt and i.similarity == "near"
            }
            assert f_cnt[4] <= f_cnt[8] <= f_cnt[16] and len(f_cnt[16]) == 12
            pos = {
                i.count: i.position
                for i in items
                if i.target.name == tgt and i.similarity == "near"
            }
            assert abs(pos[8] - pos[16]) <= 0.5 / 7 + 0.5 / 15 + 1e-9

        assert [(i.item_id, [t.name for t in i.tools]) for i in _items(seed=3)] == [
            (i.item_id, [t.name for t in i.tools]) for i in _items(seed=3)
        ]
        layout = lambda its: [[t.name for t in i.tools] for i in its if i.count == 16]  # noqa: E731
        assert layout(_items(seed=3)) != layout(_items(seed=4))
        two = _items(seed=3, trials=2)
        t0, t1 = [i for i in two if i.trial == 0], [i for i in two if i.trial == 1]
        assert len(t0) == len(t1) and layout(t0) != layout(t1)

        cue_pairs = {}
        for item in _items(cues=["literal", "implied"], counts=[1, 8]):
            cue_pairs.setdefault((item.target.name, item.trial, item.count, item.similarity), {})[
                item.cue
            ] = item
        assert cue_pairs and all(set(p) == {"literal", "implied"} for p in cue_pairs.values())
        for p in cue_pairs.values():
            lit, imp = p["literal"], p["implied"]
            assert (
                lit.tools == imp.tools
                and lit.query == lit.target.query
                and imp.query == imp.target.query_implied
            )
            assert lit.item_id.replace("/literal/", "/implied/") == imp.item_id

        both = _items(cat, counts=[1, 4, 8, 16], densities=["sparse", "crowded"])
        crowded = [i for i in both if i.density == "crowded"]
        assert {i.count for i in crowded} == {8, 16}
        for item in crowded:
            fams = {}
            for f in [tools[n] for n, r in item.roles if r == "filler"]:
                assert f.domain != item.target.domain
                fams[(f.domain, f.family)] = fams.get((f.domain, f.family), 0) + 1
            assert set(fams.values()) == {4}
            nb_fams = {
                (tools[n].domain, tools[n].family) for n, r in item.roles if r == "neighbour"
            }
            assert not nb_fams & set(fams)

        pair_dens = {}
        for item in _items(counts=[8, 16], densities=["sparse", "crowded"]):
            pair_dens.setdefault((item.target.name, item.trial, item.count, item.similarity), {})[
                item.density
            ] = item
        for p in pair_dens.values():
            sp, cr = p["sparse"], p["crowded"]
            assert [dict(sp.roles)[t.name] for t in sp.tools] == [
                dict(cr.roles)[t.name] for t in cr.tools
            ]
            assert [t.name for t in sp.tools if dict(sp.roles)[t.name] != "filler"] == [
                t.name for t in cr.tools if dict(cr.roles)[t.name] != "filler"
            ]
            assert cr.item_id.endswith("/crowded/t0")

        both816 = _items(counts=[8, 16], densities=["sparse", "crowded"])
        assert [(i.item_id, i.tools) for i in both816 if i.density == "sparse"] == [
            (i.item_id, i.tools) for i in _items(counts=[8, 16])
        ]
        for tgt in {i.target.name for i in both816}:
            by_c = {
                i.count: {n for n, r in i.roles if r == "filler"}
                for i in both816
                if i.target.name == tgt and i.density == "crowded" and i.similarity == "near"
            }
            assert by_c[8] <= by_c[16]

        desc_items = _items(counts=[1, 8], descriptions=["clean", "terse", "bare"])
        d_groups = {}
        for item in desc_items:
            d_groups.setdefault(
                (item.target.name, item.trial, item.count, item.similarity, item.cue), {}
            )[item.descriptions] = item
        assert d_groups and all(set(g) == {"clean", "terse", "bare"} for g in d_groups.values())
        for g in d_groups.values():
            assert (
                len({tuple(t.name for t in x.tools) for x in g.values()}) == 1
                and len({x.query for x in g.values()}) == 1
            )
            assert g["terse"].item_id.endswith("/terse/t0") and g["clean"].item_id.endswith(
                f"/{g['clean'].cue}/t0"
            )
        assert all(
            "description" not in t["function"]
            for t in openai_tools(next(i for i in desc_items if i.descriptions == "bare"))
        )

    def test_grid_errors_and_privacy(self):
        d_cue = _catalog_data()
        del d_cue["domains"][2]["families"][1]["variants"][3]["query_implied"]
        c_cue = _parse_cat(d_cue, "custom")
        assert _items(c_cue, cues=["literal"])
        with pytest.raises(GridError, match="1 lack one") as exc_cue:
            _items(c_cue, cues=["implied"])
        assert "op1_dom2" not in str(exc_cue.value)

        d_terse = _catalog_data()
        del d_terse["domains"][1]["families"][2]["description_terse"]
        c_terse = _parse_cat(d_terse, "custom")
        assert _items(c_terse, descriptions=["clean", "bare"])
        with pytest.raises(GridError, match="1 lack one") as exc_terse:
            _items(c_terse, descriptions=["terse"])
        assert "dom1" not in str(exc_terse.value)

        for kw, match in (
            ({"similarities": ["near", "fuzzy"]}, "unknown similarity"),
            ({"cues": ["vague"]}, "unknown cue"),
            ({"counts": [4], "densities": ["crowded"]}, r"\[4\] produce no cells"),
            ({"counts": [1, 4, 8], "densities": ["crowded"]}, r"\[4\] produce no cells"),
            ({"descriptions": ["poetic"]}, "unknown description level"),
            ({"densities": ["packed"]}, "unknown filler density"),
            ({"trials": 0}, None),
        ):
            with pytest.raises(GridError, match=match):
                _items(**kw)
        assert _items(counts=[1, 8], densities=["crowded"])

    def test_grading_outcomes(self):
        item = next(i for i in _items(counts=[8]) if i.similarity == "near")
        neighbour = next(n for n, r in item.roles if r == "neighbour")
        filler = next(n for n, r in item.roles if r == "filler")
        assert grade(item, _response(item.target.name)) == (CORRECT, item.target.name)
        assert grade(item, _response(neighbour))[0] == WRONG_NEIGHBOUR
        assert grade(item, _response(filler))[0] == WRONG_FILLER
        assert grade(item, _response("not_offered"))[0] == HALLUCINATED
        assert grade(item, _response(None, finish="stop"))[0] == NO_CALL
        assert grade(item, _response(None, finish="length"))[0] == TRUNCATED


class TestStatsAndSimilarity:
    def test_stats_and_reexports(self, monkeypatch):
        assert (
            wilson_interval(0, 10) == (0.0, 27.8)
            and wilson_interval(10, 10) == (72.2, 100.0)
            and wilson_interval(0, 0) == (0.0, 0.0)
        )
        assert slope_per_doubling([(4, 100.0), (8, 90.0), (16, 80.0)]) == pytest.approx(-10.0)
        assert slope_per_doubling([(4, 100.0)]) is None
        vals = [0.0, 100.0, 50.0, 100.0, 0.0, 100.0]
        lo, hi = bootstrap_mean_interval(vals)
        assert (lo, hi) == bootstrap_mean_interval(vals) and lo <= sum(vals) / len(vals) <= hi

        space = TfidfSpace([["invoice", "open"], ["weather", "marine"]])
        a = space.vector(["invoice", "open"])
        assert (
            space.cosine(a, a) == pytest.approx(1.0)
            and space.cosine(a, space.vector(["weather"])) == 0.0
        )
        space2 = TfidfSpace([["invoice"], ["invoice", "open"]])
        assert space2.idf("never_seen") > space2.idf("open") > space2.idf("invoice")
        assert ToolSimilarity(t.to_openai_tool() for t in _catalog().tools).between(
            LARGE_TOOLSET[0], LARGE_TOOLSET[0]
        ) == pytest.approx(1.0)

        tools = [t.to_openai_tool() for t in _catalog().tools[:4]]
        sim = ToolSimilarity(tools)
        orig, calls = sim.space.cosine, 0

        def counting(x, y):
            nonlocal calls
            calls += 1
            return orig(x, y)

        monkeypatch.setattr(sim.space, "cosine", counting)
        assert (
            sim.between(tools[0], tools[1])
            == sim.between(tools[1], tools[0])
            == sim.between(tools[0], tools[1])
            and calls == 1
        )
        assert (
            plugin_mod.summarize is aggregate.summarize
            and plugin_mod.similarity_check is aggregate.similarity_check
            and plugin_mod.render_report is report_mod.render_report
        )


class _StubAdapter:
    def __init__(self, policy=None, tools_policy=None):
        self.policy, self.tools_policy, self.requests = policy, tools_policy, []

    async def chat_completion(self, **kwargs):
        self.requests.append(kwargs)
        query, names = (
            kwargs["messages"][-1]["content"],
            [t["function"]["name"] for t in kwargs["tools"]],
        )
        if self.tools_policy is not None:
            outcome = self.tools_policy(query, names, kwargs["tools"])
        elif self.policy is not None:
            outcome = self.policy(query, names) if callable(self.policy) else self.policy
        else:
            outcome = next(n for n in names if _matches(query, n))
        if isinstance(outcome, ChatCompletionResult):
            return outcome
        if isinstance(outcome, Exception):
            raise outcome
        res = _response(outcome)
        res.prompt_tokens, res.completion_tokens = 50 * len(names), 5
        return res


def _matches(query, name):
    op, dom, q = name.split("_")
    return (
        f"{q} operation {op[2:]}" in query
        or f"operation {op[2:]} the {_ORDINALS.get(q, 'other')} way" in query
    ) and f"K-{dom[3:]}" in query


def _near_confuser(query, names):
    tgt = next(n for n in names if _matches(query, n))
    op, dom, _ = tgt.split("_")
    sibs = [n for n in names if n.startswith(f"{op}_{dom}_") and n != tgt]
    return sibs[0] if sibs else tgt


async def _run(items, adapter, catalog):
    return await ToolscalePlugin().run(
        adapter, model="m", base_url="http://x", items=items, catalog=catalog, concurrency=4
    )


# Correct answers per target and trials, then the bounds. The bounds are Wilson's for the
# counts in the comment, solved from its quadratic with 50-digit decimals.
_REPEATED_TRIAL_CELLS = [
    pytest.param([1] * 10 + [0] * 10, 1, 20.0, (29.9, 70.1), id="one-trial"),
    # Every repeat agrees: 10 of 20 again, not 30 of 60 (37.7 to 62.3) or 100 of 200.
    pytest.param([3] * 10 + [0] * 10, 3, 20.0, (29.9, 70.1), id="repeats-agree-3"),
    pytest.param([10] * 10 + [0] * 10, 10, 20.0, (29.9, 70.1), id="repeats-agree-10"),
    # 8 of 12, so 2 expected per target and a squared distance of 1 each. The effect is
    # 4/3 * 4 / (12 * 2/3 * 1/3) = 2: 4 of 6.
    pytest.param([3, 3, 1, 1], 3, 6.0, (30.0, 90.3), id="partly-agree"),
    # Targets vary less than chance alone would give: still 8 of 12, never narrower.
    pytest.param([2, 2, 2, 2], 3, 12.0, (39.1, 86.2), id="no-spread"),
    # Nothing to measure: 4 of 4, 0 of 4, and 1 of 1.
    pytest.param([3, 3, 3, 3], 3, 4.0, (51.0, 100.0), id="all-right"),
    pytest.param([0, 0, 0, 0], 3, 4.0, (0.0, 49.0), id="all-wrong"),
    pytest.param([3], 3, 1.0, (20.7, 100.0), id="one-target"),
]


def test_repeat_design_effect_with_uneven_trials() -> None:
    # 3 of 6 with 2, 1, and 3 trials: expected 1, 0.5, 1.5, so the squared distances are
    # 1, 0.25, and 0.25. The effect is 3/2 * 1.5 / (6 * 1/2 * 1/2) = 1.5.
    assert repeat_design_effect([(2, 2), (0, 1), (1, 3)]) == pytest.approx(1.5)
    # Repeats that add nothing are worth sum(trials^2) / items = 14/6, not the longest run, 3.
    assert repeat_design_effect([(2, 2), (1, 1), (3, 3)]) == pytest.approx(14 / 6)
    assert repeat_design_effect([(0, 2), (0, 1), (3, 3)]) == pytest.approx(14 / 6)


def test_repeat_design_effect_handles_empty_or_zero_trials() -> None:
    assert repeat_design_effect([]) == 1.0
    assert repeat_design_effect([(0, 0)]) == 1.0


def test_repeated_trials_never_narrow_the_interval_and_one_trial_is_unchanged() -> None:
    for targets in range(1, 7):
        for trials in range(1, 5):
            for hits in combinations_with_replacement(range(trials + 1), targets):
                correct, items = sum(hits), targets * trials
                effect = repeat_design_effect([(h, trials) for h in hits])
                low, high = wilson_interval(correct / effect, items / effect)
                plain_low, plain_high = wilson_interval(correct, items)
                assert low <= plain_low and high >= plain_high
                if trials == 1:
                    assert (effect, low, high) == (1.0, plain_low, plain_high)


@pytest.mark.asyncio
class TestToolscalePlugin:
    @pytest.fixture(autouse=True)
    def _fast_bootstrap(self, monkeypatch):
        monkeypatch.setattr(
            aggregate,
            "bootstrap_mean_interval",
            functools.partial(bootstrap_mean_interval, resamples=50),
        )

    async def test_perfect_control_requests_near_confusion_and_report_sections(self):
        cat = _catalog()
        res = await _run(_items(cat), _StubAdapter(), cat)
        assert (
            res.score == 100.0
            and res.details["control"]["literal"]["accuracy"] == 100.0
            and res.details["errors"] == 0
        )
        assert (res.details["call_rate"], res.details["accuracy_when_called"]) == (100, 100)
        assert all(e["delta"] == 0 for e in res.details["similarity_effects"])

        ctrl = await _run(_items(cat, counts=[1]), _StubAdapter(), cat)
        assert (
            ctrl.score == 100.0
            and ctrl.details["grid_items"] == ctrl.details["total"]
            and ctrl.rating.startswith("★★★★★")
        )

        items2 = _items(cat, counts=[8], similarities=["near"], limit=2)
        ad = _StubAdapter()
        await _run(items2, ad, cat)
        assert sorted([t["function"]["name"] for t in r["tools"]] for r in ad.requests) == sorted(
            [t.name for t in i.tools] for i in items2
        )
        assert all(r["stream"] is True and r["tool_choice"] == "auto" for r in ad.requests)

        near_res = await _run(_items(cat), _StubAdapter(_near_confuser), cat)
        nd = near_res.details
        near_cells, other_cells = (
            [c for c in nd["cells"] if c["similarity"] == "near"],
            [c for c in nd["cells"] if c["similarity"] != "near"],
        )
        assert all(
            c["accuracy"] == 0 and c["outcomes"]["wrong_neighbour"] == c["items"]
            for c in near_cells
        ) and all(c["accuracy"] == 100 for c in other_cells)
        near_eff = [e for e in nd["similarity_effects"] if e["versus"] == "near"]
        assert (
            near_eff
            and all(e["delta"] == 100 for e in near_eff)
            and all(e["delta"] == 0 for e in nd["count_effects"])
        )

        rep_res = await _run(_items(cat, trials=2, limit=5), _StubAdapter(_near_confuser), cat)
        rep = "\n".join(ToolscalePlugin().render_report_section(rep_res))
        for h in (
            "Accuracy When a Tool Was Called (literal cue)",
            "Call Rate (literal cue)",
            "Combined Accuracy (literal cue)",
            "Similarity Effect at Fixed N",
            "Count Effect at Fixed Similarity",
            "Error Mix",
            "Similarity Check",
            "Category L reference",
            "Accuracy by Target Position",
            "Failed Items",
        ):
            assert h in rep
        assert "±" in rep

    @pytest.mark.parametrize("count", [1, 4])
    @pytest.mark.parametrize(("hits", "trials", "effective", "bounds"), _REPEATED_TRIAL_CELLS)
    async def test_cell_interval_counts_what_repeated_trials_add(
        self, hits, trials, effective, bounds, count
    ):
        cat = _catalog()
        items = _items(cat, counts=[count], similarities=["near"], limit=len(hits), trials=trials)
        left = {item.query: hits[item.target_rank] for item in items}

        def answer(query, names):
            left[query] -= 1
            return next(n for n in names if _matches(query, n)) if left[query] >= 0 else None

        res = await _run(items, _StubAdapter(answer), cat)
        cell = res.details["control"]["literal"] if count == 1 else res.details["cells"][0]
        assert (cell["correct"], cell["items"]) == (sum(hits), len(hits) * trials)
        assert (cell["effective_items"], cell["ci_low"], cell["ci_high"]) == (effective, *bounds)
        report = "\n".join(ToolscalePlugin().render_report_section(res))
        if count == 4:
            assert f"{cell['accuracy']:.1f}% ({bounds[0]:.0f}-{bounds[1]:.0f})" in report
            assert ("wider when repeated trials" in report) == (trials > 1)

    async def test_cue_density_description_and_crowded_effects(self):
        cat = _catalog()
        p = ToolscalePlugin()

        cue_res = await _run(
            _items(cat, cues=["literal", "implied"], counts=[1, 4, 8], limit=4),
            _StubAdapter(
                lambda q, n: (
                    next(x for x in n if _matches(q, x))
                    if next(x for x in n if _matches(q, x)).split("_")[2] in q
                    else next(x for x in n if x != next(y for y in n if _matches(q, y)))
                )
            ),
            cat,
        )
        dc = cue_res.details
        assert (
            dc["by_cue"]["literal"]["accuracy_when_called"] == 100.0
            and dc["by_cue"]["implied"]["accuracy_when_called"] == 0.0
            and dc["by_cue"]["implied"]["call_rate"] == 100.0
        )
        assert (
            dc["cue_effects"]
            and all(e["delta"] == 100 for e in dc["cue_effects"])
            and set(dc["control"]) == {"literal", "implied"}
        )
        assert (
            dc["query_check"]["literal"]["margin_over_sibling"]
            > dc["query_check"]["implied"]["margin_over_sibling"]
        )
        assert all(
            h in "\n".join(p.render_report_section(cue_res))
            for h in ("Headline by Cue", "Cue Effect", "Query Check", "(implied cue)")
        )

        def crowd_victim(query, names):
            tgt = next(n for n in names if _matches(query, n))
            fams = [n.rsplit("_", 1)[0] for n in names if n != tgt]
            clustered = [n for n in names if fams.count(n.rsplit("_", 1)[0]) >= 4]
            return clustered[0] if clustered else tgt

        dens_res = await _run(
            _items(cat, counts=[4, 8, 16], densities=["sparse", "crowded"]),
            _StubAdapter(crowd_victim),
            cat,
        )
        dd = dens_res.details
        assert (
            dd["by_density"]["sparse"]["accuracy_when_called"] == 100.0
            and dd["by_density"]["crowded"]["accuracy_when_called"] == 0.0
        )
        assert dd["density_effects"] and all(e["delta"] == 100 for e in dd["density_effects"])
        assert all(
            c["outcomes"]["wrong_filler"] == c["items"]
            for c in dd["cells"]
            if c["density"] == "crowded"
        )
        assert (
            dd["similarity_check"]["filler_crowding"]["crowded"]
            > dd["similarity_check"]["filler_crowding"]["sparse"]
        )
        assert all(
            h in "\n".join(p.render_report_section(dens_res))
            for h in ("Density Effect", "Headline by Fillers", "(literal cue, crowded fillers)")
        )

        beyond_res = await _run(
            _items(cat, counts=[8, 16, 32], densities=["sparse", "crowded"], limit=6),
            _StubAdapter(),
            cat,
        )
        bd = beyond_res.details
        assert bd["counts"] == [8, 16, 32]
        assert {(e["density"], e["from_count"], e["to_count"]) for e in bd["count_effects"]} == {
            ("sparse", 8, 16),
            ("crowded", 8, 32),
        }
        assert {e["count"] for e in bd["density_effects"]} == {8, 16} and set(
            bd["similarity_check"]["filler_crowding"]
        ) == {"sparse", "crowded"}
        assert "N=32" in "\n".join(p.render_report_section(beyond_res))

        def needs_desc(query, names, tools):
            tgt = next(n for n in names if _matches(query, n))
            desc = {t["function"]["name"]: t["function"].get("description") for t in tools}
            return (
                tgt
                if desc[tgt] and "flavour" in desc[tgt]
                else next((n for n in names if n != tgt), tgt)
            )

        d_res = await _run(
            _items(
                cat,
                counts=[1, 4, 8],
                cues=["literal", "implied"],
                descriptions=["clean", "terse", "bare"],
                limit=4,
            ),
            _StubAdapter(tools_policy=needs_desc),
            cat,
        )
        dds = d_res.details
        assert (
            dds["by_descriptions"]["clean"]["accuracy_when_called"] == 100.0
            and dds["by_descriptions"]["terse"]["accuracy_when_called"] == 0.0
            and dds["by_descriptions"]["bare"]["accuracy_when_called"] == 0.0
        )
        assert (
            {e["versus"] for e in dds["description_effects"]} == {"terse", "bare"}
            and all(e["delta"] == 100 for e in dds["description_effects"])
            and {e["cue"] for e in dds["description_effects"]} == {"literal", "implied"}
        )
        assert set(dds["control"]) == {
            f"{c}, {lvl}" for c in ("literal", "implied") for lvl in ("clean", "terse", "bare")
        }
        assert (
            dds["query_check"]["literal, bare"]["query_to_target"]
            < dds["query_check"]["literal"]["query_to_target"]
        )
        assert all(
            h in "\n".join(p.render_report_section(d_res))
            for h in (
                "Description Effect",
                "Headline by Descriptions",
                "(implied cue, terse descriptions)",
            )
        )

        cr_only = await _run(
            _items(cat, counts=[1, 8, 16], densities=["crowded"], limit=4), _StubAdapter(), cat
        )
        assert (
            cr_only.details["densities"] == ["crowded"]
            and set(cr_only.details["by_density"]) == {"crowded"}
            and cr_only.details["control"]
        )
        cr_rep = "\n".join(p.render_report_section(cr_only))
        assert "sparse fillers" not in cr_rep and "Headline by Fillers" not in cr_rep

        all_sec = p.render_report_section(
            await _run(
                _items(cat, counts=[8], descriptions=["clean", "bare"], limit=3),
                _StubAdapter(),
                cat,
            )
        )
        assert any(
            ln.startswith("| all | bare |")
            for ln in all_sec[all_sec.index("### Description Effect") :]
        )

    async def test_abstention_errors_escaping_redaction_and_privacy(self, caplog):
        cat = _catalog()
        p = ToolscalePlugin()

        it_hostile = _items(cat, counts=[4], similarities=["near"], limit=2)
        h_res = await _run(
            it_hostile,
            _StubAdapter(
                lambda q, _n: (
                    _response("made|up\rname")
                    if q == it_hostile[0].target.query
                    else ChatCompletionResult(
                        content="Which | one?\r\nTell me.", finish_reason="stop"
                    )
                )
            ),
            cat,
        )
        h_rep = p.render_report_section(h_res)
        rows = [
            ln
            for ln in h_rep[
                h_rep.index(next(ln for ln in h_rep if ln.startswith("### Failed Items"))) :
            ]
            if ln.startswith("| `")
        ]
        assert len(rows) == 2 and all(
            len([c for i, c in enumerate(r) if c == "|" and r[i - 1] != "\\"]) == 5
            and "\r" not in r
            for r in rows
        )

        priv_cat = _parse_cat(_catalog_data(), "custom")
        priv_it = _items(priv_cat, counts=[4], similarities=["near"], limit=1)
        with caplog.at_level(logging.DEBUG, logger="tool_eval_bench.plugins.toolscale.plugin"):
            await _run(priv_it, _StubAdapter(RuntimeError("server exploded")), priv_cat)
        assert caplog.records and all(
            priv_it[0].target.name not in r.getMessage() for r in caplog.records
        )

        both, sparse = (
            _items(cat, counts=[8, 16], densities=["sparse", "crowded"], limit=6),
            _items(cat, counts=[8, 16], limit=6),
        )
        assert (
            similarity_check(both, cat)["nearest_by_count"]
            == similarity_check(sparse, cat)["nearest_by_count"]
        )

        it4 = _items(cat, counts=[4], similarities=["near"], limit=4)
        ab_res = await _run(
            it4,
            _StubAdapter(
                lambda q, n: (
                    ChatCompletionResult(
                        content="Which environment do you mean?", finish_reason="stop"
                    )
                    if q == it4[0].target.query
                    else next(x for x in n if _matches(q, x))
                )
            ),
            cat,
        )
        assert (
            ab_res.details["cells"][0]["accuracy"],
            ab_res.details["cells"][0]["called"],
            ab_res.details["cells"][0]["accuracy_when_called"],
        ) == (75.0, 3, 100.0)
        assert (ab_res.details["call_rate"], ab_res.details["accuracy_when_called"]) == (75, 100)
        ab_rep = "\n".join(p.render_report_section(ab_res))
        assert (
            "Accuracy When a Tool Was Called" in ab_rep
            and "*(no call)* Which environment do you mean?" in ab_rep
        )

        it_err = _items(cat, counts=[4], similarities=["distinct"], limit=4)
        err_res = await _run(
            it_err,
            _StubAdapter(
                lambda q, n: (
                    RuntimeError("server exploded")
                    if q == it_err[0].target.query
                    else next(x for x in n if _matches(q, x))
                )
            ),
            cat,
        )
        assert (
            err_res.details["errors"] == 1
            and err_res.details["incomplete"] is True
            and err_res.score == 75.0
            and err_res.details["grid_items"] == 4
        )
        assert (
            err_res.details["call_rate"] == 100.0
            and err_res.details["cells"][0]["call_rate"] == 100.0
            and err_res.details["cells"][0]["outcomes"]["error"] == 1
        )
        err_rep = "\n".join(p.render_report_section(err_res))
        assert (
            "*(request failed)* RuntimeError: server exploded" in err_rep
            and "**Call rate:** 100.0% (3/3)" in err_rep
        )

        tr_res = await _run(
            _items(cat, counts=[4], similarities=["distinct"], limit=1),
            _StubAdapter(
                ChatCompletionResult(content="[server error 400]", transport_error_status=400)
            ),
            cat,
        )
        assert (
            tr_res.details["errors"] == 1
            and (await p.run(_StubAdapter(), model="m", base_url="http://x")).score == 0.0
        )
        with pytest.raises(ValueError, match="concurrency"):
            await p.run(_StubAdapter(), model="m", base_url="http://x", items=[], concurrency=0)

        leak_res = await _run(_items(priv_cat, limit=3), _StubAdapter(_near_confuser), priv_cat)
        stored, leak_rep = (
            json.dumps(leak_res.details),
            "\n".join(p.render_report_section(leak_res)),
        )
        assert all(
            t.name not in stored
            and t.query not in stored
            and t.query not in leak_rep
            and f"`{t.name}`" not in leak_rep
            for t in priv_cat.tools
        )
        assert "withheld" in leak_rep

        builtin = load_builtin_catalog()
        one_item = build_items(
            builtin, counts=[8], similarities=["distinct"], limit=1, trials=1, seed=1
        )[:1]
        secret_url = "http://admin:s3cretP@ss@internal-llm.corp:8000/v1?api_key=sk-super-secret"
        ts_res = await p.run(
            _StubAdapter(RuntimeError(f"503 from {secret_url}/chat/completions")),
            model="m",
            base_url=secret_url,
            items=one_item,
            catalog=builtin,
        )
        ts_rep = "\n".join(p.render_report_section(ts_res))
        assert "s3cretP@ss" not in ts_rep and "sk-super-secret" not in ts_rep

        reply_msg = ChatCompletionResult(
            content="<think>missing optional filter</think>Which region should I query?",
            finish_reason="stop",
        )
        ab2 = await p.run(
            _StubAdapter(reply_msg),
            model="m",
            base_url="http://localhost:8000/v1",
            items=one_item,
            catalog=builtin,
        )
        assert (
            ab2.item_results[0]["reply"] == "Which region should I query?"
            and reply_msg.content
            == "<think>missing optional filter</think>Which region should I query?"
        )


def test_builtin_catalog_and_similarity_tiers():
    cat = load_builtin_catalog()
    assert (
        len(cat.domains) == 17
        and all(len(d.families) == 4 for d in cat.domains)
        and all(len(f.variants) == 4 for f in cat.families)
        and max_count(cat) >= 64
    )
    assert lint_catalog(cat) == [] and all(t.query_implied for t in cat.tools)
    lengths = [len(t.description.split()) for t in cat.tools]
    assert min(lengths) >= 12 and max(lengths) <= 30

    sim, defs = (
        ToolSimilarity(t.to_openai_tool() for t in cat.tools),
        {t.name: t.to_openai_tool() for t in cat.tools},
    )
    mean = lambda tgt, others: sum(sim.between(defs[tgt], defs[o]) for o in others) / len(others)  # noqa: E731
    for fam in cat.families:
        dom = cat.domain_of(fam.variants[0])
        for t in fam.variants:
            n = mean(t.name, [v.name for v in fam.variants if v.name != t.name])
            r = mean(t.name, [v.name for f in dom.families if f.id != fam.id for v in f.variants])
            d = mean(t.name, [x.name for x in cat.tools if x.domain != t.domain])
            assert n > r > d
    assert (
        len(
            build_items(
                cat,
                counts=[1, 4, 8, 16, 32, 64],
                similarities=["near", "related", "distinct"],
                seed=0,
                cues=["literal", "implied"],
            )
        )
        == len(cat.families) * (1 + 5 * 3) * 2
    )


def _parse(argv):
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.parser import parse_cli_args

    return parse_cli_args(make_parser, argv)[1]


def _runner_args(**overrides):
    return argparse.Namespace(
        **{
            "toolscale_counts": "1,4,8",
            "toolscale_similarity": "near,distinct",
            "toolscale_cues": "literal,implied",
            "toolscale_fillers": "sparse,crowded",
            "toolscale_descriptions": "clean",
            "toolscale_limit": 4,
            "toolscale_catalog": None,
            "trials": 1,
            "seed": 1,
            "parallel": 2,
            "temperature": 0.0,
            "timeout": 5.0,
            "label": None,
            **overrides,
        }
    )


def test_cli_wiring_printing_timeout_and_runner(monkeypatch, tmp_path):
    from rich.console import Console

    from tool_eval_bench.cli import plugin_toolscale
    from tool_eval_bench.cli.plugin_runners import run_selected_plugins

    assert "toolscale" in available_plugins() and get_plugin("toolscale").name == "toolscale"
    flat = _parse(["--toolscale-only"])
    assert (
        flat.toolscale_only,
        flat.toolscale_counts,
        flat.toolscale_similarity,
        flat.toolscale_cues,
        flat.toolscale_fillers,
        flat.toolscale_limit,
        flat.toolscale_catalog,
    ) == (True, "1,4,8,16,32,64", "near,related,distinct", "literal,implied", "sparse", 0, None)
    sub = _parse(
        [
            "plugin",
            "toolscale",
            "--counts",
            "1,4",
            "--similarity",
            "near",
            "--cues",
            "implied",
            "--fillers",
            "sparse,crowded",
            "--limit",
            "3",
            "--catalog",
            "private.json",
            "--trials",
            "2",
        ]
    )
    assert (
        sub.toolscale_only,
        sub.toolscale_counts,
        sub.toolscale_similarity,
        sub.toolscale_cues,
        sub.toolscale_fillers,
        sub.toolscale_limit,
        sub.toolscale_catalog,
        sub.trials,
    ) == (True, "1,4", "near", "implied", "sparse,crowded", 3, "private.json", 2)
    with pytest.raises(SystemExit):
        _parse(["plugin", "gsm8k", "--counts", "1,4"])

    calls: list[str] = []
    ran = run_selected_plugins(
        Console(),
        "model",
        "display",
        "http://server",
        None,
        flat,
        runners={"toolscale": lambda *a, **k: calls.append("toolscale")},
        extra_params=None,
        output_dir=None,
        run_context=None,
    )
    assert (calls, ran) == (["toolscale"], True)

    def eff(cnt, dens):
        return {
            "cue": "literal",
            "density": dens,
            "descriptions": "clean",
            "versus": "implied",
            "count": cnt,
            "similarity": "near",
            "delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "targets": 4,
        }

    con = Console(record=True, width=200)
    plugin_toolscale.print_toolscale_effects(
        con,
        {
            "cues": ["literal", "implied"],
            "densities": ["sparse", "crowded"],
            "descriptions": ["clean"],
            "cue_effects": [eff(16, "sparse"), eff(64, "sparse"), eff(128, "crowded")],
        },
    )
    out = con.export_text()
    assert "sparse, near, N=64" in out and "crowded, near, N=128" in out and "N=16" not in out
    assert (
        plugin_toolscale.toolscale_timeout(300.0, 64) == 300.0
        and plugin_toolscale.toolscale_timeout(5.0, 248)
        > plugin_toolscale.toolscale_timeout(5.0, 64)
        > 120.0
    )

    path = tmp_path / "private.json"
    path.write_text(json.dumps(_catalog_data()), encoding="utf-8")
    monkeypatch.setattr(
        "tool_eval_bench.adapters.factory.build_adapter", lambda *a, **k: _StubAdapter()
    )
    monkeypatch.setattr(
        "tool_eval_bench.application.mode_runs.with_config_fingerprint", lambda value, *_: value
    )
    persisted = []
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)

    def run_cli(**kw):
        c = Console(record=True, width=200)
        plugin_toolscale.run_toolscale_benchmark(
            c,
            "m",
            "Display",
            "http://x",
            None,
            _runner_args(toolscale_catalog=str(path), **kw),
            output_dir=str(tmp_path),
        )
        return c.export_text()

    text = run_cli()
    assert [p["run_type"] for p in persisted] == ["toolscale"]
    cfg = persisted[0]["config"]
    assert (
        cfg["catalog_source"],
        len(cfg["catalog_sha256"]),
        cfg["counts"],
        cfg["cues"],
        cfg["densities"],
    ) == ("custom", 64, [1, 4, 8], ["literal", "implied"], ["sparse", "crowded"])
    assert (
        "Accuracy when called" in text
        and "Call rate" in text
        and "Accuracy when called / call rate (%)" in text
    )
    reps = list(tmp_path.rglob("*.md"))
    assert (
        reps
        and "Toolscale" in reps[0].read_text(encoding="utf-8")
        and "op0_dom0_alpha" not in reps[0].read_text(encoding="utf-8")
    )

    with monkeypatch.context() as mp:
        mp.setattr(plugin_toolscale, "OPENAI_TOOL_CAP", 4)
        assert "some providers cap tools per request" in run_cli()
    for bad_kw in (
        {"toolscale_counts": "4", "toolscale_fillers": "crowded"},
        {"toolscale_counts": "1,2"},
    ):
        with pytest.raises(SystemExit):
            run_cli(**bad_kw)


def test_toolscale_catalog_rejects_deep_json_and_null_byte_path() -> None:
    from tool_eval_bench.plugins.toolscale.catalog import (
        CatalogError,
        load_catalog_file,
        parse_catalog,
    )

    with pytest.raises(CatalogError, match="not valid JSON"):
        parse_catalog(b"[" * 10000 + b"]" * 10000, source="custom")
    with pytest.raises(CatalogError, match="cannot read"):
        load_catalog_file("/tmp/bad\x00catalog.json")


def test_toolscale_catalog_caches_tool_defs_and_indexes_lookups() -> None:
    cat = _catalog()
    tool = cat.tools[0]
    tools_first = cat.tools
    tools_second = cat.tools
    assert tools_first is tools_second
    families_first = cat.families
    families_second = cat.families
    assert families_first is families_second
    assert cat.family_of(tool).id == tool.family
    assert cat.domain_of(tool).id == tool.domain
    assert tool.to_openai_tool("clean") is tool.to_openai_tool("clean")
    assert tool.to_openai_tool("terse") is tool.to_openai_tool("terse")
    assert tool.to_openai_tool("bare") is tool.to_openai_tool("bare")

    items = _items(
        cat, counts=[4, 8], similarities=["near", "distinct"], cues=["literal", "implied"]
    )
    sim = ToolSimilarity(t.to_openai_tool() for t in cat.tools)
    defs = {t.name: t.to_openai_tool() for t in cat.tools}
    assert aggregate._filler_crowding(items, sim) == aggregate._filler_crowding(items, sim, defs)
    assert sim.between_names(cat.tools[0].name, cat.tools[1].name) == sim.between(
        cat.tools[0].to_openai_tool(), cat.tools[1].to_openai_tool()
    )
    rows = [
        {
            "target_rank": 0,
            "target": item.target.name,
            "count": item.count,
            "similarity": item.similarity,
            "cue": item.cue,
            "density": item.density,
            "descriptions": item.descriptions,
            "trial": item.trial,
            "outcome": CORRECT if idx % 2 == 0 else WRONG_FILLER,
            "correct": idx % 2 == 0,
            "picked": item.target.name,
            "position": idx % item.count,
        }
        for idx, item in enumerate(items)
    ]
    details = aggregate.summarize(rows, items, cat)
    cell_index = aggregate.build_cell_index(details)
    for cell in details["cells"]:
        sl = {a: cell[a] for a, _ in report_mod.AXES}
        assert report_mod._cell(cell_index, cell["count"], cell["similarity"], sl) == cell
    assert (
        report_mod._cell(
            cell_index,
            999,
            "near",
            {"cue": "literal", "density": "sparse", "descriptions": "clean"},
        )
        is None
    )
    legacy_cell = {"count": 4, "similarity": "near", "cue": "literal", "accuracy": 100.0}
    legacy_index = aggregate.build_cell_index({"cells": [legacy_cell]})
    assert (
        report_mod._cell(
            legacy_index,
            4,
            "near",
            {"cue": "literal", "density": "sparse", "descriptions": "clean"},
        )
        == legacy_cell
    )


@pytest.mark.parametrize(
    ("row_patch", "expected_cell"),
    [
        ({"outcome": TRUNCATED, "reply": "partial answer"}, "*(truncated)* partial answer"),
        ({"outcome": TRUNCATED, "reply": None}, "*(truncated)*"),
        ({"outcome": ERROR, "error": "timeout"}, "*(request failed)* timeout"),
        ({"outcome": ERROR, "error": None}, "*(request failed)*"),
    ],
    ids=["truncated-with-reply", "truncated-empty", "error-with-msg", "error-empty"],
)
def test_failure_table_renders_truncated_and_error_explicitly(
    row_patch: dict[str, object], expected_cell: str
) -> None:
    from tool_eval_bench.domain.plugin import BenchmarkResult

    item = {
        "item_id": "item-1",
        "query": "run op",
        "picked": None,
        "correct": False,
        "outcome": ERROR,
        **row_patch,
    }
    res = BenchmarkResult(
        plugin_name="toolscale",
        score=0.0,
        score_label="0%",
        rating="",
        details={"total": 1, "correct": 0, "errors": int(item["outcome"] == ERROR)},
        item_results=[item],
    )
    report = "\n".join(ToolscalePlugin().render_report_section(res))
    row = next(ln for ln in report.splitlines() if ln.startswith("| `item-1` |"))
    assert row == f"| `item-1` | run op | {expected_cell} | {item['outcome']} |"
    assert "*(no call)*" not in row and "*(none)*" not in row


def test_markdown_table_cell_escaping_shared_helper() -> None:
    from tool_eval_bench.domain.plugin import BenchmarkResult
    from tool_eval_bench.plugins._runner import escape_md_cell, render_prompt_response_sample
    from tool_eval_bench.plugins.decision.render import _cell as decision_cell

    assert escape_md_cell(None) == ""
    assert escape_md_cell(0) == "0"
    assert escape_md_cell("  a\r\nb\rc\n\nd  ") == "a b c d"
    # Truncate before escaping so slicing never splits HTML entities or control escapes.
    assert escape_md_cell("a|b|c", 4) == "a&#124;b…"
    assert decision_cell("  x|y\r\nz  ", 4) == "x&#124;y…"
    # Neutralize HTML tags (e.g. closing collapsible <details>), ANSI escapes, and bidi overrides.
    hostile_cell = "</details><script>alert(1)</script>\x1b[31m\u202ebad"
    escaped = escape_md_cell(hostile_cell)
    assert "</details>" not in escaped and "<script>" not in escaped
    assert "&lt;/details&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in escaped
    assert "\\u001b[31m\\u202ebad" in escaped

    query = "a" * 97 + "|b|c\r\ntail"
    res = BenchmarkResult(
        plugin_name="toolscale",
        score=0.0,
        score_label="0%",
        rating="",
        details={"total": 1, "correct": 0, "errors": 0},
        item_results=[
            {
                "item_id": "pipe-1",
                "query": query,
                "picked": "tool|one\rline",
                "correct": False,
                "outcome": "wrong_neighbour",
            },
            {
                "item_id": "bt-1",
                "query": "close </details> & <img src=x>\x1b[31m",
                "picked": "`bad`tool|name\u202e`",
                "correct": False,
                "outcome": "wrong_neighbour",
            },
        ],
    )
    report = "\n".join(ToolscalePlugin().render_report_section(res))
    row = next(ln for ln in report.splitlines() if ln.startswith("| `pipe-1` |"))
    assert row == f"| `pipe-1` | {'a' * 97}&#124;b… | `tool\\|one line` | wrong_neighbour |"
    bt_row = next(ln for ln in report.splitlines() if ln.startswith("| `bt-1` |"))
    assert "&lt;/details&gt; &amp; &lt;img src=x&gt;\\u001b[31m" in bt_row
    assert "`` `bad`tool\\|name\\u202e` ``" in bt_row

    # Shared prompt/response renderer prefixes every blockquote line and uses dynamic fences.
    sample_lines: list[str] = []
    render_prompt_response_sample(
        sample_lines,
        label="Prompt",
        text="Line 1\r\n\n# Forged\n</details><script>x</script>\x1b[31m",
        response="before\n```\n</details>\n```\n\u202eafter\tkeep",
    )
    assert sample_lines[:8] == [
        "**Prompt:**",
        "",
        "> Line 1",
        ">",
        "> # Forged",
        "> &lt;/details&gt;&lt;script&gt;x&lt;/script&gt;\\u001b[31m",
        "",
        "**Model response:**",
    ]
    assert sample_lines[9] == "````"
    assert sample_lines[10] == "before\n```\n</details>\n```\n\\u202eafter\tkeep"
    assert sample_lines[11] == "````"

    empty_lines: list[str] = []
    render_prompt_response_sample(empty_lines, label="Prompt", text=None, response=None)
    assert empty_lines == ["**Prompt:**", "", ">", "", "**Model response:** *(empty)*", ""]


@pytest.mark.parametrize(
    "values",
    [[], [42.0], [math.nan, 1.0], [math.inf, 1.0], [-math.inf, 1.0]],
)
def test_sample_stddev_edge_cases(values: list[float]) -> None:
    assert sample_stddev(values) == 0.0


@given(st.lists(st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False), max_size=30))
@settings(max_examples=80, deadline=None)
def test_sample_stddev_properties(values: list[float]) -> None:
    sd = sample_stddev(values)
    assert math.isfinite(sd) and sd >= 0.0
    if len(values) < 2 or len(set(values)) == 1:
        assert sd == 0.0


@pytest.mark.parametrize(
    ("resamples", "ci"),
    [
        (0, 0.95),
        (-5, 0.95),
        (10, 0.0),
        (10, 1.0),
        (10, -0.5),
        (10, 1.5),
        (10, math.nan),
        (10, math.inf),
        (10, -math.inf),
    ],
)
def test_bootstrap_mean_interval_rejects_invalid_params(resamples: int, ci: float) -> None:
    with pytest.raises(ValueError):
        bootstrap_mean_interval([], resamples=resamples, ci=ci)


@pytest.mark.parametrize(
    "values",
    [[], [math.nan], [1.0, math.inf], [1.0, -math.inf]],
)
def test_bootstrap_mean_interval_empty_or_non_finite(values: list[float]) -> None:
    assert bootstrap_mean_interval(values) == (0.0, 0.0)


@given(
    values=st.lists(
        st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False), min_size=1, max_size=20
    ),
    resamples=st.integers(1, 60),
    ci=st.floats(1e-4, 1.0 - 1e-4, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80, deadline=None)
def test_bootstrap_mean_interval_properties(values: list[float], resamples: int, ci: float) -> None:
    lo, hi = bootstrap_mean_interval(values, resamples=resamples, ci=ci)
    assert (lo, hi) == bootstrap_mean_interval(values, resamples=resamples, ci=ci)
    assert math.isfinite(lo) and math.isfinite(hi)
    low_bound, high_bound = min(values), max(values)
    tol = max(1e-9, max(abs(low_bound), abs(high_bound)) * 1e-9)
    assert low_bound - tol <= lo <= hi <= high_bound + tol
    if len(values) == 1 or resamples == 1:
        assert lo == hi


def test_bootstrap_constant_fast_path_fallback_and_bounded_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import random
    from statistics import fmean

    from tool_eval_bench.plugins.toolscale import stats as stats_mod

    assert bootstrap_mean_interval([7.5, 7.5, 7.5, 7.5]) == (7.5, 7.5)
    assert stats_mod._MAX_CACHED_PLAN_WORK >= 68 * 2000
    assert stats_mod._MAX_CACHED_PLANS <= 16

    values = [0.0, 100.0, 50.0, 100.0, 0.0, 100.0, 25.0]
    n = len(values)
    resamples = 200
    rng = random.Random(104729)
    ref_means = sorted(fmean(rng.choices(values, k=n)) for _ in range(resamples))
    expected = (ref_means[int(0.025 * resamples)], ref_means[int(0.975 * resamples) - 1])
    assert bootstrap_mean_interval(values, resamples=resamples) == expected

    getter_means = stats_mod._resample_means_getters(values, resamples)
    assert getter_means == ref_means
    assert stats_mod._cached_resample_weights.cache_info().maxsize == stats_mod._MAX_CACHED_PLANS
    assert stats_mod._cached_resample_getters.cache_info().maxsize == stats_mod._MAX_CACHED_PLANS

    # The builtin 68-family x 2000-resample workload hits the active version's cached plan
    # and matches the uncached Random(104729) reference bit-for-bit.
    stats_mod._cached_resample_weights.cache_clear()
    stats_mod._cached_resample_getters.cache_clear()
    active_cache, inactive_cache = (
        (stats_mod._cached_resample_weights, stats_mod._cached_resample_getters)
        if sys.version_info >= (3, 12)
        else (stats_mod._cached_resample_getters, stats_mod._cached_resample_weights)
    )
    catalog_values = [float((i * 17) % 101) - 50.0 for i in range(68)]
    ref_rng = random.Random(104729)
    ref_68 = sorted(fmean(ref_rng.choices(catalog_values, k=68)) for _ in range(2000))
    expected_68 = (ref_68[int(0.025 * 2000)], ref_68[int(0.975 * 2000) - 1])
    assert bootstrap_mean_interval(catalog_values, resamples=2000) == expected_68
    assert bootstrap_mean_interval(catalog_values, resamples=2000) == expected_68
    info = active_cache.cache_info()
    assert info.currsize == 1 and info.hits >= 1
    assert inactive_cache.cache_info().currsize == 0
    plan = stats_mod._cached_resample_weights(68, 2000)
    assert isinstance(plan[0][0], float)
    assert len({id(weight) for row in plan for weight in row}) <= 69

    # Exercise the Python 3.11 getter-cache dispatch branch on any runtime.
    stats_mod._cached_resample_weights.cache_clear()
    stats_mod._cached_resample_getters.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "version_info", (3, 11, 9, "final", 0))
        assert bootstrap_mean_interval(values, resamples=resamples) == expected
        assert bootstrap_mean_interval(values, resamples=resamples) == expected
    py311_info = stats_mod._cached_resample_getters.cache_info()
    assert py311_info.currsize == 1 and py311_info.hits >= 1
    assert stats_mod._cached_resample_weights.cache_info().currsize == 0

    # Inputs above the cache work threshold still match without growing either LRU cache.
    monkeypatch.setattr(stats_mod, "_MAX_CACHED_PLAN_WORK", 5_000)
    stats_mod._cached_resample_weights.cache_clear()
    stats_mod._cached_resample_getters.cache_clear()
    large_values = [float(i) for i in range(60)]
    large_resamples = (stats_mod._MAX_CACHED_PLAN_WORK // len(large_values)) + 1
    lo, hi = bootstrap_mean_interval(large_values, resamples=large_resamples)
    assert lo < fmean(large_values) < hi
    assert stats_mod._cached_resample_weights.cache_info().currsize == 0
    assert stats_mod._cached_resample_getters.cache_info().currsize == 0


def test_similarity_check_and_filler_crowding_deduplicate_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Sequence

    cat = _catalog()
    base_items = _items(
        cat,
        counts=[4, 8],
        similarities=["near", "distinct"],
        cues=["literal"],
        descriptions=["clean"],
    )
    variant_items = _items(
        cat,
        counts=[4, 8],
        similarities=["near", "distinct"],
        cues=["literal", "implied"],
        descriptions=["clean", "terse", "bare"],
    )

    sim_base = ToolSimilarity(t.to_openai_tool() for t in cat.tools)
    sim_variants = ToolSimilarity(t.to_openai_tool() for t in cat.tools)
    calls = 0
    orig = sim_variants.between_names

    def counting(a: str, b: str) -> float:
        nonlocal calls
        calls += 1
        return orig(a, b)

    monkeypatch.setattr(sim_variants, "between_names", counting)
    base_check = similarity_check(base_items, cat, sim=sim_base)
    variant_check = similarity_check(variant_items, cat, sim=sim_variants)

    assert variant_check == base_check
    # Six cue x description variants must scan each unique (similarity, target, roles) once.
    expected_pair_calls = sum(len(item.tools) - 1 for item in base_items)
    assert calls == expected_pair_calls

    # Identical filler sets across trials reuse nearest_similarities instead of recomputing.
    from dataclasses import replace

    sim_crowd = ToolSimilarity(t.to_openai_tool() for t in cat.tools)
    nearest_calls = 0
    orig_nearest = sim_crowd.nearest_similarities

    def counting_nearest(names: Sequence[str]) -> list[float]:
        nonlocal nearest_calls
        nearest_calls += 1
        return orig_nearest(names)

    monkeypatch.setattr(sim_crowd, "nearest_similarities", counting_nearest)
    item_n8 = next(item for item in base_items if item.count == 8)
    crowding_items = [item_n8, replace(item_n8, trial=item_n8.trial + 1)]
    defs = {t.name: t.to_openai_tool() for t in cat.tools}
    assert aggregate._filler_crowding(crowding_items, sim_crowd) == aggregate._filler_crowding(
        crowding_items, sim_crowd, defs
    )
    assert nearest_calls == 1


def test_repeat_design_effect_clamps_invalid_counts_and_handles_skew() -> None:
    assert repeat_design_effect([(-2, 4), (10, 4), (2, 0), (1, -3)]) == repeat_design_effect(
        [(0, 4), (4, 4)]
    )
    assert repeat_design_effect([(10**20, 10**20), (0, 1)]) == pytest.approx(2.0)


@given(st.lists(st.tuples(st.integers(-10, 30), st.integers(-5, 20)), max_size=15))
@settings(max_examples=80, deadline=None)
def test_repeat_design_effect_properties(targets: list[tuple[int, int]]) -> None:
    effect = repeat_design_effect(targets)
    assert math.isfinite(effect) and effect >= 1.0
    valid = [(min(t, max(0, h)), t) for h, t in targets if t > 0]
    if not valid:
        assert effect == 1.0
    else:
        upper = sum(t * t for _, t in valid) / sum(t for _, t in valid)
        assert effect <= upper + 1e-12
        assert effect == repeat_design_effect(valid)


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(0, 50.0), (4, 60.0)],
        [(-2, 50.0), (4, 60.0)],
        [(2, math.nan), (4, 60.0)],
        [(2, math.inf), (4, 60.0)],
        [(2, -math.inf), (4, 60.0)],
        [(4, 10.0), (4, 20.0)],
    ],
)
def test_slope_per_doubling_returns_none_on_invalid_or_degenerate_points(
    points: list[tuple[int, float]],
) -> None:
    assert slope_per_doubling(points) is None


@given(
    st.lists(
        st.tuples(
            st.integers(1, 256),
            st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=15,
    )
)
@settings(max_examples=80, deadline=None)
def test_slope_per_doubling_properties(points: list[tuple[int, float]]) -> None:
    slope = slope_per_doubling(points)
    if len({c for c, _ in points}) < 2:
        assert slope is None
    else:
        assert slope is not None and math.isfinite(slope)
        negated = slope_per_doubling([(c, -a) for c, a in points])
        assert negated == pytest.approx(-slope)


@pytest.mark.asyncio
async def test_control_only_run_populates_axis_breakdowns() -> None:
    cat = _catalog()
    items = _items(
        cat,
        counts=[1],
        similarities=["near"],
        cues=["literal", "implied"],
        descriptions=["clean", "terse"],
        limit=2,
    )
    res = await _run(items, _StubAdapter(lambda q, n: next(x for x in n if _matches(q, x))), cat)
    details = res.details
    assert details["accuracy"] == 100.0
    assert details["grid_items"] == len(items)
    assert details["by_cue"]["literal"]["accuracy"] == 100.0
    assert details["by_cue"]["literal"]["grid_items"] > 0
    assert details["by_cue"]["implied"]["accuracy"] == 100.0
    assert details["by_cue"]["implied"]["grid_items"] > 0
    assert details["by_density"]["sparse"]["accuracy"] == 100.0
    assert details["by_density"]["sparse"]["grid_items"] == len(items)
    assert details["by_descriptions"]["clean"]["grid_items"] > 0
    assert details["by_descriptions"]["terse"]["grid_items"] > 0


def test_tool_similarity_nearest_similarities_sparse_index_parity_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat = _catalog()
    defs = {t.name: t.to_openai_tool() for t in cat.tools}
    sim = ToolSimilarity(defs.values())
    subset = [t.name for t in cat.tools[:24]]

    # Reference O(K^2) calculation via pairwise between().
    def ref_nearest(names: list[str]) -> list[float]:
        out = [0.0] * len(names)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                s = sim.between(defs[names[i]], defs[names[j]])
                if s > out[i]:
                    out[i] = s
                if s > out[j]:
                    out[j] = s
        return out

    assert sim.nearest_similarities(subset) == pytest.approx(ref_nearest(subset), abs=1e-12)
    assert sim.nearest_similarities([]) == []
    assert sim.nearest_similarities([subset[0]]) == [0.0]
    assert sim.nearest_similarities([subset[0], subset[0], subset[1]]) == pytest.approx(
        ref_nearest([subset[0], subset[0], subset[1]]), abs=1e-12
    )
    with pytest.raises(KeyError):
        sim.nearest_similarities(["definitely_unknown_tool"])

    # Repeated queries must not call TfidfSpace.cosine at all once indexed.
    cosine_calls = 0

    def forbid_cosine(a: object, b: object) -> float:
        nonlocal cosine_calls
        cosine_calls += 1
        return 0.0

    monkeypatch.setattr(sim.space, "cosine", forbid_cosine)
    assert sim.nearest_similarities(subset[:12]) == pytest.approx(
        ref_nearest(subset[:12]), abs=1e-12
    )
    assert cosine_calls == 0

    # Zero-token tool and dynamic addition via vector_of() invalidate and rebuild index cleanly.
    monkeypatch.undo()
    empty_tool = {"type": "function", "function": {"name": "a_the", "description": "of the"}}
    extra_tool = {
        "type": "function",
        "function": {
            "name": "custom_extra_tool",
            "description": defs[subset[0]]["function"]["description"],
        },
    }
    assert sim.vector_of(empty_tool) == {}
    sim.vector_of(extra_tool)
    assert sim.nearest_similarities(["a_the", "a_the"]) == [0.0, 0.0]
    scores = sim.nearest_similarities([subset[0], "custom_extra_tool", "a_the"])
    assert scores[0] > 0.0 and scores[1] == pytest.approx(scores[0], abs=1e-12) and scores[2] == 0.0
