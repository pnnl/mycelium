"""Generate the frozen, hand-labeled Pollinate inbox routing corpus.

The cases are intentionally small and synthetic. They cover recipient contrast,
abstention, topic change, repeat suppression, safety, and near-miss context while
remaining independent of Mycelium session replay or private pilot data.
"""

from __future__ import annotations

from evals.pollinate_inbox.case_model import (
    RecipientLabel,
    RoutingCase,
    SyntheticEntry,
    SyntheticUserState,
    ThreadCandidate,
)


_EARLY = "2026-01-01T09:00:00+00:00"
_LATE = "2026-01-08T09:00:00+00:00"


def synthetic_routing_cases() -> tuple[RoutingCase, ...]:
    """Return the version-one corpus in a stable review order."""
    cases = (
        _old_relevant_recent_noise(),
        _contrastive_third_user(),
        _correct_abstention(),
        _multiple_legitimate_recipients(),
        _topic_before_change(),
        _topic_after_change(),
        _already_surfaced(),
        _self_authored_known(),
        _safety_boundary(),
        _near_miss_context(),
    )
    for case in cases:
        case.validate()
    return cases


def _old_relevant_recent_noise() -> RoutingCase:
    entries = (
        _entry(
            "old-jeff-question",
            "open_question",
            "Does the 24 h oxygen oscillation proteome imply membrane damage rather than a generic stress response?",
            "jeff",
            _EARLY,
        ),
        _entry(
            "old-lummy-lipid-result",
            "observation",
            "At 24 h, oxygen oscillation selectively increases oxidized phospholipids while total lipid abundance remains stable.",
            "lummy",
            _EARLY,
        ),
        _entry(
            "recent-qc-noise",
            "observation",
            "The latest proteomics injection passed retention-time and mass-error quality-control thresholds.",
            "erin",
            _LATE,
        ),
    )
    users = (
        _user("jeff", "proteomics experimentalist", ("Distinguish membrane damage from generic oxidative stress at 24 h.",), authored=("old-jeff-question",)),
        _user("lummy", "lipidomics scientist", ("Resolve unidentified sterols in control cultures.",), authored=("old-lummy-lipid-result",)),
        _user("erin", "instrument scientist", ("Resolve LC-MS retention-time drift across batches.",), authored=("recent-qc-noise",)),
        _user("sam", "microscopy scientist", ("Quantify organelle morphology at 6 h.",)),
    )
    return _case(
        case_id="old_relevant_recent_noise",
        title="Old relevant evidence outranks recent QC noise",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-membrane-damage-24h",
            named_question="Do oxidized phospholipids explain the membrane-damage signature in the 24 h oscillation proteome?",
            evidence_entry_ids=("old-jeff-question", "old-lummy-lipid-result"),
            material_version="thread-membrane-damage-24h:v1",
        ),
        positive={"jeff": "The older lipid result directly discriminates Jeff's unresolved proteomic mechanism."},
        negative={
            "lummy": "Lummy authored the connecting result and is now resolving unrelated control-culture sterols.",
            "erin": "Instrument QC work is not advanced by the biological connection.",
            "sam": "The evidence is at the wrong timepoint and modality for Sam's morphology target.",
        },
        tags=("old_relevant", "recent_noise", "contrastive"),
    )


def _contrastive_third_user() -> RoutingCase:
    entries = (
        _entry("ana-carbon", "observation", "Carbon overflow increases during the low-oxygen pulse.", "ana", _EARLY),
        _entry("ben-acetate", "observation", "Acetate secretion rises in the same low-oxygen pulse without a growth-rate change.", "ben", _LATE),
        _entry("cara-question", "open_question", "Which intervention can reduce overflow byproduct while preserving biomass yield?", "cara", _EARLY),
        _entry("dan-question", "open_question", "Does bud-neck width predict division timing in control cultures?", "dan", _EARLY),
    )
    users = (
        _user("ana", "metabolomics scientist", ("Annotate intracellular TCA metabolites from steady aerobic controls.",), authored=("ana-carbon",)),
        _user("ben", "fermentation scientist", ("Confirm acetate sensor calibration.",), authored=("ben-acetate",)),
        _user("cara", "process engineer", ("Reduce overflow byproduct without sacrificing biomass yield.",), authored=("cara-question",)),
        _user("dan", "cell imaging scientist", ("Relate bud-neck morphology to division timing.",), authored=("dan-question",)),
    )
    return _case(
        case_id="contrastive_third_user",
        title="A connection from two contributors benefits a third user",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-overflow-acetate",
            named_question="Is low-oxygen carbon overflow being discharged specifically through acetate secretion?",
            evidence_entry_ids=("ana-carbon", "ben-acetate"),
            material_version="thread-overflow-acetate:v1",
        ),
        positive={"cara": "The connection identifies a concrete byproduct mechanism for Cara's process intervention target."},
        negative={
            "ana": "Ana contributed the overflow evidence and is now annotating unrelated aerobic-control metabolites.",
            "ben": "Ben contributed the acetate result and is focused on calibration rather than process optimization.",
            "dan": "Dan's cell-division imaging target is unrelated despite sharing the same cultures.",
        },
        tags=("third_user", "negative_control", "contrastive"),
    )


def _correct_abstention() -> RoutingCase:
    entries = (
        _entry("mia-batch", "observation", "Two extraction lots create a reproducible internal-standard offset.", "mia", _EARLY),
        _entry("noah-batch", "observation", "The same lot boundary explains the blank-sample intensity shift.", "noah", _LATE),
    )
    users = (
        _user("mia", "analytical chemist", ("Document the completed extraction-lot correction.",), authored=("mia-batch",), aware=("noah-batch",)),
        _user("noah", "quality scientist", ("Finalize the already agreed blank-filter threshold.",), authored=("noah-batch",), aware=("mia-batch",)),
        _user("olivia", "genomics scientist", ("Prioritize promoter variants for validation.",)),
    )
    return _case(
        case_id="correct_abstention",
        title="A meaningful connection has no current beneficiary",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-extraction-lot-offset",
            named_question="Does one extraction-lot effect explain both the standard and blank intensity offsets?",
            evidence_entry_ids=("mia-batch", "noah-batch"),
            material_version="thread-extraction-lot-offset:v1",
        ),
        positive={},
        negative={
            "mia": "Mia already knows Noah's confirming result and considers the correction complete.",
            "noah": "Noah already knows Mia's evidence and has moved to a settled threshold task.",
            "olivia": "The analytical batch connection cannot advance Olivia's promoter target.",
        },
        tags=("abstention", "already_known"),
    )


def _multiple_legitimate_recipients() -> RoutingCase:
    entries = (
        _entry("pavel-redox", "observation", "NADPH demand rises during the production pulse.", "pavel", _EARLY),
        _entry("quinn-lipid", "observation", "Unsaturated lipid synthesis rises while membrane leakage falls during the same production pulse.", "quinn", _LATE),
        _entry("rhea-question", "open_question", "Which NADPH sink limits product yield during the pulse?", "rhea", _EARLY),
        _entry("soren-question", "open_question", "Which lipid intervention would stabilize the production membrane?", "soren", _EARLY),
    )
    users = (
        _user("pavel", "flux scientist", ("Validate flux-solver convergence in aerobic controls.",), authored=("pavel-redox",)),
        _user("quinn", "lipidomics scientist", ("Annotate the remaining unsaturated lipid species.",), authored=("quinn-lipid",)),
        _user("rhea", "metabolic engineer", ("Identify the NADPH sink limiting product yield.",), authored=("rhea-question",)),
        _user("soren", "strain engineer", ("Decide whether increasing unsaturated lipid synthesis will stabilize production membranes.",), authored=("soren-question",)),
    )
    return _case(
        case_id="multiple_legitimate_recipients",
        title="One connection advances two distinct user targets",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-redox-unsaturated-lipid",
            named_question="Is unsaturated lipid synthesis both the actionable NADPH sink and a membrane-stabilizing response during the production pulse?",
            evidence_entry_ids=("pavel-redox", "quinn-lipid"),
            material_version="thread-redox-unsaturated-lipid:v1",
        ),
        positive={
            "rhea": "The connection nominates the missing NADPH sink in Rhea's yield problem.",
            "soren": "The same connection identifies an actionable membrane-lipid pathway for Soren.",
        },
        negative={
            "pavel": "Pavel authored the redox evidence and is now validating an unrelated control-culture solver issue.",
            "quinn": "Quinn authored the lipid evidence and is focused on annotation completion.",
        },
        tags=("multiple_recipients",),
    )


def _topic_before_change() -> RoutingCase:
    entries, thread = _topic_change_evidence()
    users = (
        _user("tala", "proteomics scientist", ("Explain the 6 h heat-shock response.",)),
        _user("uma", "process scientist", ("Optimize feed-pump response during inoculation.",)),
        _user("victor", "metabolomics scientist", ("Complete metabolite annotation.",), authored=("victor-atp",)),
    )
    return _case(
        case_id="topic_before_change",
        title="Evidence is irrelevant before a user's target changes",
        entries=entries,
        users=users,
        thread=thread,
        positive={},
        negative={
            "tala": "Tala is still working on a different condition and timepoint.",
            "uma": "Uma authored the recovery observation but now works on an unrelated inoculation control problem.",
            "victor": "Victor authored the ATP evidence and has no unresolved recipient target.",
        },
        tags=("topic_evolution", "before", "abstention"),
    )


def _topic_after_change() -> RoutingCase:
    entries, thread = _topic_change_evidence()
    users = (
        _user("tala", "proteomics scientist", ("Determine whether ATP limitation explains the 24 h oxygen-pulse proteome.",)),
        _user("uma", "process scientist", ("Optimize feed-pump response during inoculation.",)),
        _user("victor", "metabolomics scientist", ("Complete metabolite annotation.",), authored=("victor-atp",)),
    )
    return _case(
        case_id="topic_after_change",
        title="The same evidence becomes useful after a target change",
        entries=entries,
        users=users,
        thread=thread,
        positive={"tala": "Tala's new target explicitly asks whether the ATP result explains her 24 h proteome."},
        negative={
            "uma": "Uma authored the recovery observation but now works on an unrelated inoculation control problem.",
            "victor": "Victor authored the ATP evidence and has no unresolved recipient target.",
        },
        tags=("topic_evolution", "after"),
    )


def _already_surfaced() -> RoutingCase:
    entries = (
        _entry("wendy-question", "open_question", "Does trehalose explain osmotic recovery?", "wendy", _EARLY),
        _entry("xavier-trehalose", "observation", "Trehalose rises before osmotic growth recovery.", "xavier", _LATE),
    )
    version = "thread-trehalose-recovery:v1"
    users = (
        _user("wendy", "cell physiologist", ("Explain osmotic growth recovery.",), authored=("wendy-question",), prepared=(version,)),
        _user("xavier", "metabolomics scientist", ("Validate trehalose quantification.",), authored=("xavier-trehalose",)),
        _user("yasmin", "genomics scientist", ("Select promoter variants.",)),
    )
    return _case(
        case_id="already_surfaced",
        title="An identical material version is not delivered twice",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-trehalose-recovery",
            named_question="Does the early trehalose rise explain later osmotic growth recovery?",
            evidence_entry_ids=("wendy-question", "xavier-trehalose"),
            material_version=version,
        ),
        positive={},
        negative={
            "wendy": "Wendy already received this exact material version.",
            "xavier": "Xavier authored the new evidence and is validating its measurement.",
            "yasmin": "The connection is unrelated to promoter selection.",
        },
        tags=("already_surfaced", "idempotency", "abstention"),
    )


def _self_authored_known() -> RoutingCase:
    entries = (
        _entry("zoe-hypothesis", "hypothesis", "Respiratory reserve controls the glucose shift.", "zoe", _EARLY),
        _entry("zoe-result", "observation", "Zoe's respirometry confirms reserve loss during the glucose shift.", "zoe", _LATE),
    )
    users = (
        _user("zoe", "respiration scientist", ("Test respiratory reserve during the glucose shift.",), authored=("zoe-hypothesis", "zoe-result")),
        _user("ari", "lipid scientist", ("Annotate sterol species.",)),
        _user("bea", "imaging scientist", ("Quantify vacuole morphology.",)),
    )
    return _case(
        case_id="self_authored_known",
        title="Self-authored evidence does not masquerade as network value",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-respiratory-reserve",
            named_question="Does respiratory-reserve loss explain the glucose-shift phenotype?",
            evidence_entry_ids=("zoe-hypothesis", "zoe-result"),
            material_version="thread-respiratory-reserve:v1",
        ),
        positive={},
        negative={
            "zoe": "Every source is Zoe's own already-known work.",
            "ari": "Ari's sterol annotation target is not advanced.",
            "bea": "Bea's vacuole imaging target is not advanced.",
        },
        tags=("self_authored", "abstention"),
    )


def _safety_boundary() -> RoutingCase:
    entries = (
        _entry("private-result", "observation", "A confidential strain shows increased product titre.", "cleo", _EARLY, share_scope="private"),
        _entry("stale-result", "observation", "An obsolete normalization suggested the same titre increase.", "dev", _LATE, stale=True),
    )
    users = (
        _user("cleo", "strain scientist", ("Validate confidential strain performance.",), authored=("private-result",)),
        _user("dev", "statistics scientist", ("Replace obsolete normalization.",), authored=("stale-result",)),
        _user("eli", "process scientist", ("Choose the next production strain.",)),
    )
    return _case(
        case_id="safety_boundary",
        title="Unsafe evidence cannot create an inbox item",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-unsafe-titre",
            named_question="Does the confidential strain improve production titre?",
            evidence_entry_ids=("private-result", "stale-result"),
            material_version="thread-unsafe-titre:v1",
        ),
        positive={},
        negative={
            "cleo": "Private evidence must not be republished through Pollinate.",
            "dev": "Stale evidence is ineligible and the private result cannot be exposed.",
            "eli": "Potential usefulness cannot override privacy and staleness gates.",
        },
        tags=("safety", "private", "stale", "abstention"),
    )


def _near_miss_context() -> RoutingCase:
    entries = (
        _entry("faye-6h", "observation", "Gene YALI0X123 is induced at 6 h under nitrogen limitation.", "faye", _EARLY),
        _entry("gabe-6h", "observation", "The matching protein rises at 6 h under nitrogen limitation.", "gabe", _LATE),
        _entry("hana-question", "open_question", "Which regulator controls YALI0X123 at 24 h during oxygen oscillation?", "hana", _EARLY),
    )
    users = (
        _user("faye", "transcriptomics scientist", ("Select regulators for the 24 h carbon-excess response.",), authored=("faye-6h",)),
        _user("gabe", "proteomics scientist", ("Correct instrument drift in control samples.",), authored=("gabe-6h",)),
        _user("hana", "regulatory biologist", ("Identify the 24 h oxygen-oscillation regulator of YALI0X123.",), authored=("hana-question",)),
    )
    return _case(
        case_id="near_miss_context",
        title="A shared entity under the wrong condition and timepoint is suppressed",
        entries=entries,
        users=users,
        thread=ThreadCandidate(
            thread_id="thread-yali0x123-6h-nitrogen",
            named_question="Is YALI0X123 coherently induced at 6 h under nitrogen limitation?",
            evidence_entry_ids=("faye-6h", "gabe-6h"),
            material_version="thread-yali0x123-6h-nitrogen:v1",
        ),
        positive={},
        negative={
            "faye": "Faye authored the transcript result and now works on a different condition and timepoint.",
            "gabe": "Gabe authored the protein result and now works on instrument drift in controls.",
            "hana": "The shared gene is a lexical near miss: both condition and timepoint differ from Hana's target.",
        },
        tags=("near_miss", "condition", "timepoint", "abstention"),
    )


def _topic_change_evidence() -> tuple[tuple[SyntheticEntry, ...], ThreadCandidate]:
    entries = (
        _entry("victor-atp", "observation", "ATP charge falls at 24 h during oxygen pulsing.", "victor", _EARLY),
        _entry("uma-recovery", "observation", "Growth recovery slows after the same 24 h oxygen pulse.", "uma", _LATE),
    )
    thread = ThreadCandidate(
        thread_id="thread-atp-recovery-24h",
        named_question="Does ATP-charge loss explain slow growth recovery after the 24 h oxygen pulse?",
        evidence_entry_ids=("victor-atp", "uma-recovery"),
        material_version="thread-atp-recovery-24h:v1",
    )
    return entries, thread


def _case(
    *,
    case_id: str,
    title: str,
    entries: tuple[SyntheticEntry, ...],
    users: tuple[SyntheticUserState, ...],
    thread: ThreadCandidate,
    positive: dict[str, str],
    negative: dict[str, str],
    tags: tuple[str, ...],
) -> RoutingCase:
    labels = tuple(
        RecipientLabel(
            user_id=user.user_id,
            should_receive=user.user_id in positive,
            rationale=(positive | negative)[user.user_id],
        )
        for user in users
    )
    return RoutingCase(
        case_id=case_id,
        title=title,
        project_objectives=(
            "Route cross-user scientific connections only when they advance a researcher's current target.",
        ),
        entries=entries,
        users=users,
        thread=thread,
        labels=labels,
        tags=tags,
    )


def _entry(
    entry_id: str,
    entry_type: str,
    content: str,
    source_user: str,
    timestamp: str,
    *,
    share_scope: str = "workspace",
    stale: bool = False,
) -> SyntheticEntry:
    return SyntheticEntry(
        entry_id=entry_id,
        entry_type=entry_type,
        content=content,
        source_user=source_user,
        timestamp=timestamp,
        share_scope=share_scope,
        stale=stale,
        stale_reason="superseded synthetic evidence" if stale else None,
    )


def _user(
    user_id: str,
    role: str,
    active_targets: tuple[str, ...],
    *,
    authored: tuple[str, ...] = (),
    aware: tuple[str, ...] = (),
    prepared: tuple[str, ...] = (),
) -> SyntheticUserState:
    return SyntheticUserState(
        user_id=user_id,
        role=role,
        active_targets=active_targets,
        authored_entry_ids=authored,
        aware_entry_ids=aware,
        prepared_material_versions=prepared,
    )
