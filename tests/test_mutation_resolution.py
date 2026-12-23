"""Resolving SKEMPI mutation positions onto a structure's chain sequences.

Three bugs shipped before these tests existed:

  1. positions were resolved against the interface shell only, discarding every
     second-shell or distal mutation (47% of the dataset);
  2. only one of SKEMPI's two numbering schemes was tried, so positions that
     disagreed with the deposited PDB were reported as wild-type mismatches
     (26% of the dataset);
  3. the scheme was then chosen per TOKEN, so two mutations of one record could
     resolve to the same residue index -- one silently overwriting the other.
     Visible as "expected L at 12, found M"; invisible whenever both schemes
     happened to land on residues sharing a wild-type letter.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.data.structure import (
    Interface,
    choose_numbering,
    mutate_sequence,
    mutation_node_indices,
    parse_mutations_best,
    parse_mutations_consistent,
    resolve_residue_in,
)

# Chain A: 12 residues, PDB-numbered 101..112, so the two schemes disagree.
# Chain B: 6 residues, PDB-numbered 1..6, so they agree.
SEQ_A = "ACDEFGHIKLMN"
SEQ_B = "PQRSTV"


def make_iface(
    *,
    interface=((("A", "104"), 3), (("B", "2"), 1)),
    seqs=None,
    resnum_index=None,
) -> Interface:
    seqs = seqs or {"A": SEQ_A, "B": SEQ_B}
    res_ids = [rid for rid, _ in interface]
    seq_index = [si for _, si in interface]
    if resnum_index is None:
        resnum_index = {
            "A": {str(101 + i): i for i in range(len(seqs["A"]))},
            "B": {str(1 + i): i for i in range(len(seqs.get("B", "")))},
        }
    return Interface(
        res_ids=res_ids,
        res_aa=[seqs[c][si] for (c, _p), si in zip(res_ids, seq_index)],
        coords=np.zeros((len(res_ids), 3), dtype=np.float32),
        side=np.arange(len(res_ids), dtype=np.int64) % 2,
        seqs=seqs,
        seq_index=seq_index,
        resnum_index=resnum_index,
    )


# --- single-scheme resolution --------------------------------------------

def test_pdb_numbering_uses_deposited_residue_numbers():
    iface = make_iface()
    assert resolve_residue_in(iface, "A", "104", "E", "pdb") == 3


def test_cleaned_numbering_is_one_based_sequential():
    iface = make_iface()
    assert resolve_residue_in(iface, "A", "4", "E", "cleaned") == 3


def test_the_two_schemes_disagree_on_the_same_position_string():
    iface = make_iface()
    assert resolve_residue_in(iface, "A", "104", "E", "pdb") == 3
    with pytest.raises(ValueError):
        resolve_residue_in(iface, "A", "104", "E", "cleaned")   # index 103, absent


def test_wild_type_mismatch_raises_rather_than_guessing():
    iface = make_iface()
    with pytest.raises(ValueError, match="wild-type W"):
        resolve_residue_in(iface, "A", "104", "W", "pdb")


def test_absent_chain_and_position_raise():
    iface = make_iface()
    with pytest.raises(ValueError, match="chain Z not in structure"):
        resolve_residue_in(iface, "Z", "1", "A", "pdb")
    with pytest.raises(ValueError, match="not found in chain"):
        resolve_residue_in(iface, "A", "9999", "A", "pdb")
    with pytest.raises(ValueError, match="outside chain"):
        resolve_residue_in(iface, "A", "9999", "A", "cleaned")


def test_unknown_numbering_rejected():
    iface = make_iface()
    with pytest.raises(ValueError, match="unknown numbering"):
        resolve_residue_in(iface, "A", "104", "E", "invented")


# --- bug 3: one scheme per record, no colliding indices -------------------

def test_two_tokens_resolving_to_one_index_is_rejected():
    """The guard. Two mutations cannot share a residue."""
    iface = make_iface(
        resnum_index={"A": {"7": 3, "107": 3}, "B": {}},   # both point at index 3
    )
    with pytest.raises(ValueError, match="both resolve to chain A index 3"):
        parse_mutations_consistent(iface, "EA7G,EA107W", "pdb")


# Chain numbered from residue 6, as 1R0R chain I is: PDB 13 -> index 7,
# PDB 18 -> index 12, while cleaned 13 -> index 12. L sits at 7 and 12 but not
# at 17, which is what lets the multi-point record pin the scheme down.
OFFSET_SEQ = "ACDEFGHLKLMNLPQRSTVWY"


def offset_iface() -> Interface:
    return make_iface(
        interface=((("I", "18"), 12),),
        seqs={"I": OFFSET_SEQ},
        resnum_index={"I": {str(6 + i): i for i in range(len(OFFSET_SEQ))}},
    )


def test_regression_1r0r_style_offset_collision():
    """Reproduces the shipped failure: PDB 18 and cleaned 13 are the same
    residue, so per-token resolution mixed the schemes and two mutations landed
    on index 12. Held to one scheme per record, the indices stay distinct."""
    iface = offset_iface()
    assert OFFSET_SEQ[7] == "L" and OFFSET_SEQ[12] == "L"

    pdb = parse_mutations_consistent(iface, "LI13M,LI18V", "pdb")
    assert [t[1] for t in pdb] == [7, 12]
    assert len({t[1] for t in pdb}) == 2

    # Under cleaned numbering this record does not resolve at all (index 17 is
    # T, not L) -- which is the signal that this complex is pdb-numbered.
    with pytest.raises(ValueError, match="wild-type L"):
        parse_mutations_consistent(iface, "LI13M,LI18V", "cleaned")

    # The edits apply cleanly and preserve length.
    seq = OFFSET_SEQ
    for _chain, idx, wt, mut, _nb in pdb:
        seq = mutate_sequence(seq, idx, wt, mut)
    assert len(seq) == len(OFFSET_SEQ)
    assert seq[7] == "M" and seq[12] == "V"


# --- choosing one scheme per complex --------------------------------------

def test_choose_numbering_follows_the_majority():
    iface = make_iface()
    # All of these only resolve under pdb numbering.
    chosen, vote = choose_numbering(iface, ["EA104G", "HA107Y", "DA103N"])
    assert chosen == "pdb"
    assert vote["pdb"] == 3 and vote["cleaned"] < 3


def test_choose_numbering_detects_cleaned_complexes():
    iface = make_iface()
    chosen, vote = choose_numbering(iface, ["EA4G", "HA7Y", "DA3N"])
    assert chosen == "cleaned"
    assert vote["cleaned"] == 3


def test_choose_numbering_breaks_ties_towards_pdb():
    # Chain B is numbered 1..6, so both schemes agree and every record resolves
    # under both. A tie must be resolved deterministically.
    iface = make_iface()
    chosen, vote = choose_numbering(iface, ["QB2A"])
    assert vote["pdb"] == vote["cleaned"] == 1
    assert chosen == "pdb"


def test_a_lone_single_point_mutation_is_ambiguous():
    """Why voting per record is not enough: this token resolves under both
    schemes, to different residues that happen to share a wild-type letter.
    Exactly the case that used to be mis-resolved in silence."""
    iface = offset_iface()
    assert resolve_residue_in(iface, "I", "13", "L", "pdb") == 7
    assert resolve_residue_in(iface, "I", "13", "L", "cleaned") == 12
    _chosen, vote = choose_numbering(iface, ["LI13M"])
    assert vote["pdb"] == vote["cleaned"] == 1


def test_multipoint_records_decide_the_scheme_for_ambiguous_ones():
    """The reason to vote per complex: multi-point records are constrained
    enough to pin the scheme down, and that decision then carries to the
    single-point records of the same complex."""
    iface = offset_iface()
    chosen, vote = choose_numbering(iface, ["LI13M,LI18V", "LI13M,LI18V", "LI13M"])
    assert vote["pdb"] == 3 and vote["cleaned"] == 1
    assert chosen == "pdb"
    # The single-point record resolves under both, to different residues.
    assert vote["both_diff"] == 1
    assert vote["both_same"] == 0
    # And the previously ambiguous single-point record now resolves to index 7,
    # not 12, because the complex was decided as pdb-numbered.
    targets, _used, nb = parse_mutations_best(iface, ["LI13M"], chosen)
    assert nb == "pdb"
    assert targets[0][1] == 7


# --- candidate strings and fallback ---------------------------------------

def test_best_prefers_the_chosen_numbering():
    iface = make_iface()
    targets, used, nb = parse_mutations_best(iface, ["EA104G"], "pdb")
    assert (used, nb) == ("EA104G", "pdb")
    assert targets == [("A", 3, "E", "G", "pdb")]


def test_best_falls_back_to_the_other_numbering():
    iface = make_iface()
    # "EA4G" only resolves as cleaned, though the complex was assigned pdb.
    targets, used, nb = parse_mutations_best(iface, ["EA4G"], "pdb")
    assert nb == "cleaned"
    assert targets[0][1] == 3


def test_best_tries_the_second_candidate_column():
    iface = make_iface()
    targets, used, nb = parse_mutations_best(iface, ["WA104A", "EA104A"], "pdb")
    assert used == "EA104A"


def test_best_skips_empty_candidates():
    iface = make_iface()
    _t, used, _nb = parse_mutations_best(iface, ["", "EA104G"], "pdb")
    assert used == "EA104G"


def test_best_raises_when_nothing_resolves():
    iface = make_iface()
    with pytest.raises(ValueError):
        parse_mutations_best(iface, ["WA104A", "YA104A"], "pdb")


# --- bug 1: distal mutations, and the graph's -1 sentinel -----------------

def test_mutation_outside_the_interface_still_resolves():
    iface = make_iface(interface=((("A", "104"), 3),))
    assert resolve_residue_in(iface, "A", "112", "N", "pdb") == 11


def test_off_interface_mutation_maps_to_minus_one():
    """-1, never a valid index: writing to index -1 would mark the LAST node."""
    iface = make_iface()
    assert mutation_node_indices(iface, "NA112G", "pdb") == [-1]
    assert mutation_node_indices(iface, "EA104G", "pdb") == [0]
    assert mutation_node_indices(iface, "QB2A", "pdb") == [1]


def test_multi_mutation_mixes_interface_and_distal():
    iface = make_iface()
    idx = mutation_node_indices(iface, "EA104G,NA112W,QB2A", "pdb")
    assert idx == [0, -1, 1]


# --- sequence editing -----------------------------------------------------

def test_edits_land_on_the_right_chain_and_position():
    iface = make_iface()
    seqs: dict[str, str] = {}
    for chain, idx, wt, mut, _nb in parse_mutations_consistent(
        iface, "EA104G,QB2W", "pdb"
    ):
        seqs[chain] = mutate_sequence(seqs.get(chain, iface.seqs[chain]), idx, wt, mut)
    assert seqs["A"] == "ACDGFGHIKLMN"
    assert seqs["B"] == "PWRSTV"


def test_two_mutations_in_one_chain_both_apply():
    iface = make_iface()
    seqs: dict[str, str] = {}
    for chain, idx, wt, mut, _nb in parse_mutations_consistent(
        iface, "EA104G,HA107Y", "pdb"
    ):
        seqs[chain] = mutate_sequence(seqs.get(chain, iface.seqs[chain]), idx, wt, mut)
    assert seqs["A"] == "ACDGFGYIKLMN"


def test_mutate_sequence_guards_bounds_and_wild_type():
    with pytest.raises(ValueError, match="outside sequence"):
        mutate_sequence("ACD", 99, "A", "G")
    with pytest.raises(ValueError, match="expected W"):
        mutate_sequence("ACD", 0, "W", "G")


def test_unparseable_token_raises():
    iface = make_iface()
    with pytest.raises(ValueError, match="unparseable"):
        parse_mutations_consistent(iface, "nonsense", "pdb")


# --- duplicate tokens in one record ---------------------------------------

def test_identical_duplicate_token_is_deduplicated():
    """SKEMPI lists some mutations twice in a single record. The same
    substitution repeated is redundancy, not a conflict."""
    iface = make_iface()
    targets = parse_mutations_consistent(iface, "EA104G,HA107Y,EA104G", "pdb")
    assert len(targets) == 2
    assert [t[1] for t in targets] == [3, 6]


def test_conflicting_substitutions_at_one_residue_still_rejected():
    """Two DIFFERENT mutations of the same residue remain an error."""
    iface = make_iface()
    with pytest.raises(ValueError, match="different substitutions"):
        parse_mutations_consistent(iface, "EA104G,EA104W", "pdb")


def test_duplicate_token_edits_apply_once():
    iface = make_iface()
    seq = iface.seqs["A"]
    for _c, idx, wt, mut, _nb in parse_mutations_consistent(
        iface, "EA104G,EA104G", "pdb"
    ):
        seq = mutate_sequence(seq, idx, wt, mut)
    assert seq == "ACDGFGHIKLMN"


# --- classifying ties -----------------------------------------------------

def test_tie_is_benign_when_both_schemes_give_the_same_indices():
    """Chain B is numbered 1..6, so pdb and cleaned coincide exactly and the
    choice of scheme cannot change any index."""
    iface = make_iface()
    chosen, vote = choose_numbering(iface, ["QB2A", "RB3K"])
    assert vote["pdb"] == vote["cleaned"] == 2
    assert vote["both_same"] == 2
    assert vote["both_diff"] == 0
    assert chosen == "pdb"


def test_tie_is_real_when_schemes_point_at_different_residues():
    iface = offset_iface()
    _chosen, vote = choose_numbering(iface, ["LI13M"])
    assert vote["both_same"] == 0
    assert vote["both_diff"] == 1


def test_vote_counts_records_not_tokens():
    iface = make_iface()
    _chosen, vote = choose_numbering(iface, ["EA104G,HA107Y"])
    assert vote["pdb"] == 1


# --- the graph path must resolve exactly as the embedding path does --------

def test_node_indices_fall_back_to_the_other_mutation_column():
    """Regression: the graph dataset used only the cleaned column, so 48.7% of
    records resolved under neither and reached the model with no mutation
    marked. Both columns must be offered, as in src/data/embed.py."""
    from src.data.structure import mutation_node_indices_best

    iface = make_iface(interface=((("A", "104"), 3), (("B", "2"), 1)))
    # First candidate is wrong for this structure; the second is the right one.
    idx, used, numbering = mutation_node_indices_best(
        iface, ["WA104A", "EA104A"], "pdb"
    )
    assert used == "EA104A"
    assert numbering == "pdb"
    assert idx == [0]


def test_node_indices_best_still_marks_off_interface_as_minus_one():
    from src.data.structure import mutation_node_indices_best

    iface = make_iface(interface=((("A", "104"), 3),))
    idx, _used, _nb = mutation_node_indices_best(iface, ["NA112G", ""], "pdb")
    assert idx == [-1]


def test_node_indices_best_raises_when_no_candidate_resolves():
    from src.data.structure import mutation_node_indices_best

    iface = make_iface()
    with pytest.raises(ValueError):
        mutation_node_indices_best(iface, ["WA104A", "YA104A"], "pdb")
